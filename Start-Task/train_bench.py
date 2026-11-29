import argparse
import csv
import os
import threading
import time

import torch
import torch.nn.functional as F
import lightning as L
import pynvml
from lightning.fabric.strategies import FSDPStrategy

from litgpt.config import Config
from litgpt.model import GPT, Block


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3-4B")   # a LitGPT config name, e.g. Qwen3-0.6B, Qwen3-4B
    p.add_argument("--seq-len", type=int, default=2048) # sequence lengh for each training step.
    p.add_argument("--micro-batch", type=int, default=1) # batch size for each training step. this determines how many tokens will be processed per gpu.
    p.add_argument("--warmup", type=int, default=3) # number of warmup steps to run before measuring throughput.
    p.add_argument("--steps", type=int, default=10) # number of training steps that will be measured.
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--devices", type=int, default=1)  # number of GPUs on this node to use (1 = no FSDP)
    p.add_argument(  
        "--sharding-strategy", default="SHARD_GRAD_OP",  
        choices=["SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD", "HYBRID_SHARD"],
    )
    args = p.parse_args()

    # FSDP only kicks in with >1 device; single device keeps the old plain setup.
    if args.devices > 1:
        strategy = FSDPStrategy(auto_wrap_policy={Block}, sharding_strategy=args.sharding_strategy)
    else:
        strategy = "auto" #singleDeviceStrategy, no FSDP, no sharding.

    fabric = L.Fabric(devices=args.devices, strategy=strategy, precision=args.precision) #based on the GPU count, python process is spawned.
    fabric.launch()
    fabric.seed_everything(42) 
    # this seed is important  because in single GPU training, wieghts are initialized randomyl with GPT(config)
    # however, in multi-GPU training, each process calls GPT(config) and initializes weights randomly.
    # seed_everythin(42) ensures that all ranks initialited with the same weights first.

    config = Config.from_name(args.model)  # architecture only(layer number, head count, embed size etc.), no weights are downloaded
    fabric.print(f"model: {args.model}, precision: {args.precision}, devices: {args.devices}, "
                 f"sharding: {args.sharding_strategy if args.devices > 1 else 'n/a'}, "
                 f"seq_len: {args.seq_len}, micro_batch: {args.micro_batch}")

    with fabric.init_module(empty_init=False):  #model params are init in GPU directly. weights are initialited randomly.
        model = GPT(config) # build a model with the given config (weights are initialized randomly).
    model.max_seq_length = args.seq_len # set max sequence length that model can handle.

    n_params = sum(p.numel() for p in model.parameters())
    fabric.print(f"parameters: {n_params / 1e9:.3f} B") # print the total param number for verification.

    model = fabric.setup_module(model)  # wrap/shard the model with the chosen strategy first.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, fused=True)  
    optimizer = fabric.setup_optimizers(optimizer)
    model.train() # model is set to training mode.

    vocab = config.padded_vocab_size # vocab size suitable for gpu.

    def make_batch(): # genertaes random token between zero and vocab.
        # fake data: random token ids, target = input shifted by one token
        x = torch.randint(0, vocab, (args.micro_batch, args.seq_len + 1), device=fabric.device)
        return x[:, :-1].contiguous(), x[:, 1:].contiguous()

    def train_step():
        input_ids, targets = make_batch()
        logits = model(input_ids)                                        # forward pass
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        fabric.backward(loss)                                            # backward pass
        optimizer.step()                                                 # update weights
        optimizer.zero_grad(set_to_none=True)                            # down zero gradients for next step
        return loss

    for _ in range(args.warmup):
        train_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # --- energy measurement setup via nvml ---
    # each rank samples its OWN assigned GPU (local_rank matches the physical GPU index

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(fabric.local_rank)

    samples = []  # (timestamp, power_w, sm_clock_mhz)
    stop_flag = threading.Event()

    def sample_power():
        while not stop_flag.is_set():
            t = time.perf_counter()
            power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            clock_mhz = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            samples.append((t, power_w, clock_mhz))
            time.sleep(0.05)

    thread = threading.Thread(target=sample_power)# this creates a thread which will run the sample_power func.
    thread.start()

    t0 = time.perf_counter()
    for i in range(args.steps): # run the training for the given --steps.
        loss = train_step()# in each step do forward pass, backward pass, weight update and zeroing gradients.
    torch.cuda.synchronize()
    t1 = time.perf_counter()


    stop_flag.set()# signal to stop sample_power thread.
    thread.join()# main thread ensures power sampling thread has finished before proceeding.
    pynvml.nvmlShutdown() # release NVML resources.

    elapsed = t1 - t0 # ellapse is the time taken for all training steps x --steps.

    # trapezoidal integration to calculate energy in millijoules.
    # energy=power x time  = joules
    # j x 1000 = millijoules
    # samples[1:]= the first value is removed, later with zip, we would have pairs of (t_a, p_a) and (t_b, p_b) for each consecutive sample.
    # p_a = start power, p_b = end power, t_a = start time, t_b = end time. (t_b - t_a) is the time interval between two samples.
    # avarage power = 0.5 * (p_a + p_b)
    # energy = average power * time interval = 0.5 * (p_a + p_b) * (t_b - t_a)
    energy_mJ = 0.0
    for (t_a, p_a, _), (t_b, p_b, _) in zip(samples, samples[1:]):
        energy_mJ += 0.5 * (p_a + p_b) * (t_b - t_a) * 1000.0

    mean_power_w = sum(p for _, p, _ in samples) / len(samples)
    mean_clock_mhz = sum(c for _, _, c in samples) / len(samples)

    # each rank only measured its own GPU = sum energy/power across ranks to get the whole-node (all GPUs together) totals. 
    totals = torch.tensor([energy_mJ, mean_power_w], device=fabric.device)
    totals = fabric.all_reduce(totals, reduce_op="sum")
    total_energy_mJ, total_power_w = totals.tolist()

    local_tokens = args.steps * args.micro_batch * args.seq_len # token processed by local rank.
    global_tokens = local_tokens * fabric.world_size  # tokens processed by all GPUs.
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9  # peak memory used by a rank in GB.

    fabric.print(f"last loss:        {loss.item():.3f}")
    fabric.print(f"time per step:    {elapsed / args.steps * 1000:.1f} ms")
    fabric.print(f"throughput(total):{global_tokens / elapsed:,.0f} tokens/s")
    fabric.print(f"peak memory(rank0):{peak_mem_gb:.1f} GB")
    fabric.print(f"energy(total):    {total_energy_mJ:.1f} mJ")
    fabric.print(f"energy per step:  {total_energy_mJ / args.steps:.1f} mJ/step")
    fabric.print(f"energy per tok:   {total_energy_mJ / global_tokens:.2f} mJ/tok")
    fabric.print(f"power(total):     {total_power_w:.1f} W")
    fabric.print(f"mean sm clock:    {mean_clock_mhz:.0f} MHz (rank0)")
    fabric.print(f"power samples:    {len(samples)} (rank0)")

    if fabric.global_rank == 0:  # only one process should write the CSV row
        csv_path = "training_energy_results.csv"
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "model", "devices", "sharding_strategy", "seq_len", "micro_batch", "steps",
                    "time_per_step_ms", "throughput_tok_s", "peak_mem_GB",
                    "energy_mJ", "mJ_per_step", "mJ_per_tok",
                    "power_w", "mean_clock_mhz", "num_samples",
                ])
            writer.writerow([
                args.model, fabric.world_size, (args.sharding_strategy if args.devices > 1 else "n/a"),
                args.seq_len, args.micro_batch, args.steps,
                f"{elapsed / args.steps * 1000:.1f}", f"{global_tokens / elapsed:.2f}", f"{peak_mem_gb:.1f}",
                f"{total_energy_mJ:.1f}", f"{total_energy_mJ / args.steps:.1f}", f"{total_energy_mJ / global_tokens:.2f}",
                f"{total_power_w:.1f}", f"{mean_clock_mhz:.0f}", len(samples),
            ])


if __name__ == "__main__":
    main()