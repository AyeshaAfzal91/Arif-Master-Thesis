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
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing

from litgpt.config import Config
from litgpt.model import GPT, Block

import contextlib
from torch.nn.attention import SDPBackend, sdpa_kernel


_ATTN_BACKENDS = {
    "auto": None,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}

def select_ckpt_indices(n_layer: int, ratio: float) -> set[int]:
    """Pick `round(ratio * n_layer)` block indices, evenly spaced across the model."""
    if ratio <= 0:
        return set()
    if ratio >= 1:
        return set(range(n_layer))
    n_ckpt = max(1, round(ratio * n_layer))
    step = n_layer / n_ckpt
    return {round(i * step) for i in range(n_ckpt)}

def make_ckpt_policy(selected_indices: set[int]):
    """Create a policy function for activation checkpointing."""
    def policy(module, recurse, nonwrapped_numel):
        if recurse:
            return True  
        return isinstance(module, Block) and module.attn.block_idx in selected_indices
    return policy




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3-4B")   # a LitGPT config name, e.g. Qwen3-0.6B, Qwen3-4B
    p.add_argument("--seq-len", type=int, default=2048) # sequence lengh for each training step.
    p.add_argument("--micro-batch", type=int, default=1) # batch size for each training step. this determines how many tokens will be processed per gpu.
    p.add_argument("--warmup", type=int, default=5) # number of warmup steps to run before measuring throughput.
    p.add_argument("--steps", type=int, default=10) # number of training steps that will be measured.
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--devices", type=int, default=1)  # number of GPUs to use, PER NODE
    p.add_argument("--num-nodes", type=int, default=1)  # number of nodes (needs srun in the sbatch script)
    p.add_argument(
        "--sharding-strategy", default="SHARD_GRAD_OP",
        choices=["SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD", "HYBRID_SHARD", "_HYBRID_SHARD_ZERO2"],
    )
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--grad-ckpt-ratio", type=float, default=1.0)  # fraction of Blocks to checkpoint (only used when --grad-ckpt is set)

    p.add_argument("--compile", action="store_true")  # torch.compile: fuse small kernels
    p.add_argument("--attn-backend", choices=list(_ATTN_BACKENDS.keys()), default="auto") # force a specific SDPA backend.
    p.add_argument("--nsys-capture", action="store_true")  # bracket ONLY the measured loop with cudaProfilerStart/Stop,
    # so an nsys run launched with -c cudaProfilerApi skips warmup/compile entirely.
    p.add_argument("--profile-memory", action="store_true")  # export a torch.profiler memory timeline for one step (rank0 only)
    args = p.parse_args()
    world_size = args.devices * args.num_nodes  # total GPUs across all nodes

    config = Config.from_name(args.model)  # architecture only (layer number, head count, embed size etc.), no weights are downloaded

    # backend is choosen, each `with` needs a fresh sdpa_kernel() since it's a one-shot generator context manager.
    backend = _ATTN_BACKENDS[args.attn_backend]
    def attn_ctx():
        return sdpa_kernel(backend) if backend is not None else contextlib.nullcontext()

    # which Block indices get checkpointed; evenly spaced across the model, empty if --grad-ckpt is off
    ckpt_indices = select_ckpt_indices(config.n_layer, args.grad_ckpt_ratio) if args.grad_ckpt else set()

    # FSDP only kicks in with >1 GPU in total (single node or multi-node); single GPU keeps the old plain setup.
    if world_size > 1:
        strategy = FSDPStrategy(
            auto_wrap_policy={Block},
            activation_checkpointing_policy=make_ckpt_policy(ckpt_indices) if args.grad_ckpt else None,
            sharding_strategy=args.sharding_strategy,
        )
    else:
        strategy = "auto" #singleDeviceStrategy, no FSDP, no sharding.

    fabric = L.Fabric(devices=args.devices, num_nodes=args.num_nodes, strategy=strategy, precision=args.precision)
    fabric.launch()
    fabric.seed_everything(42)
    # this seed is important  because in single GPU training, wieghts are initialized randomyl with GPT(config)
    # however, in multi-GPU training, each process calls GPT(config) and initializes weights randomly.
    # seed_everythin(42) ensures that all ranks initialited with the same weights first.

    fabric.print(f"model: {args.model}, precision: {args.precision}, "
                 f"devices: {args.devices}, num_nodes: {args.num_nodes} (world_size={world_size}), "
                 f"sharding: {args.sharding_strategy if world_size > 1 else 'n/a'}, "
                 f"seq_len: {args.seq_len}, micro_batch: {args.micro_batch}, "
                 f"n_layer: {config.n_layer}, grad_ckpt: {args.grad_ckpt} "
                 f"(ratio={args.grad_ckpt_ratio}, n_ckpt_blocks={len(ckpt_indices)}), "
                 f"compile: {args.compile}, attn_backend: {args.attn_backend}, "
                 f"profile_memory: {args.profile_memory}")

    with fabric.init_module(empty_init=False):  #model params are init in GPU directly. weights are initialited randomly.
        model = GPT(config) # build a model with the given config (weights are initialized randomly).
    model.max_seq_length = args.seq_len # set max sequence length that model can handle.

    # single GPU has no FSDP, so wrap the selected Blocks with checkpointing by hand (must happen BEFORE setup_module).
    if args.grad_ckpt and world_size == 1:
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block) and m.attn.block_idx in ckpt_indices)

    # Checkpoint wrappers above are compiled together with the model.
    if args.compile:
        model = torch.compile(model)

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

    with attn_ctx():
        for _ in range(args.warmup):
            train_step()
        torch.cuda.synchronize() # wait to finish warmup.
        torch.cuda.reset_peak_memory_stats() # reset the peak memory counter for the next training steps.

    if args.profile_memory:
        # isolated, extra steps: profiler overhead would otherwise skew the energy/throughput measurements below.
        # 3 steps so the exported timeline shows the per-step wave pattern repeating, not a one-off.
        with attn_ctx():
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                profile_memory=True,
                record_shapes=True,
                with_stack=True,  # export_memory_timeline needs call-stack info to attribute memory to code locations
            ) as prof:
                for _ in range(3):
                    train_step()
        if fabric.global_rank == 0:
            os.makedirs("html", exist_ok=True)
            job_id = os.environ.get("SLURM_JOB_ID", "local")
            html_path = f"html/memory_timeline_{job_id}.html"
            prof.export_memory_timeline(html_path, device=str(fabric.device))
            fabric.print(f"memory timeline exported to {html_path}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()  # don't let this profiled step pollute peak_mem_gb below

    # --- energy measurement setup via nvml ---
    # each rank samples its OWN assigned GPU (local_rank matches the physical GPU index

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(fabric.local_rank) #turns a handle for each GPU. in future readings, which GPU ... answer will be here.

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

    fabric.barrier()  # synchronize all ranks before starting the timer and training steps.
    torch.cuda.synchronize()
    with attn_ctx():
        if args.nsys_capture:
            torch.cuda.profiler.start()  # nsys (launched with -c cudaProfilerApi) starts recording HERE, not before.
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        t0 = time.perf_counter()
        for i in range(args.steps): # run the training for the given --steps.
            loss = train_step()# in each step do forward pass, backward pass, weight update and zeroing gradients.
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        if args.nsys_capture:
            torch.cuda.profiler.stop()  # nsys stops recording HERE; warmup/compile-stall never entered the trace.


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

    energy_counter_mJ = float(e1 - e0)

    mean_power_w = sum(p for _, p, _ in samples) / len(samples)
    mean_clock_mhz = sum(c for _, _, c in samples) / len(samples)


    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9  # peak memory used by THIS rank's GPU, in GB.

    # each rank only measured its own GPU = collect the values of ALL ranks (one entry per GPU), then sum them for the totals.
    rank_stats = (energy_mJ, energy_counter_mJ, mean_power_w, peak_mem_gb)  # this rank's own GPU measurements
    if fabric.world_size > 1:
        per_gpu = [None] * fabric.world_size #create a None list to hold the measurements from all ranks.
        torch.distributed.all_gather_object(per_gpu, rank_stats) # each rank sends its rank_stats to all other ranks, and they are collected in per_gpu list.
    else:
        per_gpu = [rank_stats]  # single GPU: no process group, nothing to gather

    # sum all the energy and power measurements across all GPUs.
    total_energy_mJ = sum(g[0] for g in per_gpu)
    total_counter_mJ = sum(g[1] for g in per_gpu)
    total_power_w = sum(g[2] for g in per_gpu)
    rel_diff_pct = 100.0 * (total_energy_mJ - total_counter_mJ) / total_counter_mJ

    local_tokens = args.steps * args.micro_batch * args.seq_len # token processed by local rank.
    global_tokens = local_tokens * fabric.world_size  # tokens processed by all GPUs.

    fabric.print(f"last loss:        {loss.item():.3f}")
    fabric.print(f"time per step:    {elapsed / args.steps * 1000:.1f} ms")
    fabric.print(f"throughput(total):{global_tokens / elapsed:,.0f} tokens/s")
    fabric.print(f"peak memory(max across ranks):{max(g[3] for g in per_gpu):.1f} GB")
    fabric.print(f"energy(sampled):  {total_energy_mJ:.1f} mJ")
    fabric.print(f"energy(counter):  {total_counter_mJ:.1f} mJ  (diff {rel_diff_pct:+.2f}%)")
    fabric.print(f"energy per step:  {total_energy_mJ / args.steps:.1f} mJ/step")
    fabric.print(f"energy per tok:   {total_energy_mJ / global_tokens:.2f} mJ/tok (sampled), "
                 f"{total_counter_mJ / global_tokens:.2f} mJ/tok (counter)")
    fabric.print(f"power(total):     {total_power_w:.1f} W")
    fabric.print(f"mean sm clock:    {mean_clock_mhz:.0f} MHz (rank0)")
    fabric.print(f"power samples:    {len(samples)} (rank0)")
    for r, g in enumerate(per_gpu):
        fabric.print(f"  rank {r}: sampled {g[0]:.0f} mJ, counter {g[1]:.0f} mJ, {g[2]:.0f} W, peak_mem {g[3]:.1f} GB")

    if fabric.global_rank == 0:  # only one process should write the CSV row
        csv_path = "training_energy_results.csv"
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "model", "devices", "num_nodes", "world_size", "sharding_strategy", "grad_ckpt", "compile",
                    "seq_len", "micro_batch", "steps",
                    "time_per_step_ms", "throughput_tok_s", "peak_mem_GB",
                    "energy_sampled_mJ", "energy_counter_mJ", "rel_diff_pct",
                    "mJ_per_step", "mJ_per_tok_sampled", "mJ_per_tok_counter",
                    "power_w", "mean_clock_mhz", "num_samples",
                    "energy_sampled_per_gpu_mJ", "energy_counter_per_gpu_mJ",
                ])
            writer.writerow([
                args.model, args.devices, args.num_nodes, fabric.world_size,
                (args.sharding_strategy if world_size > 1 else "n/a"), int(args.grad_ckpt), int(args.compile),
                args.seq_len, args.micro_batch, args.steps,
                f"{elapsed / args.steps * 1000:.1f}", f"{global_tokens / elapsed:.2f}", f"{peak_mem_gb:.1f}",
                f"{total_energy_mJ:.1f}", f"{total_counter_mJ:.1f}", f"{rel_diff_pct:.2f}",
                f"{total_energy_mJ / args.steps:.1f}", f"{total_energy_mJ / global_tokens:.2f}", f"{total_counter_mJ / global_tokens:.2f}",
                f"{total_power_w:.1f}", f"{mean_clock_mhz:.0f}", len(samples),
                ";".join(f"{g[0]:.0f}" for g in per_gpu),   # per-GPU sampled energy, rank 0 first
                ";".join(f"{g[1]:.0f}" for g in per_gpu),   # per-GPU counter energy, rank 0 first
            ])


if __name__ == "__main__":
    main()