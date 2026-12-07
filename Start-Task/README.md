# Start-task

---

## LLM Training

Activate the environment:
- `source $HOME/venv_litgpt/bin/activate`

Installed modules & libraries:
- nvidia nvml = 13.615.71
- litgpt = 0.5.13
- pytorch-lightning = 2.6.6
- torch = 2.15.0
- matplotlib = 3.11.2

Run the script:
- `sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:h100:4 train_bench.sh --model Qwen3-4B --seq-len 8192 --devices 4 --num-nodes 2 --sharding-strategy SHARD_GRAD_OP `

The `run_models_hf.py` script measures energy and thorughput in single-node multi-gpu case. 

![Energy Measurement - Training](energy_measurement_results/energy_measurements_training.png)

Comment: As can be seen from the figure, using ZeRo-2 (sharding the optimizer steps  and gradients) enabled us to split a model which can not fit into a GPU to more GPUs. (or this also helps to use longer sequence/batch eventhoug the model fits to GPU). Another advantage is token processed per second (throughput) increase while energy per token reduces, overall. 

To generate report:
- `sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:h100:4 profile_train_nsys.sh --model Qwen3-4B --seq-len 4096 --devices 4 --num-nodes 2 --sharding-strategy SHARD_GRAD_OP `

To show the report in terminal:
- `nsys stats train_bench_seq4096_dev4_nodes2_1525235_h14-07.nsys-rep`

To convert to CSV:
-`nsys stats --report nvtx_sum,osrt_sum,cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
    --format csv --output train_bench_seq4096_dev4_nodes2_1525235_h11-24 \
    train_bench_seq4096_dev4_nodes2_1525235_h11-24.nsys-rep 
`

![Energy Measurement - Training4096](energy_measurement_results/4096_analysis.png)

In length size 4096, 1GPU is not enough to fit the model. When the GPU count is doubled + with zero-2, we can fit the model to 2 GPUs. If the full node is used (4 GPUs), it is observed that througput incereases an peak memory per GPU is reduced as expected. Energy per token increases sligthly. On the other hand when gradient checkpoint is activated, peak memory is reduced as expected. However, time spent per step increases and this causes higher energy per token consumption and less througput. With adding torch.compile option, kernels are fused therefore, time spent per step reduced. Consequently, througout increases, energy per token decreases. It's also observed that while using single GPU, with gradient checkpointing and compile knob, it became possible to fit the model to single GPU since these knobs reduces memory consumption. Additionally. scaling to multiple nodes also allows to increase througput generally. It should be noted that using all knobs together helps us to achieve higher througput and lower energy per token, and memory consumption. However, when only zero-2 and gradient checkpoint is activated, its observed that time spent per step increases, and subsequently energy per token too.

![Energy Measurement - Training8192](energy_measurement_results/8192_analysis.png)
In sequence length 8192, it is not even possible to fit the model with zero-2 to 8 GPUs. With gradient checkpointing and also torch.compile, it is possible to fit the model to GPUs.

To generate time vs. kernel graph:
- `python plot_kernel_breakdown.py nsys_csv_output/8GPU_Zero-2_4096`

No Knob:
![Energy Measurement - withoutknob](energy_measurement_results/kernel_summary_none.png)

ZeRo-2:
![Energy Measurement - ZeRo-2](energy_measurement_results/kernel_summary_zero2.png)

ZeRo-2+GC:
![Energy Measurement - ZeRo-2_GC](energy_measurement_results/kernel_summary_zero2+gc.png)

ZeRo-2+GC+Compile:
![Energy Measurement - ZeRo-2_GC_Compile](energy_measurement_results/kernel_summary_zero2+gc+compile.png)

Communication Time:
![Energy Measurement - Communication Time](energy_measurement_results/Communication_time_different_knobs.png)

Energy per Token:
![Energy Measurement - Energy per token](energy_measurement_results/Energy_heatmap.png)