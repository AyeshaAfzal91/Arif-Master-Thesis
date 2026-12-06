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

To generate time vs. kernel graph:
- `python plot_kernel_breakdown.py nsys_csv_output/8GPU_Zero-2_4096`