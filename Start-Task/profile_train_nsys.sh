#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --partition=h100
#SBATCH --mail-type=END
#SBATCH --mail-user=mehmet.a.bagc@fau.de
#SBATCH --output=logs/nsys_train_bench_%j.log
#SBATCH --error=errors/nsys_train_bench_%j.err

module purge
module load python/3.12-conda
source $HOME/venv_litgpt/bin/activate
module load cuda/13.0.2
export NCCL_DEBUG=INFO

cd ~/Arif-Master-Thesis/Start-Task
mkdir -p nsys_csv_output

# pull the arguements, so we can use it for report file naming.
args=("$@")
SEQ_LEN="NA"
DEVICES="NA"
NUM_NODES="NA"
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[$i]}" in
        --seq-len) SEQ_LEN="${args[$((i+1))]}" ;;
        --devices) DEVICES="${args[$((i+1))]}" ;;
        --num-nodes) NUM_NODES="${args[$((i+1))]}" ;;
    esac
done

# create a unique tag for the run to use it in the report file name. 
TAG="seq${SEQ_LEN}_dev${DEVICES}_nodes${NUM_NODES}_${SLURM_JOB_ID}"
export TAG


# srun copies the function to each node and runs (process). however, only the first local rank on each node is wrapped with nsys.
# -c cudaProfilerApi + --capture-range-end=stop: nsys only records between the
# torch.cuda.profiler.start()/stop() calls train_bench.py makes when given
# --nsys-capture, so warmup / the one-time torch.compile stall never enters the trace.
run_task() {
    if [ "$SLURM_LOCALID" = "0" ]; then
        nsys profile -o "nsys_csv_output/train_bench_${TAG}_$(hostname)" \
            --trace=cuda,nvtx,osrt,cudnn,cublas --trace-fork-before-exec=true \
            -c cudaProfilerApi --capture-range-end=stop \
            python train_bench.py "$@" --nsys-capture
    else
        python train_bench.py "$@" --nsys-capture
    fi
}
export -f run_task

srun bash -c 'run_task "$@"' -- "$@"
