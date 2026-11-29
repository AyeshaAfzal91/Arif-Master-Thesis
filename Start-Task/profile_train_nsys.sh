#!/bin/bash
#SBATCH --time=00:05:00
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

cd ~/Arif-Master-Thesis/Start-Task
mkdir -p nsys_csv_output

# pull --seq-len / --devices out of the forwarded args so the report file name shows the config
args=("$@")
SEQ_LEN="NA"
DEVICES="NA"
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[$i]}" in
        --seq-len) SEQ_LEN="${args[$((i+1))]}" ;;
        --devices) DEVICES="${args[$((i+1))]}" ;;
    esac
done
TAG="seq${SEQ_LEN}_dev${DEVICES}_${SLURM_JOB_ID}"

nsys profile -o "nsys_csv_output/train_bench_${TAG}" \
    --trace=cuda,nvtx,osrt,cudnn,cublas --trace-fork-before-exec=true \
    python train_bench.py "$@"
