#!/bin/bash
#SBATCH --job-name=ner-tune
#SBATCH --output=/scratch/nmb9729/mna/ner/logs/%j-ner-run.log
#SBATCH --error=/scratch/nmb9729/mna/ner/logs/%A_%a-ner-tune.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --time=28:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=nmb9729@nyu.edu
#SBATCH --partition=l40s_public
#SBATCH --account=torch_pr_744_general

export PYTHONUNBUFFERED=1
# Load the base model from the local Hugging Face cache only.
export HF_HUB_OFFLINE=1
export DATA_PATH="${DATA_PATH:-/scratch/nmb9729/mna/ner/data/ner-data-revamp.parquet}"
export SPLIT_VERSION="${SPLIT_VERSION:-ner_data_revamp_v1}"
export NUM_WORKERS="${NUM_WORKERS:-3}"

singularity exec --nv \
	    --overlay /scratch/nmb9729/overlays/mna.ext3:ro \
	    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif\
	    /bin/bash -c "source /ext3/env.sh; cd /scratch/nmb9729/mna/ner && python ner.py tune --num-trials 12 --max-epochs 10 --split-version ${SPLIT_VERSION} --data-path ${DATA_PATH} --num-workers ${NUM_WORKERS} --boundary-head --boundary-loss-weight 0.10"
