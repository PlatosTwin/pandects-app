#!/bin/bash
#SBATCH --job-name=ner-tune
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --time=28:00:00
#SBATCH --mail-type=ALL
#SBATCH --partition=l40s_public

# Submit with the cluster account and the scratch root on the command line:
#   MNA_SCRATCH_ROOT=/scratch/<user> sbatch --account=<account> \
#     --output=<log dir>/%j.out --error=<log dir>/%j.err [--mail-user=<email>] run-ner.sbatch
# MNA_SCRATCH_ROOT holds mna/ner/ and overlays/mna.ext3. See README.md ("HPC").
if [ -z "${MNA_SCRATCH_ROOT:-}" ]; then
	echo "MNA_SCRATCH_ROOT is not set. Submit with MNA_SCRATCH_ROOT=/scratch/<user> sbatch --account=<account> run-ner.sbatch." >&2
	exit 1
fi

export PYTHONUNBUFFERED=1
# Load the base model from the local Hugging Face cache only.
export HF_HUB_OFFLINE=1
export DATA_PATH="${DATA_PATH:-${MNA_SCRATCH_ROOT}/mna/ner/data/ner-data-revamp.parquet}"
export SPLIT_VERSION="${SPLIT_VERSION:-ner_data_revamp_v1}"
export NUM_WORKERS="${NUM_WORKERS:-3}"

singularity exec --nv \
	    --overlay "${MNA_SCRATCH_ROOT}/overlays/mna.ext3:ro" \
	    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif\
	    /bin/bash -c "source /ext3/env.sh; cd \"${MNA_SCRATCH_ROOT}/mna/ner\" && python ner.py tune --num-trials 12 --max-epochs 10 --split-version ${SPLIT_VERSION} --data-path ${DATA_PATH} --num-workers ${NUM_WORKERS} --boundary-head --boundary-loss-weight 0.10"
