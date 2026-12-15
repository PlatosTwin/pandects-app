#!/bin/bash
#SBATCH --job-name=ner-grid
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
#SBATCH --time=28:00:00
#SBATCH --mail-type=ALL
#SBATCH --partition=l40s_public

# Submit with the cluster account and the scratch root on the command line:
#   MNA_SCRATCH_ROOT=/scratch/<user> sbatch --account=<account> \
#     --output=<log dir>/%A_%a.out --error=<log dir>/%A_%a.err [--mail-user=<email>] run-ner-grid-array.sbatch
# MNA_SCRATCH_ROOT holds mna/ner/ and overlays/mna.ext3. See README.md ("HPC").
if [ -z "${MNA_SCRATCH_ROOT:-}" ]; then
	echo "MNA_SCRATCH_ROOT is not set. Submit with MNA_SCRATCH_ROOT=/scratch/<user> sbatch --account=<account> run-ner-grid-array.sbatch." >&2
	exit 1
fi

export PYTHONUNBUFFERED=1
# Load the base model from the local Hugging Face cache only.
export HF_HUB_OFFLINE=1
export GRID_PATH="${MNA_SCRATCH_ROOT}/mna/ner/configs/grid.csv"
export FROZEN_CONFIG_PATH="${MNA_SCRATCH_ROOT}/mna/ner/configs/frozen_experiment_config.yaml"
export DATA_PATH="${DATA_PATH:-${MNA_SCRATCH_ROOT}/mna/ner/data/ner-data-revamp.parquet}"
export SPLIT_VERSION="${SPLIT_VERSION:-ner_data_revamp_v1}"
export SEED="${SEED:-42}"
export GIT_COMMIT="${GIT_COMMIT:-unknown}"
export NUM_WORKERS="${NUM_WORKERS:-3}"

singularity exec --nv \
	    --overlay "${MNA_SCRATCH_ROOT}/overlays/mna.ext3:ro" \
	    /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif\
	    /bin/bash -c "source /ext3/env.sh; cd \"${MNA_SCRATCH_ROOT}/mna/ner\" && python run_from_grid.py --row-id ${SLURM_ARRAY_TASK_ID} --split-version ${SPLIT_VERSION} --seed ${SEED} --git-commit ${GIT_COMMIT} --grid-path ${GRID_PATH} --frozen-config-path ${FROZEN_CONFIG_PATH} --data-path ${DATA_PATH} --num-workers ${NUM_WORKERS}"
