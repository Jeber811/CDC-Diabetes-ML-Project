#!/bin/bash
#SBATCH --job-name=a3_setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="turing|ampere"
#SBATCH --exclude=c2-0,c3-2,c3-3,c3-4,c3-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One-time: build the a3_env conda env, then create + verify the shared split.
# Submit from the repo root:  mkdir -p logs && sbatch --qos=short nn/jobs/setup_env.sbatch
set -euo pipefail
source /share/apps/anaconda3-2022.05/etc/profile.d/conda.sh
if [ ! -d ~/.conda/envs/a3_env ]; then
  conda create -y -q -n a3_env python=3.12
fi
conda activate a3_env
pip install -q --upgrade pip
# torch + torchvision from the SAME cu126 index (a PyPI torchvision breaks torch: "torchvision::nms does not exist")
pip uninstall -y -q torchvision || true      # drop any PyPI torchvision so pip re-resolves the cu126 build matching torch
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -q -r requirements.txt
pip install -q git+https://github.com/alok-ai-lab/pyDeepInsight.git
cd "$SLURM_SUBMIT_DIR"
python -m common.data --make-split          # split first: needs only pandas/sklearn
python - <<'EOF'
import sys, torch, torchvision, sklearn, pandas, numpy, xgboost, captum, shap
print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("sklearn", sklearn.__version__, "pandas", pandas.__version__, "numpy", numpy.__version__, "xgboost", xgboost.__version__)
from pyDeepInsight import ImageTransformer; print("pyDeepInsight OK")
from nn.layouts import IGTD_DIR; sys.path.insert(0, str(IGTD_DIR)); import IGTD_Functions; print("IGTD OK")
EOF
