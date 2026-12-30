#!/bin/bash
#SBATCH --job-name=stomata-gpu-test
#SBATCH --account=gol_msa520_uksr
#SBATCH --partition=V4V32_SKY32M192_L
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --mem=8G
#SBATCH --output=slurm-%j-gpu-test.out

module purge
module load ccs/conda/python-3.10.12
module load ccs/cuda/12.2.0_535.54.03

cd /project/msa520_uksr/repos/StomatalPhenotypingPipeline
source .venv/bin/activate

export YOLO_CONFIG_DIR="$PWD/.ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"

nvidia-smi

python - <<'PY'
import torch
import detectron2
from detectron2 import _C
from ultralytics import YOLO

print("Torch:", torch.__version__)
print("Torch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")

print("GPU:", torch.cuda.get_device_name(0))
print("Detectron2 extension:", _C.__file__)

x = torch.randn(1024, 1024, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("GPU calculation:", y.mean().item())

model = YOLO("models/stomaquant_yolov12.pt")
print("StomaQuant model loaded:", type(model).__name__)

print("GPU TEST PASSED")
PY
