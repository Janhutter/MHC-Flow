#!/usr/bin/env bash
# MHC-Flow ROCm environment bootstrap. Run from the repository root.
# Requires an already working Linux AMD driver + ROCm development toolkit.
set -euo pipefail
trap 'echo "Setup failed at line $LINENO. Review the error above." >&2' ERR

ENV_NAME=${ENV_NAME:-mhc-flow-amd}
TORCH_VERSION=${TORCH_VERSION:-2.5.1}
ROCM_WHEEL=${ROCM_WHEEL:-rocm6.2}
export ROCM_HOME=${ROCM_HOME:-/opt/rocm}
export PATH="$ROCM_HOME/bin:$PATH"
export MAX_JOBS=${MAX_JOBS:-2}
export FORCE_CUDA=1  # PyTorch extension API uses CUDA naming on HIP as well.
export MPLBACKEND=Agg
export PYTHONNOUSERSITE=1

[[ $(uname -s) == Linux ]] || { echo 'Native Linux required.' >&2; exit 1; }
[[ -f train.py && -f configs/flow_config.yml ]] || { echo 'Run from the MHC-Flow repository root.' >&2; exit 1; }
command -v conda >/dev/null || { echo 'Install Miniforge/Conda first.' >&2; exit 1; }
command -v hipcc >/dev/null || { echo 'Install the ROCm development toolkit (hipcc required).' >&2; exit 1; }
command -v gcc >/dev/null && command -v g++ >/dev/null || { echo 'Install a C/C++ toolchain first.' >&2; exit 1; }

# Activate inside this script; caller activates separately afterward.
set +u
eval "$(conda shell.bash hook)"
conda create -y -n "$ENV_NAME" -c conda-forge python=3.10 pip
conda activate "$ENV_NAME"
set -u
python -m pip install 'pip==24.0' 'setuptools<81' wheel ninja packaging
python -m pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$ROCM_WHEEL"

# Stop early if the wheel does not support the installed GPU.
python - <<'PY'
import torch
assert torch.version.hip, 'Not a ROCm PyTorch build'
assert torch.cuda.is_available(), 'AMD GPU unavailable to PyTorch'
x = torch.randn(64, 64, device='cuda', requires_grad=True)
(x @ x).mean().backward()
torch.cuda.synchronize()
p = torch.cuda.get_device_properties(0)
print('PyTorch:', torch.__version__, 'HIP:', torch.version.hip)
print('GPU:', p.name, 'VRAM (GiB):', round(p.total_memory / 2**30, 2))
PY

# Prevent later dependency resolution from replacing ROCm PyTorch or NumPy.
CONSTRAINTS="$CONDA_PREFIX/mhc-flow-constraints.txt"
python - <<'PY' > "$CONSTRAINTS"
import torch
print('torch==' + torch.__version__)
print('numpy==1.26.4')
PY
export PIP_CONSTRAINT="$CONSTRAINTS"
python -m pip install 'numpy==1.26.4' 'scipy==1.11.4' 'pandas==2.2.3' \
  'matplotlib==3.8.4' 'scikit-learn==1.5.2' 'h5py<4' 'biopython==1.79' \
  'prody==2.6.1' 'pyyaml' 'tqdm' 'wandb<0.20' 'torchdiffeq==0.2.5' \
  'ml-collections' 'dm-tree' 'einops' 'blosum' 'tensorboard' \
  'pytorch-lightning==1.8.6' 'torchmetrics==0.11.4' 'torch-geometric==2.3.1' \
  'omegaconf' 'networkx' 'opt-einsum'

# Build extensions against the actual installed HIP-enabled PyTorch.
# Set PYG_EXTRA=0 to skip the three optional extensions from the README.
if [[ -z ${PYTORCH_ROCM_ARCH:-} ]]; then
  PYTORCH_ROCM_ARCH=$(python - <<'PY'
import torch
print(';'.join(sorted({torch.cuda.get_device_properties(i).gcnArchName.split(':')[0]
                       for i in range(torch.cuda.device_count())})))
PY
)
  export PYTORCH_ROCM_ARCH
fi
echo "Compiling for $PYTORCH_ROCM_ARCH"
python -m pip install --no-build-isolation --no-deps --no-binary=:all: 'torch-scatter==2.1.2'
if [[ ${PYG_EXTRA:-1} == 1 ]]; then
  for package in 'torch-sparse==0.6.18' 'torch-cluster==1.6.3' 'torch-spline-conv==1.2.2'; do
    python -m pip install --no-build-isolation --no-deps --no-binary=:all: "$package"
  done
fi

# OpenFold v1: MHC-Flow uses its Python modules, not its full folding pipeline.
# Keep a private source checkout inside the conda environment and omit the
# NVIDIA-specific setup.py extension build. Register the source via a .pth.
OPENFOLD_DIR="$CONDA_PREFIX/src/openfold"
mkdir -p "$CONDA_PREFIX/src"
if [[ ! -d "$OPENFOLD_DIR/.git" ]]; then
  git clone --depth 1 --branch v1.0.1 https://github.com/aqlaboratory/openfold.git "$OPENFOLD_DIR"
fi
export OPENFOLD_DIR
python - <<'PY'
from pathlib import Path
import os, site
root = Path(os.environ['OPENFOLD_DIR'])
p = root / 'openfold/utils/kernel/attention_core.py'
backup = p.with_suffix('.py.original')
if not backup.exists():
    p.rename(backup)
# Preserve OpenFold's unscaled q/k convention; callers do the scaling.
p.write_text('''"""ROCm-compatible attention using native PyTorch autograd."""
import torch

def attention_core(q, k, v, bias_1=None, bias_2=None):
    if bias_1 is None and bias_2 is not None:
        raise ValueError("bias_1 must precede bias_2")
    logits = q @ k.transpose(-1, -2)
    if bias_1 is not None:
        logits = logits + bias_1
    if bias_2 is not None:
        logits = logits + bias_2
    return torch.softmax(logits, dim=-1) @ v
''')
(Path(site.getsitepackages()[0]) / 'mhc_flow_openfold.pth').write_text(str(root) + '\n')
PY
RESOURCE="$OPENFOLD_DIR/openfold/resources/stereo_chemical_props.txt"
if [[ ! -s "$RESOURCE" ]]; then
  mkdir -p "$(dirname "$RESOURCE")"
  curl -fL --retry 3 'https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt' -o "$RESOURCE.tmp"
  mv "$RESOURCE.tmp" "$RESOURCE"
fi

# Check actual GPU kernels and repository imports, not just package installation.
python -m pip check
python - <<'PY'
import torch
from torch_scatter import scatter_add
from openfold.utils.kernel.attention_core import attention_core
from openfold.np.residue_constants import make_atom14_dists_bounds
from openfold.model.structure_module import AngleResnet, StructureModuleTransition, BackboneUpdate
from openfold.data.data_transforms import atom37_to_frames, make_atom14_masks
import pytorch_lightning, torch_geometric
x = torch.tensor([1., 2., 3.], device='cuda', requires_grad=True)
i = torch.tensor([0, 1, 0], device='cuda')
y = scatter_add(x, i, dim=0)
assert torch.allclose(y, torch.tensor([4., 2.], device='cuda'))
y.sum().backward()
q = torch.randn(1, 2, 4, 8, device='cuda', requires_grad=True)
attention_core(q, q, q).sum().backward()
torch.cuda.synchronize()
make_atom14_dists_bounds()
from model.lightning_module import Structure_Prediction_Model
print('PASS: GPU math, scatter forward/backward, OpenFold attention, resources, MHC-Flow imports')
PY
python -m pip freeze > "$CONDA_PREFIX/mhc-flow-pip-freeze.txt"
printf '\nEnvironment ready. Activate with: conda activate %s\n' "$ENV_NAME"
echo 'Set local dataset/config paths before starting training. Keep device: cuda.'
