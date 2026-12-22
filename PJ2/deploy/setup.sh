#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ "${1:-}" != "" && "$1" != --check ]]; then
    echo "Usage: bash deploy/setup.sh [--check]" >&2
    exit 2
fi
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if ! command -v python >/dev/null; then
    echo "Activate a Python environment with CUDA-enabled PyTorch first." >&2
    exit 1
fi
python - <<'PY'
import sys

if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or later is required.")
try:
    import torch
except ImportError:
    sys.exit("Install CUDA-enabled PyTorch in the active Python environment.")
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot access a CUDA GPU. Check the selected environment and GPU allocation.")
free, total = torch.cuda.mem_get_info()
print(torch.cuda.get_device_name(), f"{free / 2**30:.1f} GiB available / {total / 2**30:.1f} GiB visible")
PY
if [[ "${1:-}" != --check ]]; then
    python -m pip install -r requirements.txt
fi
python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys

for name in ("numpy", "transformers", "accelerate"):
    try:
        print(f"{name} {version(name)}")
    except PackageNotFoundError:
        sys.exit(f"Missing {name}. Run bash deploy/setup.sh to install the experiment dependencies.")
PY
for suite in core incidents chunking investigation; do
    python run.py --suite "$suite" --check
done
