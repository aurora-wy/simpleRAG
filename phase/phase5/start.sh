#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/phase5
{
    python -B phase5/test_policy.py
    python -B -u phase5/experiment.py smoke
    python -B -u phase5/experiment.py all
} 2>&1 | tee -a runs/phase5/console.log
dest=phase5_results.tar.gz
if [[ -e "$dest" ]]; then
    dest="phase5_results_$(date +%Y%m%d_%H%M%S).tar.gz"
fi
tar --exclude='*/__pycache__' -czf "$dest" runs/phase5 phase5
echo "READY: $PWD/$dest"
