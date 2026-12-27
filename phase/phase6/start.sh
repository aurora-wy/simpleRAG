#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/phase6
{
    python -B phase6/test_policy.py
    if [[ -s runs/phase5/plans.csv ]]; then
        python -B phase6/parse_audit.py
    fi
    python -B -u phase6/experiment.py smoke
    python -B -u phase6/experiment.py all
} 2>&1 | tee -a runs/phase6/console.log
dest=phase6_results.tar.gz
if [[ -e "$dest" ]]; then
    dest="phase6_results_$(date +%Y%m%d_%H%M%S).tar.gz"
fi
tar --exclude='*/__pycache__' -czf "$dest" runs/phase6 phase6
tar -tzf "$dest" >/dev/null
echo "READY: $PWD/$dest"
