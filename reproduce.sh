#!/usr/bin/env bash
# Tests and the experiments, with the commands of README.md.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp3_checks
python -m exp.exp3_jump_settings
