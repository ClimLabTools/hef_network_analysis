#!/usr/bin/env bash
# Steps 1-2: anomalies and networks for all experiments (betweenness dominates the runtime).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_preprocess.py "$@"
python scripts/02_build_networks.py "$@"
