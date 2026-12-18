#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
if [[ -n ${CANN_ENV_FILE:-} ]]; then source "$CANN_ENV_FILE"; fi
if [[ $# -ne 0 ]]; then echo "Configure the environment before starting this script." >&2; exit 2; fi
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
exec python -m utils.course notebooks
