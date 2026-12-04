#!/usr/bin/env bash
# Translate a chapter on a Linux GPU machine: start the Qwen server, wait until it is ready,
# run the pipeline, stop the server. From the repository folder:
#   MANGA_CONFIG=configs/linux-en.yaml MANGA_CHAPTER=ch01 bash scripts/run.sh
# MANGA_CHAPTER=name reads input/name/ and writes output/name/; without it the config's own
# input and output are used. MANGA_STAGE runs one stage (default: all). The environments
# default to .venv-models and .venv-vllm in this folder (see MANGA_PYTHON below).
# On a batch scheduler, submit it with your own resource options, for example
#   sbatch --gpus=1 --cpus-per-task=8 --mem=64G --time=1:00:00 scripts/run.sh
set -euo pipefail
# Slurm runs a copy of this script from its spool dir, so under sbatch the repo is the submit dir.
MANGA_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MANGA_ROOT"
MANGA_CONFIG="${MANGA_CONFIG:-configs/linux.yaml}"
MANGA_STAGE="${MANGA_STAGE:-all}"
# Several chapters can run at once as separate batch jobs; two of them can share a node,
# so each job's Qwen server gets its own port.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export MANGA_PORT="${MANGA_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
fi
MANGA_PYTHON="${MANGA_PYTHON:-$MANGA_ROOT/.venv-models/bin/python}"
MANGA_SERVER_PYTHON="${MANGA_SERVER_PYTHON:-$MANGA_ROOT/.venv-vllm/bin/python}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

case "$MANGA_STAGE" in
  plan|doctor)
    exec "$MANGA_PYTHON" -m manga_pipeline "$MANGA_STAGE" --config "$MANGA_CONFIG"
    ;;
  all|audit|reconcile|context|translate|qa)
    if [[ "${MANGA_START_SERVER:-1}" == "1" ]]; then
      server_log="logs/qwen-${SLURM_JOB_ID:-local}.log"
      "$MANGA_SERVER_PYTHON" -m manga_pipeline serve --config "$MANGA_CONFIG" >"$server_log" 2>&1 &
      server_pid=$!
      "$MANGA_PYTHON" - "$MANGA_CONFIG" "$server_pid" "$server_log" <<'PY'
import json, os, sys, time, urllib.error, urllib.request
from manga_pipeline.cli import load_run_config
config = load_run_config(sys.argv[1])
pid = int(sys.argv[2])
url = config['vlm']['endpoint'].rstrip('/') + '/models'
deadline = time.monotonic() + 900
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit(f'Qwen server exited; inspect {sys.argv[3]}')
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            models = json.load(response)
        if any(x['id'] == config['vlm']['model'] for x in models.get('data', [])):
            break
    except (OSError, ValueError, urllib.error.URLError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f'Qwen server not ready after 900 seconds; inspect {sys.argv[3]}')
PY
    fi
    ;;
  prepare|detect|ocr|render|export) ;;
  *) echo "Unknown MANGA_STAGE: $MANGA_STAGE" >&2; exit 2 ;;
esac
"$MANGA_PYTHON" -m manga_pipeline run --config "$MANGA_CONFIG" --stage "$MANGA_STAGE"
