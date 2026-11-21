#!/usr/bin/env bash
#SBATCH --job-name=debug_bash
#SBATCH --cluster=ascend
#SBATCH --partition=nextgen,debug-nextgen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=manga-%j.log

# Explicit submission only. Script-first invocation works with the user's wrapper.
# MANGA_STAGE=all sbatch scripts/ascend.sh --account=YOUR_PROJECT
set -euo pipefail
# Slurm runs a copy of this script from its spool dir, so under sbatch the repo is the submit dir.
MANGA_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MANGA_ROOT"
MANGA_CONFIG="${MANGA_CONFIG:-configs/ascend.yaml}"
MANGA_STAGE="${MANGA_STAGE:-all}"
# MANGA_CHAPTER=name reads input/name and writes output/name, so several chapters can run
# at once. Two jobs can share a node, so each job's Qwen server gets its own port.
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
