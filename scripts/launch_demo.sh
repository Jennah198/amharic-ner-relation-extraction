#!/usr/bin/env bash
# One-command demo launcher for the presentation:
#   web site + FastAPI :8000 -> Gradio UI :7860 (-> TensorBoard :6006 with --tb)
# Stop everything with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src
pids=()
# wait_for <url> <pid> <log>: stop with the log instead of waiting forever
wait_for() {
  for _ in $(seq 120); do
    kill -0 "$2" 2>/dev/null || { echo " failed"; tail -n 20 "$3"; exit 1; }
    curl -fs -o /dev/null "$1" && { echo " ok"; return; }
    echo -n "."; sleep 1
  done
  echo " timed out, see $3"; exit 1
}
mkdir -p logs
cleanup() { echo; echo "stopping demo..."; kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

uvicorn api.main:app --port 8000 > logs/api.log 2>&1 & pids+=($!)
echo -n "starting API "
wait_for http://127.0.0.1:8000/health "${pids[-1]}" logs/api.log

AMNER_API_URL=http://127.0.0.1:8000 python app/gradio_app.py > logs/gradio.log 2>&1 & pids+=($!)
echo -n "starting UI "
wait_for http://127.0.0.1:7860 "${pids[-1]}" logs/gradio.log

if [[ "${1:-}" == "--tb" ]]; then
  tensorboard --logdir runs --port 6006 > logs/tensorboard.log 2>&1 & pids+=($!)
  echo "TensorBoard: http://127.0.0.1:6006"
fi
echo "API docs:    http://127.0.0.1:8000/docs"
echo "Web site:    http://127.0.0.1:8000"
echo "Gradio UI:   http://127.0.0.1:7860"
(xdg-open http://127.0.0.1:8000 >/dev/null 2>&1 || true)
wait
