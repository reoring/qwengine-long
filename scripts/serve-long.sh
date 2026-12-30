#!/usr/bin/env bash
# qwengine-long: adapted from SSHdotCodes' serve/serve_qwengine.sh (see NOTICE).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export QWENGINE_PLE_VRAM=1 QWENGINE_DFLASH_NVFP4_HEAD=1 QWENGINE_DFLASH_DRAFT_VOCAB=81920
export QWENGINE_DFLASH_NVFP4_MLP=1 QWENGINE_DFLASH_MATCH_TRUNC=0
export QWENGINE_DFLASH_DRAFT_TEMP_SCALE="${QWENGINE_DFLASH_DRAFT_TEMP_SCALE:-1.0}"
exec "${QWENGINE_BIN:-$root/build/apps/qwengine-serve}" \
  --model-dir "${MODEL_DIR:-$root/models/w4a8}" --dflash-dir "${DFLASH_DIR:-$root/models/dflash2}" \
  --model-id qwen4-35b-a3b-qwengine --host 127.0.0.1 --port "${PORT:-30067}" \
  --ctx 1048576 --prefill-chunk 4096 --kv k8v8 --dense fp8 --spec auto \
  --default-max-tokens 65536 "$@"
