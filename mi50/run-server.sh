#!/usr/bin/env bash
# Run llama-server with the tested dual-MI50 settings: Qwen3.8-27B Q8_0 + vision + DFlash2 drafter, tensor split.
# Every setting can be overridden by env var; extra arguments are passed through to llama-server.
#   MODELS   model dir (default ~/models)          SM      tensor | layer (default tensor)
#   HOST     bind address (default 127.0.0.1)      PORT    default 8080
#   CTX      total context (default 409600)        NP      parallel slots (default 2, so 2 x 204800)
#   DRAFT    q8 | q4 | none (default q8)           NMAX    drafted tokens per step (default 4)
#   DRAFT_DEV  GPU that runs the drafter and its mirror (default ROCm0)
#   SAMPLING  greedy | probabilistic: how drafts are sampled and verified (default greedy)
#   EFFORT   reasoning effort low|medium|high (default medium)
#   THINK    thinking-token cap per reply (default 8192)
#   CKPT     context checkpoints kept per slot, about 330 MB of host RAM each (default 6)
#   CACHE_RAM  host prompt cache limit in MiB (default 4096)
#   ROCM_RT  folder with newer ROCm runtime libraries, put ahead of the system ROCm (default
#            ~/rocm-runtime-7.2.4/opt/rocm-7.2.4/lib if mi50/setup/03-rocm-runtime.sh was run). The 7.1.1 runtime
#            leaks host memory while generating; 7.2.4 does not
#   GRAPHS   1 = record HIP graphs, 0 = off (default: on with ROCM_RT, off without, where they leak; same speed)
set -euo pipefail
RT=${ROCM_RT:-$HOME/rocm-runtime-7.2.4/opt/rocm-7.2.4/lib}; [ -e "$RT/libamdhip64.so.7" ] || RT=
[ "${GRAPHS:-${RT:+1}}" = 1 ] || export GGML_CUDA_DISABLE_GRAPHS=1   # the variable only has to exist
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/build-mi50/bin/llama-server}
M=${MODELS:-$HOME/models}
SM=${SM:-tensor}; DRAFT=${DRAFT:-q8}
SPEC=()
case $DRAFT in
  none) ;;
  q8|q4)
    D=$M/Qwen3.8-27B-DFlash2-$( [ "$DRAFT" = q4 ] && echo Q4_K_M || echo Q8_0 ).gguf
    export LLAMA_DFLASH_MIRROR_OUTPUT=1   # GPU-local copy of the target's output head for the drafter
    SPEC=(-md "$D" --spec-type draft-dflash --spec-draft-n-max "${NMAX:-4}"
          --spec-draft-override-tensor ".*=${DRAFT_DEV:-ROCm0}" --spec-draft-device "${DRAFT_DEV:-ROCm0}" -ngld 99
          --spec-draft-sampling "${SAMPLING:-greedy}") ;;
  *) echo "DRAFT must be q8, q4 or none"; exit 1 ;;
esac
export HSA_OVERRIDE_GFX_VERSION=9.0.6 HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1} HSA_XNACK=0 \
  HIP_GRAPH=1 AMD_LOG_LEVEL=0 GGML_CUDA_FATTN_PATH=force_convert GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16 \
  GPU_SINGLE_ALLOC_PERCENT=100 GPU_MAX_ALLOC_PERCENT=100 HSA_ENABLE_SDMA=1 \
  LD_LIBRARY_PATH=$(dirname "$BIN")${RT:+:$RT}:${ROCM:-/opt/rocm-7.1.1}/lib
exec "$BIN" -m "$M/Qwen3.8-27B-Q8_0.gguf" --mmproj "$M/mmproj-Qwen3.8-27B-Q8_0.gguf" \
  --load-mode none --alias Qwen3.8-27B --jinja \
  --chat-template-kwargs "{\"reasoning_effort\":\"${EFFORT:-medium}\"}" --reasoning on --reasoning-budget "${THINK:-8192}" \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
  -fa on -ngl 999 -b 2048 -ub "${UB:-384}" --ctx-checkpoints "${CKPT:-6}" --cache-ram "${CACHE_RAM:-$([ -n "$RT" ] && echo 8192 || echo 4096)}" \
  --device ROCm0,ROCm1 -sm "$SM" -mg 0 --pipeline-parallel off \
  --parallel "${NP:-2}" -c "${CTX:-409600}" --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" \
  "${SPEC[@]}" "$@"
