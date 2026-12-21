#!/usr/bin/env bash
# Linux quickstart for NemoChonk-Nano-95B on consumer 12 GB+ GPUs with 16 GB+ RAM (CPU MoE offloading).
# Requires llama-server built from pinned commit c6a808e3c4b9dfd7f1691a891137490d6046c223 with CUDA.
#
# Verification behavior:
#   - Any model whose filename appears in MANIFEST (default: <repo>/SHA256SUMS), including
#     released GGUFs and locally reconstructed 192E, is verified offline via SHA-256 before launch.
#     A digest mismatch always aborts launch.
#   - Custom/local builds not listed in SHA256SUMS fail closed by default; either provide a
#     custom MANIFEST=/path/to/SHA256SUMS or opt in explicitly with ALLOW_UNVERIFIED=1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="${1:-models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf}"
CPU_MOE="${CPU_MOE:-}"
CONTEXT="${CONTEXT:-2048}"
PORT="${PORT:-8080}"
SERVER="${LLAMA_SERVER:-llama-server}"
MANIFEST="${MANIFEST:-$REPO_ROOT/SHA256SUMS}"
ALLOW_UNVERIFIED="${ALLOW_UNVERIFIED:-0}"

die() {
  echo "Error: $*" >&2
  exit 1
}

is_uint() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

if [[ ! -f "$MODEL" ]]; then
  die "Model file not found: $MODEL"
fi

is_uint "$PORT" && (( PORT >= 1 && PORT <= 65535 )) || die "Invalid PORT: $PORT (expected 1..65535)"
is_uint "$CONTEXT" && (( CONTEXT >= 256 && CONTEXT <= 131072 )) || die "Invalid CONTEXT: $CONTEXT (expected 256..131072)"

if [[ -z "${THREADS:-}" ]]; then
  CORES="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"
  is_uint "$CORES" || CORES=8
  THREADS=$(( CORES / 2 ))
  (( THREADS < 4 )) && THREADS=4
fi
is_uint "$THREADS" && (( THREADS >= 1 && THREADS <= 128 )) || die "Invalid THREADS: $THREADS (expected 1..128)"

MODEL_BASE="$(basename "$MODEL")"
if [[ -z "$CPU_MOE" ]]; then
  case "$MODEL_BASE" in
    *192E*) (( CONTEXT > 2048 )) && CPU_MOE=22 || CPU_MOE=20 ;;
    *224E*) CPU_MOE=26 ;;
    *)      CPU_MOE=16 ;;
  esac
fi
is_uint "$CPU_MOE" && (( CPU_MOE >= 0 && CPU_MOE <= 40 )) || die "Invalid CPU_MOE: $CPU_MOE (expected 0..40)"

validate_cache_type() {
  case "$1" in
    ""|f16|q8_0|q4_0) ;;
    *) die "Invalid KV cache type: $1 (expected f16, q8_0, or q4_0)" ;;
  esac
}
validate_cache_type "${CACHE_TYPE_K:-}"
validate_cache_type "${CACHE_TYPE_V:-}"

if [[ -n "${REASONING_BUDGET:-}" ]]; then
  [[ "$REASONING_BUDGET" =~ ^-?[0-9]+$ ]] && (( REASONING_BUDGET >= -1 && REASONING_BUDGET <= 1048576 )) \
    || die "Invalid REASONING_BUDGET: $REASONING_BUDGET (expected -1..1048576)"
fi

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$1" | awk '{print tolower($1)}'
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import hashlib, pathlib, sys; print(hashlib.file_digest(pathlib.Path(sys.argv[1]).open("rb"), "sha256").hexdigest().lower())' "$1"
  elif command -v python >/dev/null 2>&1; then
    python -c 'import hashlib, pathlib, sys; print(hashlib.file_digest(pathlib.Path(sys.argv[1]).open("rb"), "sha256").hexdigest().lower())' "$1"
  else
    die "No SHA-256 tool available (need sha256sum, shasum, or python3)"
  fi
}

lookup_manifest_digest() {
  local manifest_file="$1"
  local target_name="$2"
  local line digest path found=""
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -z "$line" ]] && continue
    digest="${line%%  *}"
    path="${line#*  }"
    if [[ "$digest" == "$line" ]]; then
      die "Malformed line in manifest $manifest_file: $line"
    fi
    if [[ ! "$digest" =~ ^[0-9a-fA-F]{64}$ ]]; then
      die "Invalid SHA-256 digest in manifest $manifest_file for $path"
    fi
    if [[ "$path" == "$target_name" ]]; then
      digest="${digest,,}"
      if [[ -n "$found" && "$found" != "$digest" ]]; then
        die "Conflicting SHA-256 entries for $target_name"
      fi
      found="$digest"
    fi
  done < "$manifest_file"
  printf '%s\n' "$found"
}

EXPECTED_SHA=""
if [[ -f "$MANIFEST" ]]; then
  EXPECTED_SHA="$(lookup_manifest_digest "$MANIFEST" "$MODEL_BASE")"
  if [[ -n "$EXPECTED_SHA" ]]; then
    ACTUAL_SHA="$(sha256_of "$MODEL")"
    if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
      die "SHA-256 mismatch for $MODEL: expected $EXPECTED_SHA, got $ACTUAL_SHA"
    fi
    echo "Verified $MODEL_BASE ($ACTUAL_SHA)" >&2
  elif [[ "$ALLOW_UNVERIFIED" == "1" ]]; then
    echo "WARNING: $MODEL_BASE is not listed in $MANIFEST; continuing because ALLOW_UNVERIFIED=1." >&2
  else
    die "$MODEL_BASE is not listed in $MANIFEST. For custom/local builds, pass MANIFEST=/path/to/SHA256SUMS or set ALLOW_UNVERIFIED=1."
  fi
elif [[ "$ALLOW_UNVERIFIED" == "1" ]]; then
  echo "WARNING: Manifest $MANIFEST not found; continuing because ALLOW_UNVERIFIED=1." >&2
else
  die "Release manifest not found: $MANIFEST. Pass MANIFEST=/path/to/SHA256SUMS or set ALLOW_UNVERIFIED=1 for custom/local builds."
fi

if [[ ! -x "$SERVER" ]] && ! command -v "$SERVER" >/dev/null 2>&1; then
  die "Server executable not found: $SERVER"
fi

case "$MODEL_BASE" in
  NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf|NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf|NemoChonk-224E-MXFP4-Q8_0-v2.gguf)
    variant="${MODEL_BASE#NemoChonk-}"
    python_bin="$(command -v python3 || command -v python || true)"
    if [[ -n "$python_bin" ]]; then
      "$python_bin" "$SCRIPT_DIR/headroom.py" "${variant%%-*}" --context "$CONTEXT" --cpu-moe "$CPU_MOE" --advisory >&2 \
        || echo "WARNING: Could not check available RAM and VRAM." >&2
    fi
    ;;
esac

EXTRA_FLAGS=()
if (( CPU_MOE > 0 )); then
  EXTRA_FLAGS+=(--n-cpu-moe "$CPU_MOE")
fi
if [[ -n "${CACHE_TYPE_K:-}" ]]; then
  EXTRA_FLAGS+=(--cache-type-k "$CACHE_TYPE_K")
elif (( CONTEXT > 2048 )); then
  EXTRA_FLAGS+=(--cache-type-k q8_0)
fi
if [[ -n "${CACHE_TYPE_V:-}" ]]; then
  EXTRA_FLAGS+=(--cache-type-v "$CACHE_TYPE_V")
elif (( CONTEXT > 2048 )); then
  EXTRA_FLAGS+=(--cache-type-v q8_0)
fi
if [[ -n "${REASONING_BUDGET:-}" ]]; then
  EXTRA_FLAGS+=(--reasoning-budget "$REASONING_BUDGET")
fi

exec "$SERVER" \
  -m "$MODEL" \
  -ngl 99 \
  --fit off \
  -lm none \
  -c "$CONTEXT" \
  -np 1 \
  -fa on \
  -b 256 \
  -ub 128 \
  -t "$THREADS" \
  --jinja \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --host 127.0.0.1 \
  --port "$PORT" \
  "${EXTRA_FLAGS[@]}"
