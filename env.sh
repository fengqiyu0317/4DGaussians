# Standalone gsplat_ca microbenchmark environment for Thor (sm_110, CUDA 13.0).
# Reuses the sibling 4DGaussians/.venv Python/PyTorch runtime while keeping
# compiled CUDA extensions and caches local to this repository.
# Usage: source env.sh
_bench_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_default_venv="$(cd -- "$_bench_root/.." && pwd)/4DGaussians/.venv"
export VIRTUAL_ENV="${GSPLAT_CA_BENCH_VENV:-$_default_venv}"
export PATH="$VIRTUAL_ENV/bin:$HOME/.local/bin:/usr/local/cuda-13.0/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-11.0}"
export TORCH_EXTENSIONS_DIR="$_bench_root/.cache/torch_extensions"
export XDG_CACHE_HOME="$_bench_root/.cache/xdg"
export CUDA_CACHE_PATH="$_bench_root/.cache/cuda"
export TMPDIR="$_bench_root/.cache/tmp"
export MAX_JOBS="${MAX_JOBS:-3}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TMPDIR"
unset _bench_root _default_venv
