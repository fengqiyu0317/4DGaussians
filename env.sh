# Thor build/runtime configuration. Run: source env.sh; uv sync --locked.
# Python packages live in .venv; CUDA compilation and caches stay project-local.
_four_dgs_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export VIRTUAL_ENV="$_four_dgs_root/.venv"
export PATH="$VIRTUAL_ENV/bin:$HOME/.local/bin:/usr/local/cuda-13.0/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST=11.0 TACKER_CUDA_ARCH=sm_110 TACKER_GPU_NAME="NVIDIA Thor"
export TORCH_EXTENSIONS_DIR="$_four_dgs_root/.cache/torch_extensions"
export XDG_CACHE_HOME="$_four_dgs_root/.cache/xdg"
export CUDA_CACHE_PATH="$_four_dgs_root/.cache/cuda"
export MPLCONFIGDIR="$_four_dgs_root/.cache/matplotlib"
export TMPDIR="$_four_dgs_root/.cache/tmp"
export MAX_JOBS=3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export UV_CONCURRENT_BUILDS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR"
unset _four_dgs_root
