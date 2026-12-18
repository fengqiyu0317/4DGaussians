# Source with Bash. Device detection reads the device tree without initializing CUDA.
gsplat_ca_setup() {
    local root model="" device arch cuda python_bin cache
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
    if [[ -r /proc/device-tree/model ]]; then
        model=$(tr -d '\000' < /proc/device-tree/model)
    fi
    device=${GSPLAT_CA_BENCH_DEVICE:-$model}
    case "${device,,}" in
        *orin*) device=orin; arch=8.7; cuda=/usr/local/cuda-12.6 ;;
        *thor*) device=thor; arch=11.0; cuda=/usr/local/cuda-13.0 ;;
        *) echo 'Set GSPLAT_CA_BENCH_DEVICE to orin or thor.' >&2; return 1 ;;
    esac
    cuda=${GSPLAT_CA_BENCH_CUDA:-$cuda}
    if [[ ! -x "$cuda/bin/nvcc" ]]; then
        echo "nvcc missing under $cuda, check GSPLAT_CA_BENCH_CUDA" >&2
        return 1
    fi
    local venv=${GSPLAT_CA_BENCH_VENV:-}
    if [[ -z "$venv" && -x "$root/../4DGaussians/.venv/bin/python" ]]; then
        venv="$root/../4DGaussians/.venv"
    elif [[ -z "$venv" && "$device" == thor && -x /data/conda/envs/fastwam/bin/python ]]; then
        venv=/data/conda/envs/fastwam
    fi
    if [[ -n "$venv" ]]; then
        python_bin="$venv/bin"
    else
        python_bin=/usr/bin
    fi
    if [[ ! -x "$python_bin/python3" ]]; then
        echo "python3 missing under $python_bin, check GSPLAT_CA_BENCH_VENV" >&2
        return 1
    fi
    cache="$root/.cache"
    mkdir -p "$cache"/{extensions/"$device",xdg,cuda,tmp,torch,triton,config,matplotlib} || return 1
    if [[ -n "$venv" ]]; then
        export VIRTUAL_ENV="$venv"
    else
        unset VIRTUAL_ENV
    fi
    export PATH="$python_bin:$cuda/bin:$HOME/.local/bin:$PATH"
    export CUDA_HOME="$cuda" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$arch}"
    export TORCH_EXTENSIONS_DIR="$cache/extensions/$device" TORCH_HOME="$cache/torch"
    export XDG_CACHE_HOME="$cache/xdg" CUDA_CACHE_PATH="$cache/cuda"
    export TRITON_CACHE_DIR="$cache/triton" XDG_CONFIG_HOME="$cache/config"
    export MPLCONFIGDIR="$cache/matplotlib" PYTHONDONTWRITEBYTECODE=1
    export TMPDIR="$cache/tmp" TEMP="$cache/tmp" TMP="$cache/tmp" MAX_JOBS="${MAX_JOBS:-3}"
}
gsplat_ca_setup || { unset -f gsplat_ca_setup; return 1; }
unset -f gsplat_ca_setup
