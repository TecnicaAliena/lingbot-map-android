#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
venv="$HOME/.local/share/lingbot-map-android/venv"

if [[ ${1:-} == setup ]]; then
    [[ $(uname -m) == aarch64 ]] || { echo "An ARM64 Android device is required"; exit 1; }
    packages=(python python-pip python-torch python-numpy python-scipy python-pillow
        ffmpeg libexpat 'libc++' abseil-cpp libprotobuf)
    if ! python -c 'import pyexpat, torch, numpy, scipy, PIL' 2>/dev/null ||
        ! ffmpeg -version >/dev/null 2>&1; then
        apt-get update
        apt-get install -y "${packages[@]}"
    fi
    python -c 'import pyexpat'
    python -m venv --system-site-packages "$venv"
    "$venv/bin/python" -m pip install --disable-pip-version-check --progress-bar off \
        einops tqdm typing-extensions filelock "setuptools<82" sympy networkx jinja2 fsspec
    "$venv/bin/python" -c 'import torch, numpy, scipy, PIL, einops; print(torch.__version__, torch.ones(1).device)'
    exit
fi

if [[ ! -x "$venv/bin/python" ]]; then
    echo "Run this first: bash termux.sh setup"
    exit 1
fi

if [[ ${1:-} == serve ]]; then
    shift
    exec "$venv/bin/python" "$root/tools/serve_android.py" "$@"
fi

exec "$venv/bin/python" "$root/lingbot_android.py" "$@"
