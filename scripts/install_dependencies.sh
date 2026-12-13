#!/usr/bin/env bash
# Run after activating the Conda environment documented in README.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu129
mkdir -p dependencies
if [[ ! -d dependencies/vllm-duo ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/meihant/vllm-duo.git dependencies/vllm-duo
fi
git -C dependencies/vllm-duo checkout 5807d0b85c187b17706e5b739c202cd7c553192b
python -m pip install vllm==0.11.2 -r dependencies/vllm-duo/requirements/build.txt -r requirements.txt
python -m pip download --no-deps vllm==0.11.2 --dest dependencies/wheels
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION="$(find "$PWD/dependencies/wheels" -name 'vllm-0.11.2-*.whl' -print -quit)" \
  python -m pip install --no-build-isolation --no-deps -e dependencies/vllm-duo
