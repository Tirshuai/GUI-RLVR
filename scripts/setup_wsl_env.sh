#!/usr/bin/env bash
# Setup script for WSL2 (Ubuntu 22.04/24.04) or rented Linux GPU instances.
# Keeps heavy caches & conda packages on /mnt/d (in WSL2) or /data (on cloud) to protect root disk.
set -euo pipefail

# Detect WSL2 vs Linux cloud server
if grep -qi microsoft /proc/version 2>/dev/null; then
    STORAGE_ROOT="/mnt/d/Research/runtime"
else
    STORAGE_ROOT="/data/gui_rlvr_runtime"
fi

mkdir -p "${STORAGE_ROOT}"/{conda/envs,conda/pkgs,cache/huggingface,cache/modelscope,cache/pip,tmp}

echo ">>> Configuring cache environment variables under ${STORAGE_ROOT}"
cat <<EOF >> ~/.bashrc

# === GUI-RLVR Storage & Cache Paths ===
export CONDA_PKGS_DIRS="${STORAGE_ROOT}/conda/pkgs"
export HF_HOME="${STORAGE_ROOT}/cache/huggingface"
export MODELSCOPE_CACHE="${STORAGE_ROOT}/cache/modelscope"
export PIP_CACHE_DIR="${STORAGE_ROOT}/cache/pip"
export TMPDIR="${STORAGE_ROOT}/tmp"
EOF

echo ">>> Done. Reload shell with: source ~/.bashrc"
echo ">>> Recommended: create two isolated environments once Miniconda is installed:"
echo "    conda create -p ${STORAGE_ROOT}/conda/envs/gui-sft python=3.11 -y"
echo "    conda create -p ${STORAGE_ROOT}/conda/envs/gui-rl  python=3.11 -y"
