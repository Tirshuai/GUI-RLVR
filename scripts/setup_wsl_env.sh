#!/usr/bin/env bash
# Setup script for WSL2 (Ubuntu 22.04/24.04) or rented Linux GPU instances.
# Keeps heavy caches (HF/ModelScope/pip) on /mnt/d (in WSL2) or /data (on cloud) to protect root disk.
set -euo pipefail

IS_WSL=0
if grep -qi microsoft /proc/version 2>/dev/null; then
    IS_WSL=1
    STORAGE_ROOT="/mnt/d/Research/runtime"
else
    STORAGE_ROOT="/data/gui_rlvr_runtime"
fi

mkdir -p "${STORAGE_ROOT}"/{cache/huggingface,cache/modelscope,cache/pip}

# Remove previous GUI-RLVR block idempotently if re-run
if [[ -f ~/.bashrc ]]; then
    python3 - <<'PY'
from pathlib import Path
p = Path.home() / ".bashrc"
text = p.read_text(encoding="utf-8")
start = "# === GUI-RLVR Storage & Cache Paths ==="
end = "# === END GUI-RLVR Storage & Cache Paths ==="
if start in text and end in text:
    before = text.split(start, 1)[0].rstrip()
    after = text.split(end, 1)[1].lstrip()
    text = (before + "\n\n" + after).strip() + "\n"
elif start in text:
    # Legacy block without END marker: strip only the known GUI-RLVR lines instead of truncating EOF.
    drop_prefixes = (
        start,
        "export CONDA_PKGS_DIRS=",
        "export HF_HOME=",
        "export MODELSCOPE_CACHE=",
        "export PIP_CACHE_DIR=",
        "export TMPDIR=",
    )
    kept = [line for line in text.splitlines() if not line.startswith(drop_prefixes)]
    text = "\n".join(kept).strip() + "\n"
p.write_text(text, encoding="utf-8")
PY
fi

echo ">>> Configuring cache environment variables under ${STORAGE_ROOT}"
if [[ "${IS_WSL}" -eq 1 ]]; then
    # Note: Keep Conda pkgs/envs & TMPDIR on WSL2 native ext4 (NOT /mnt/d NTFS),
    # because Linux packages like ncurses rely on case-sensitive paths and symlinks.
    cat <<EOF >> ~/.bashrc

# === GUI-RLVR Storage & Cache Paths ===
export HF_HOME="${STORAGE_ROOT}/cache/huggingface"
export MODELSCOPE_CACHE="${STORAGE_ROOT}/cache/modelscope"
export PIP_CACHE_DIR="${STORAGE_ROOT}/cache/pip"
# === END GUI-RLVR Storage & Cache Paths ===
EOF
    echo ">>> Done (WSL2 mode: HF/ModelScope/pip caches on /mnt/d; Conda stays on Linux ext4)."
    echo ">>> Reload shell with: source ~/.bashrc"
    echo ">>> Then run: conda create -n gui-sft python=3.11 -y"
else
    mkdir -p "${STORAGE_ROOT}"/{conda/envs,conda/pkgs,tmp}
    cat <<EOF >> ~/.bashrc

# === GUI-RLVR Storage & Cache Paths ===
export CONDA_PKGS_DIRS="${STORAGE_ROOT}/conda/pkgs"
export HF_HOME="${STORAGE_ROOT}/cache/huggingface"
export MODELSCOPE_CACHE="${STORAGE_ROOT}/cache/modelscope"
export PIP_CACHE_DIR="${STORAGE_ROOT}/cache/pip"
export TMPDIR="${STORAGE_ROOT}/tmp"
# === END GUI-RLVR Storage & Cache Paths ===
EOF
    echo ">>> Done (Linux server mode). Reload shell with: source ~/.bashrc"
    echo ">>> Recommended: create isolated environments:"
    echo "    conda create -p ${STORAGE_ROOT}/conda/envs/gui-sft python=3.11 -y"
    echo "    conda create -p ${STORAGE_ROOT}/conda/envs/gui-rl  python=3.11 -y"
fi
