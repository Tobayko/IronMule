#!/bin/sh
# IronMule installer. No admin rights, nothing outside your home directory:
#   curl -fsSL https://raw.githubusercontent.com/Tobayko/IronMule/main/install.sh | sh
# It installs uv (https://docs.astral.sh/uv/) if it is missing, then IronMule as an isolated
# command-line tool with its own Python. Linux defaults to CPU unless a GPU
# is visible. IRONMULE_INSTALL_BACKEND=cpu or cuda selects explicitly.
set -eu

visible_nvidia_board() {
  case "${CUDA_VISIBLE_DEVICES-unset}" in ""|-1|none|void) return 1 ;; esac
  case "${NVIDIA_VISIBLE_DEVICES-unset}" in ""|-1|none|void) return 1 ;; esac
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  command -v timeout >/dev/null 2>&1 || return 1
  indices=$(timeout -k 2 5 nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null) || return 1
  # A driver error or a machine with no GPU can produce text and exit zero.
  case "${indices%%'
'*}" in ""|*[!0-9]*) return 1 ;; esac
}

source_spec="${IRONMULE_SOURCE:-git+https://github.com/Tobayko/IronMule}"  # override: a local checkout
case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) package="ironmule" ;;
  Linux/*)
    backend=${IRONMULE_INSTALL_BACKEND:-auto}
    case "$backend" in
      cpu|cuda) ;;
      auto)
        if visible_nvidia_board; then
          backend=cuda
        else
          echo "No visible NVIDIA GPU confirmed. Set IRONMULE_INSTALL_BACKEND=cuda to select CUDA explicitly." >&2
          backend=cpu
        fi ;;
      *) echo "IRONMULE_INSTALL_BACKEND must be auto, cpu or cuda." >&2; exit 2 ;;
    esac
    echo "Installing IronMule for Linux ($backend)." >&2
    package="ironmule[$backend]" ;;
  *)
    echo "IronMule needs an Apple Silicon Mac or Linux, not $(uname -s)/$(uname -m)." >&2
    exit 1 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  PATH="$HOME/.local/bin:$PATH"
fi

# Refresh the project when rerunning the installer, even with a warm uv cache.
# uv rejects refresh requests in offline mode, including local wheel installs.
case "${UV_OFFLINE:-}" in
  ""|0|false|FALSE) set -- --refresh-package ironmule ;;
  *) set -- ;;
esac
uv tool install --force "$@" --python 3.12 "$package @ $source_spec"
tool_dir=$(uv tool dir --bin)
installed="$tool_dir/ironmule"
"$installed" --version
resolved=$(command -v ironmule || true)
if [ -z "$resolved" ]; then
  uv tool update-shell
  echo "Open a new terminal to use ironmule."
elif [ "$resolved" != "$installed" ]; then
  echo "Another ironmule command comes first on PATH. Use the installed path below." >&2
fi

echo
echo "Start a local chat"
if [ "$resolved" = "$installed" ]; then
  echo "  ironmule start"
else
  printf '  "%s" start\n' "$installed"
fi
