#!/bin/sh
# IronMule installer. No admin rights, nothing outside your home directory:
#   curl -fsSL https://raw.githubusercontent.com/Tobayko/IronMule/main/install.sh | sh
# It installs uv (https://docs.astral.sh/uv/) if it is missing, then IronMule as an isolated
# command-line tool with its own Python. Linux machines with an NVIDIA GPU get the CUDA build,
# other Linux machines the CPU build (slow, but it answers; CPU4).
set -eu

source_spec="${IRONMULE_SOURCE:-git+https://github.com/Tobayko/IronMule}"  # override: a local checkout
case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) package="ironmule" ;;
  Linux/*)
    if command -v nvidia-smi >/dev/null 2>&1; then
      package="ironmule[cuda]"
    else
      echo "No NVIDIA GPU found (no nvidia-smi): installing the CPU build, which is much slower." >&2
      package="ironmule[cpu]"
    fi ;;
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
