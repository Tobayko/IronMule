# Releasing

Maintainer notes. A release consists of an annotated tag and a GitHub release.
Publishing to PyPI needs separate authorization.

**0.2.0 downloads.** The [release notes](releases/v0.2.0.md) link to a
[pinned GitHub directory](https://github.com/Tobayko/IronMule/tree/0df8c9ce769d8e51f8e8f79555e286d71a536eab/v0.2.0)
with the wheel, source distribution, two figures, installed chat report and
checksums. Use these links for this version. The GitHub upload service
rejected authentication for native attachments. The annotated source tag
is unchanged. For 0.2.0, use the download URLs in the published release or
on `main` in place of the earlier links inside the source archive.

## Before tagging

```bash
pytest -m "not integration"                 # the full suite, green
python tools/make_figures.py --check        # figures still match their evidence
python -m build                             # wheel and sdist
python -m twine check --strict dist/*
```

Then install the wheel into a clean virtual environment **outside the checkout** and run
the quick start, so the test cannot pass by importing the source tree:

```bash
checkout=$PWD
work=$(mktemp -d)
python -m venv "$work/venv"
cd "$work"
. venv/bin/activate
python -m pip install "$checkout/dist/ironmule-0.2.0-py3-none-any.whl[cpu]"
python -m pip check
ironmule --version
ironmule doctor || test "$?" -eq 1
ironmule models list
ironmule serve --help
```

The [Linux workflow](../.github/workflows/ci.yml) runs Python 3.12 with MLX CPU,
the Rust libraries and a separate wheel smoke test on push and pull request.
`doctor` can report a missing prerequisite with status 1. Investigate it before
using that feature. A traceback or usage error is a failure. Review the full
test reports, confirm the shipped package contains the expected sources and
exercise an upgrade from the previous release as well as a fresh install.

## Installed chat and restart check

For changes to GGUF startup or learning, exercise the installed wheel outside
the checkout. This opt-in Linux CPU check requires the [build tools](HTTP.md#from-the-installed-command)
and [Rust toolchain](LIVE_LEARNING.md#install-the-learning-libraries-on-linux).
Supply the upstream `llama_cpp_python-0.3.38.tar.gz` source release and a local
Qwen3.5-0.8B Q4_K_M chat model with SHA-256
`bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
Use an executable temporary filesystem and the same environment as above.

```bash
ironmule ggml build --archive /path/to/llama_cpp_python-0.3.38.tar.gz --output ./ggml-cpu
ironmule ggml check ./ggml-cpu
ironmule native build --output ./ironmule-libs
export IRONMULE_NATIVE_DIR="$PWD/ironmule-libs"
ironmule native check
ironmule doctor --ggml-dir ./ggml-cpu --native-dir ./ironmule-libs --ggml cpu --json
python -I "$checkout/tools/check_installed_chat.py" \
  --wheel "$checkout/dist/ironmule-0.2.0-py3-none-any.whl" \
  --gguf /path/to/Qwen3.5-0.8B-Q4_K_M.gguf \
  --ggml-dir ./ggml-cpu --native-dir ./ironmule-libs > installed-chat.json
ironmule ggml check ./ggml-cpu
```

The [check](../tools/check_installed_chat.py) compares the installed package
with the specified wheel before and after the run. It includes the wheel and
model SHA-256 digests in the report. It uses a fresh temporary state
directory, two local starts, bearer authentication, two CPU threads, three
slots of 2,048 tokens, mixed client counts and a fixed idle opportunity.
It checks the answers of 109 requests and 25 after restart, pause and
resume, the live timing window, learning identity and measured updates.
The report samples Dream after five and seven seconds of idle time. If the
first sample is waiting for new observations, the counters must stay fixed.
Inspect the exit status and the JSON before attaching it to a release. The
counts cover repeated arithmetic prompts. They cannot establish general
accuracy, a scheduling gain, GPU performance or a new generation.

## Tagging

`ironmule/_version.py` is the single source of truth for the version. The tag is
`v<version>`, annotated, on a commit whose CI is green. Confirm that the
tested commit, the remote main branch and the sources you built all agree.
From the clean checkout, run

```bash
git tag -a v0.2.0 -m "IronMule 0.2.0"
git push origin refs/tags/v0.2.0
```

Render the figures in the [release notes](releases/v0.2.0.md) from the
committed SVGs. In a clean output directory, stage only the two verified
packages and the reviewed public attachments. For example, with the
installed chat report above, run

```bash
for metric in throughput ttft; do
  inkscape "docs/assets/mixed-$metric.svg" --export-width=1140 \
    --export-filename="dist/mixed-$metric.png"
done
cp "$work/installed-chat.json" dist/
(cd dist && sha256sum *.whl *.tar.gz *.png *.json > SHA256SUMS)
gh release create v0.2.0 --verify-tag --draft --title "IronMule 0.2.0" \
  --notes-file docs/releases/v0.2.0.md dist/*
```

Check the annotated tag target, asset digests and release links in the draft.
Publish it with `gh release edit v0.2.0 --draft=false --latest`. Download the
published assets into a new directory and run `sha256sum -c SHA256SUMS`
against the local manifest.

## Publishing to PyPI

The project is distributed via the repository and GitHub Releases. PyPI
publication is outside this checklist. Keep research files, private settings,
logs and unreviewed output out of public packages.

## The social preview

GitHub takes the social preview image from repository settings, not from the tree.
Upload `docs/assets/social-preview.png` under Settings, General, Social preview. The
SVG beside it is the source; regenerate the PNG with
`rsvg-convert -w 1280 -h 640 docs/assets/social-preview.svg -o docs/assets/social-preview.png`.
