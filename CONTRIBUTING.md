# Contributing

Issues and pull requests are welcome.

For a first contribution, start with the [README](README.md), install the
[GitHub release](https://github.com/Tobayko/IronMule/releases/latest), and use the checkout installation below
when you need the test suite or source tree. Performance and correctness changes need
the evidence described in the research repository's ledger
([research/LEDGER.md](https://github.com/Tobayko/IronMule-Research/blob/main/research/LEDGER.md)
in [IronMule-Research](https://github.com/Tobayko/IronMule-Research)).

## Start at the backlog

**[`docs/BACKLOG.md`](docs/BACKLOG.md) is the work list for anything meant to make the
runtime faster.** Every open hypothesis is there with its mechanism, the evidence for
and against it, a test, and the result that would close it.

Read **Tier 0** before proposing an optimisation. It lists what has already been
measured and rejected, in this project and in the one it grew out of — a draft model
for speculation, compiling decode subgraphs on a growing cache, projection fusion as a
decode win, a dedicated `M=1` fast path, and more. Each cost real GPU time to learn.

Three conventions keep that file usable, and a pull request that touches it is expected
to follow them:

1. **Work from it.** If the work is not an entry, add it as one first. An entry needs a
   mechanism and a kill criterion — what result would close it for good. Without a kill
   criterion it is a wish, not a hypothesis.
2. **Delete what is finished.** An answered entry leaves its tier in the same pull
   request that answers it. The result moves to the research repository's
   `research/LEDGER.md` if it shipped, or to Tier 0 as one line with its number and
   experiment ID if it was rejected. A backlog that keeps its corpses stops describing
   what is left to do. If the research repository is out of reach, the protocol and the
   result go into the entry itself, which says that its ledger entry is still owed.
3. **Put back what you learn.** A new idea, a new dead end, a number that surprised you
   — the same day, even half-formed, even if it is probably wrong.

## The one rule that matters here

**A performance claim needs a measurement.**

If a change is meant to be faster, say how you measured it and against what
baseline. The research repository's `research/LEDGER.md` shows the format that is used
throughout this project: a question, competing explanations, criteria fixed before the
run, the result, and what it does not show.

Many experiments in that ledger and in Tier 0 exist because a promising idea turned
out not to work. Negative results are kept, not deleted — they are the reason the
positive ones are worth anything.

## Practical

```bash
pip install -e ".[dev]"
pytest tests/engine -q -m "not integration"   # fast, no model needed
pytest tests/engine -q -m integration         # needs a local model snapshot
python -m ironmule.benchmark --requests 6 --max-tokens 48
```

On Linux without a GPU, install `".[cpu,dev]"` instead: the same suites run on MLX's
CPU build (CI runs them this way; macOS is out of CI since 2026-11-17, see AGENTS.md).

`tests/engine/` is the engine package's own suite and runs on any Mac. A handful of
files directly under `tests/` -- the learned-dispatch lifecycle, the portable-collection
suite, `friday_evidence`'s own contract tests, and the two claims-vs-evidence checks --
test the same shipped packages and run the same way; `tests/conftest.py` only excludes a
file that imports `mlx` when `mlx` itself is not installed.

Before opening an environment or installation issue, run `ironmule doctor` and include
its output. To share a result from another Mac, use the [benchmark issue template](.github/ISSUE_TEMPLATE/benchmark_submission.md)
and paste the complete benchmark output.

A change that touches the executor, the plans or the cache must keep
`tests/engine/test_ironmule_runtime.py` green. Those tests cover token identity, stop
reasons, ragged lengths, early finishers, reversed order, staggered arrival, group
widths one to four, fallback, and the absence of state aliasing.

Releases follow [`docs/RELEASING.md`](docs/RELEASING.md).

## Optional local tooling

[ProjectAtlas](https://github.com/styler-ai/ProjectAtlas) is a repository-navigation
tool some of this project's development uses. It is not a dependency of IronMule and
nothing in the package, the tests or CI imports it. Clone it beside your checkout if
you want it:

```bash
git clone https://github.com/styler-ai/ProjectAtlas.git ProjectAtlas
```

`ProjectAtlas/` is ignored, so the clone stays out of the repository.

## Commits, branches and attribution

- **Conventional Commits.** `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`,
  `assets:`. Subject at most 72 characters, imperative. The body explains why, not what
  changed line by line, and ends with one `Verified: <what you ran>` line.
- **One logical change per commit.** A commit whose body needs to enumerate five
  unrelated changes is five commits.
- **Branch names** are `feat/<topic>`, `fix/<topic>`, `docs/<topic>` or
  `research/<topic>`. Never name a branch after the tool that produced it yourself; a
  branch an agent harness assigns (such as `claude/<name>`) is kept as assigned, and the
  pull request title names the topic.
- **Attribution.** Where a tool materially authored code, add a single trailer naming that
  tool, for Claude `Co-Authored-By: Claude <noreply@anthropic.com>`. No model version, no
  session link, no generated-with footer in the commit body or the pull request
  description, even when the tool or its harness suggests them.
- **No emoji** in commits, pull requests, documentation, code comments or figure
  captions.
- **English everywhere.** German is allowed only in `docs/ARBEITSJOURNAL.md`, the
  private work journal.
- **No local paths, host names or personal addresses** in a tracked file. Before
  committing, grep the diff for `/Users/`, `~/` and mail domains.

## Contributions and licence

IronMule is open source under the [Apache License 2.0](LICENSE.md). Contributions are
accepted under the same licence (section 5 of the licence); no copyright assignment is
required.
