# The local experience journal

IronMule's experience journal stores diagnostics and training observations across
runs. Its records contain a kind, a scope, a JSON payload, and optional
artifacts and links to earlier observations. A scope identifies the conditions
under which the observation was made. Each consumer decides which conditions it
requires to reuse an observation. See the [journal API](../ironmule/experience.py).

## Find and inspect the journal

The default directory is `$HOME/.ironmule/experience`. For a serving instance with
a custom state directory or a CUDA Dream session, use its state directory's
`experience` subdirectory. `IRONMULE_HOME` changes the default state directory.
`IRONMULE_EXPERIENCE_DIR` overrides the journal location for both integrations
and the CLI. The CLI's `--directory` flag explicitly selects a journal and
must come before the command.

```sh
python -m ironmule.experience --directory "$HOME/.ironmule/experience" verify
python -m ironmule.experience --directory "$HOME/.ironmule/experience" entries
```

`verify` reports the schema version, journal identity, chain head, and counts
of records and artifacts. `entries` returns JSON in append order, with artifact
digests and an `imported` flag on each row. These commands create an empty
journal when neither journal file exists. To read a specific artifact in Python,
use `Memory(path).read_artifact(record_id, artifact_name)`. See the
[CLI implementation](../ironmule/_experience_cli.py).

## Exchange data or recover the journal

Use `export` and `import` to exchange observations. An export includes all
records and their artifact bytes. An import verifies its contents, adds records
in one transaction, preserves dependency links, and marks new records as
imported. Repeating the import skips existing IDs and preserves their existing
provenance. An export checksum verifies content consistency. Anyone who can
edit the archive can recompute that checksum. Review an archive's contents
before sharing it because exports include scoped metadata and opaque artifacts
without redaction or encryption.

```sh
python -m ironmule.experience --directory /path/to/experience export /path/to/observations.zip
python -m ironmule.experience --directory /path/to/other/experience import /path/to/observations.zip
```

Use `backup` and `restore` for recovery of the original journal. The backup
authenticates its manifest with the private `experience.key`. Keep that key
securely available for recovery, including after a disk loss. Restore requires
the original key in the destination journal directory and preserves the
snapshot's local and imported provenance. It verifies the backup before
replacing the database, so it can recover a damaged database without opening
it. Restore replaces journal contents with the snapshot. Records written
after the snapshot are absent from the restored journal.

```sh
python -m ironmule.experience --directory /path/to/experience backup /path/to/recovery.zip
python -m ironmule.experience --directory /path/to/experience restore /path/to/recovery.zip
python -m ironmule.experience --directory /path/to/experience verify
```

The journal requires a private directory owned by the current user. It stores
`experience.sqlite3` and `experience.key` there and checks canonical record
hashes, the ordered digest chain, dependency order, and artifact digests.
Verification also runs SQLite's integrity check. Appending fails if the
existing journal fails verification. Archive import treats artifact contents
as bytes. Backup and export contain the journal only. Other runtime state,
builds and study files have their own storage. See the
[journal store](../ironmule/_experience_store.py) and
[archive implementation](../ironmule/_experience_archive.py).

## Automatic writers and readers

- **Live scheduling learner.** When active, the live learner resumes from its
  own scoped checkpoint file. Its background writer also archives checkpoint
  copies and their adoption history as `live_checkpoint` entries. The copy
  includes the learner payload, version, promotion count and transition
  history. Local authentication keys and tags stay outside the journal.
  Importing an archive never authorizes a serving policy. See the
  [checkpoint recovery rules](LIVE_LEARNING.md#persistence-and-identity).
  The learner generally archives changed state at most
  hourly, with separate save points for history changes and forced saves.
  Journal archive failures are exposed in learning status and do not stop
  serving. Restoring a journal backup leaves the live learner's checkpoint
  file untouched. See [live learning](../ironmule_product/live_learning.py).
- **CUDA generations.** The [generation runner](GENERATIONS.md) records
  calibration grids, proposals, explicit predecessor links, startup checks,
  vetoes and withdrawals. It authenticates a separate local pointer to the
  last committed event and active champion. Portable observations can
  suggest a first shape on a new machine. Each machine must earn a new pass.
- **Independent CUDA reduction Dream.** The explicit lab runner calibrates supported CUDA
  reductions for a pinned Qwen3.5-35B-A3B setup. It records timings, the CPU
  model's proposal, completed qualification decisions and failures after a
  proposal. It trains from local history that matches the device, model,
  code and workload binding. Imported observations are excluded from this
  training and from activation. A changed binding starts a different history
  for selection. Qualification and a startup canary remain part of the test
  worker path. The rollback mechanism keeps a separate local seal to prevent
  a pre-rollback database snapshot from re-enabling a revoked candidate.
  This runner is invoked separately from ordinary serving. See [CUDA Dream](../lab/portable_gpu/cuda_dream.py)
  and its [qualification and recovery code](../lab/portable_gpu/reduction_session.py).
- **Portable hardware profiles.** Python callers can run `discover()` and
  `observe(memory, profile)` from `ironmule.experience_profile`. The
  `nearest(memory, profile)` helper ranks compatible architecture and backend
  observations as advice and identifies imported records. It does not qualify
  a serving change. The profile helper has no automatic writer in these
  integrations. See [portable hardware profiles](../ironmule/experience_profile.py).

The general [Dream tune planner](../ironmule/dream.py) keeps its own replay trees
and planner checkpoints. Its GPU report import command uses the separate GPU
experience cache. [GGML recurrent memory sizing](../ironmule/ggml_memory.py)
calculates runtime buffer capacity from model geometry. It neither reads nor
writes the experience journal.

### What survives withdrawal

The CUDA runner keeps one activation pointer per scope and a withdrawal marker
per revoked decision beside the local journal. A withdrawal prevents a restored
pass from being selected, rewarded by Dream or counted in the local passed
records, even when the backup predates the withdrawal. Keep these files in
place during local recovery. A newly imported journal has no local activation
authority. See [the restart and damage audit](CUDA_DREAM.md#verify-recovery-on-the-measuring-host).
