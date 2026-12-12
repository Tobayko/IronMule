# Tests

Die Tests sind in drei Ebenen zu halten:

1. **Correctness:** gleiche Eingaben, Referenzrechnung, toleranzbasierter Vergleich.
2. **Safety:** Timeout, Prozessabbruch, Compilerfehler, Ressourcenlimit und Rollback.
3. **Performance:** Warmup, mehrere Wiederholungen, robuste Statistik und Baseline-Gate.

Ein Performance-Test darf nicht den Correctness-Test ersetzen. Hardware- und Framework-Versionen
gehören in jede Testausgabe.

## Aktueller Offline-Nachweis

`requirements-apple-silicon.txt` pinnt `pytest-xdist==3.8.0`; `pytest.ini` führt
die Suite standardmäßig parallel aus. Auditlauf vom 21.08.2026:

```text
429 passed, 2443 subtests passed in 31.86s
```

Die neuen Evidenztests decken kanonische JSON-Bytes, Root-Provenienz, private
SQLite-Dateien, exaktes Schema und Integrität, append-only/idempotente Persistenz,
Legacy-Herabstufung, reale Budgetpausen, Failure-Lifecycle sowie die read-only
Loopback-HTTP-Grenze ab. Sie importieren weder MLX noch Modelle und führen keine
GPU-Messung aus.

## Linux stress tests

From the repository root, run the deterministic checks with the normal development dependencies.

```bash
python -m pytest -n 0 tests/engine/test_*stress.py -m "not integration"
```

This covers seeded cache transitions, cancellations and late joins, malformed worker output, simulated CUDA calibration errors, rollback and corrupted comparison reports. The native tests also require the patched AM1 v2 backend. Use the environment printed by `python tools/build_ggml.py` for a CPU build. After that setup, the following commands generate a local random-weight model and run the complete stress suite without a model download.

```bash
model=$(PYTHONPATH="$IRONMULE_GGML_BINDINGS/vendor/llama.cpp/gguf-py" python -m lab.sv.tiny_gguf)
IRONMULE_STRESS_GGUF="$model" python -m pytest -n 0 tests/engine/test_*stress.py -rs
```

Use the generated fixture for these checks. They depend on its tokenizer, vocabulary and deliberately wrong answers. The HTTP test launches a local CPU worker in a temporary state directory and checks visible content, usage, stop reasons and queue drainage under disconnects. The native test forces the packed execution path on CPU. The learning test exhausts the search and checks that no invalid action is served. Keep the fixture path to repeat a failure. See the [lab notes](../docs/LAB.md#2026-12-11-cpu-stress-tests) and the [separate comparison workload](../docs/COMPARE.md#harder-workloads).
