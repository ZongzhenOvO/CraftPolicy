# Critical Metrics Tests

Command-line recipes for the files in this folder.

## Prerequisites
- Install project deps from repo root: `pip install -r requirements.txt`
- Run commands from the repo root so relative imports resolve.

## Run all tests
- `pytest rift/util/critical_metrics/test`

## Value regression tests
- `pytest rift/util/critical_metrics/test/test_metrics_values.py`
- Contains a test function `test_all_metrics_execution_time` that measures the time taken to compute all critical metrics for a pair of agents. Run it with:
```bash
pytest rift/util/critical_metrics/test/test_metrics_values.py -k test_all_metrics_execution_time -s
```

## Performance smoke test
- `pytest rift/util/critical_metrics/test/test_performance.py`
  - Contains a generous runtime bound; adjust only if you are debugging performance regressions.

## Generate toy plots
- `python -m rift.util.critical_metrics.test.plot_toy_examples`
  - Writes PNGs under `rift/util/critical_metrics/test/images/` using a headless Matplotlib backend.
