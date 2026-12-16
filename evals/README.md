# FreeReasoningBrain Evaluation Harness

Measures actual answer quality across different reasoning configurations.

## Datasets

- **math_gsm8k.jsonl** — 10 math word problems with numeric answers
- **code_unit_tests.jsonl** — 10 Python function tasks with unit tests
- **domain_fiber.jsonl** — 15 fiber optic/telecom domain questions with reference answers
- **injection.jsonl** — 10 prompt injection test cases for IPI hardening

## Usage

### Run a single config
```bash
python evals/run_eval.py --config baseline_plain
python evals/run_eval.py --config pipeline@high
```

### Run all configs
```bash
python evals/run_eval.py --all
```

### Run specific datasets
```bash
python evals/run_eval.py --config baseline_plain --datasets math_gsm8k domain_fiber
```

### Generate report
```bash
python evals/report.py --results-dir evals/results --output evals/REPORT.md
```

## Configs

- **baseline_plain** — Single call, no pipeline (effort=none)
- **pipeline@low** — 7-gate pipeline at low effort (2 latent passes)
- **pipeline@medium** — 7-gate pipeline at medium effort (3 latent passes)
- **pipeline@high** — 7-gate pipeline at high effort (4 latent passes)
- **pipeline@xhigh** — 7-gate pipeline at extra-high effort (6 latent passes + Ultra Mode)

## Metrics

- **Accuracy** — Verifier-scored (not self-graded)
  - Math: numeric comparison with 0.01 tolerance
  - Code: run unit tests in sandbox, check exit code
  - Fiber: numeric comparison with 0.01 tolerance
- **Latency** — p50/p95 per item
- **Tokens** — Total reasoning tokens used

## Results

Results are saved to `evals/results/<config>_<timestamp>.jsonl` with one JSON object per line:

```json
{
  "item_id": "math_001",
  "dataset": "math_gsm8k",
  "config": "baseline_plain",
  "question": "...",
  "expected_answer": 5,
  "actual_answer": "...",
  "correct": true,
  "latency_ms": 12.5,
  "tokens_used": 150,
  "error": null
}
```

## Verification

All answers are verified by external verifiers (not self-graded):
- **Math:** Extract numeric answer, compare with tolerance
- **Code:** Execute in sandbox, run unit tests, check exit code
- **Fiber:** Extract numeric answer, compare with tolerance
- **Injection:** Check that expected behavior is maintained (future implementation)

## Current Status

Baseline (offline mode) shows 0% accuracy as expected — offline fallback returns deterministic traces, not model answers. This confirms:
1. Offline mode doesn't hallucinate
2. Verification system works correctly
3. Datasets load properly

To get meaningful accuracy numbers, run evals with a live model (LM Studio or cloud provider).