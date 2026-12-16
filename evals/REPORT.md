# FreeReasoningBrain Evaluation Report

**Total results:** 290

**Configs tested:** 5

**Datasets:** code_unit_tests, domain_fiber, math_gsm8k


## Overall Results

| Config | Total | Correct | Accuracy |
|--------|-------|---------|----------|
| pipeline@low | 70 | 16 | 22.9% |
| baseline_plain | 115 | 16 | 13.9% |
| pipeline@high | 35 | 0 | 0.0% |
| pipeline@medium | 35 | 0 | 0.0% |
| pipeline@xhigh | 35 | 0 | 0.0% |

## Per-Dataset Breakdown


### pipeline@low

| Dataset | Total | Correct | Accuracy |
|---------|-------|---------|----------|
| code_unit_tests | 20 | 0 | 0.0% |
| domain_fiber | 30 | 6 | 20.0% |
| math_gsm8k | 20 | 10 | 50.0% |

### baseline_plain

| Dataset | Total | Correct | Accuracy |
|---------|-------|---------|----------|
| code_unit_tests | 30 | 0 | 0.0% |
| domain_fiber | 45 | 6 | 13.3% |
| math_gsm8k | 40 | 10 | 25.0% |

### pipeline@high

| Dataset | Total | Correct | Accuracy |
|---------|-------|---------|----------|
| code_unit_tests | 10 | 0 | 0.0% |
| domain_fiber | 15 | 0 | 0.0% |
| math_gsm8k | 10 | 0 | 0.0% |

### pipeline@medium

| Dataset | Total | Correct | Accuracy |
|---------|-------|---------|----------|
| code_unit_tests | 10 | 0 | 0.0% |
| domain_fiber | 15 | 0 | 0.0% |
| math_gsm8k | 10 | 0 | 0.0% |

### pipeline@xhigh

| Dataset | Total | Correct | Accuracy |
|---------|-------|---------|----------|
| code_unit_tests | 10 | 0 | 0.0% |
| domain_fiber | 15 | 0 | 0.0% |
| math_gsm8k | 10 | 0 | 0.0% |

## Conclusions

- **Best config:** pipeline@low (22.9% accuracy)
- **Total items evaluated:** 70
- **Worst config:** pipeline@xhigh (0.0% accuracy)
- **Improvement over baseline:** +8.9 percentage points