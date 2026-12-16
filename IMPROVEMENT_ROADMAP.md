# FreeReasoningBrain Improvement Roadmap

Based on Claude's review (master_plan_review.md), prioritized by ROI and risk.

---

## P0 — Critical Security & Foundation (Week 1)

### 1. Sandbox Security Hardening
**Issue:** AST blocklist is not a security boundary. Python has many escape routes.

**Implementation:**
- Add Docker container isolation as primary execution mode
- Keep AST check as first filter (fast rejection of obvious attempts)
- Add container escape test suite (known bypass categories)
- Add audit logging (code hash, duration, exit code, files created)
- Truncate output, treat as untrusted data

**Files:** `superbrain/tool_sandbox.py`, `tests/test_sandbox_escape.py`

### 2. API Security Lockdown
**Issue:** `/auth/token` has no auth. Anyone can get a token.

**Implementation:**
- Require local secret/API key for token issuance
- Bind to 127.0.0.1 only by default (explicit opt-in for network)
- Pin JWT algorithm (reject `none`, algorithm switching)
- Short expiry (15 min default)
- Rate-limit `/v1/sandbox/execute` and `/v1/debate`
- Add audit logging for auth failures

**Files:** `superbrain/auth.py`, `superbrain/wsgi.py`

### 3. Evaluation Harness
**Issue:** No quality measurement. 85/85 benchmark passes but no accuracy data.

**Implementation:**
```
evals/
├── datasets/
│   ├── math_gsm8k.jsonl      # ~100 items, numeric answers
│   ├── code_unit_tests.jsonl  # ~50 functions with tests
│   ├── domain_fiber.jsonl     # 50-100 OTDR/link budget questions
│   └── injection.jsonl        # tool outputs with injected instructions
├── run_eval.py                # runs config matrix, writes results/*.jsonl
└── report.py                  # accuracy / latency / tokens table per config
```

**Configs to compare:**
- `baseline_plain` (single call)
- `baseline_native_thinking` (LM Studio native)
- `pipeline@low/medium/high/xhigh`
- `self_consistency@5` (N samples, majority vote)
- `debate@3`
- `router(local→cloud)`

**Metrics:** accuracy (verifier-scored), p50/p95 latency, tokens, cost

**Files:** `evals/`, `tests/test_eval_harness.py`

### 4. Documentation Cleanup
**Issue:** Inflated names, inconsistent gate vocabulary, unverified claims.

**Implementation:**
- Rename terms to match reality (no "latent refinement", no "RLVR" until real verifiers)
- Single gate vocabulary: `scope/evidence/attack/verify/report` (pick one)
- Mark memory bridge and sandbox as "implemented, not integrated"
- Remove unverified performance claims (95% cache, 50-60% token savings)
- Change "v1.0 complete" to "v0.9 — eval pending"
- Add "inspired by published patterns" wording, not "hybrid of three architectures"

**Files:** `README.md`, `master_plan.md`, `SKILL.md`

---

## P1 — Quality Wins (Weeks 2-3)

### 5. External Verifiers
**Issue:** Self-grading reinforces confident mistakes. Need external verification.

**Implementation:**
```python
class Verifier(Protocol):
    def check(self, task: dict, answer: str) -> VerifierResult: ...

class CodeVerifier:
    # Run code in sandbox, check against unit tests
    
class MathVerifier:
    # Evaluate numerically/symbolically
    
class SchemaVerifier:
    # Validate against JSON schema
    
class DomainVerifier:
    # Check against fiber/OTDR reference calculations
```

**Files:** `superbrain/verifiers.py`, `tests/test_verifiers.py`

### 6. Gate Ablation Study
**Issue:** Unknown if 7 gates help or hurt on small models.

**Implementation:**
- Use eval harness to compare gate combinations
- Drop gates that don't improve accuracy
- Document findings in README

### 7. Self-Consistency Mode
**Issue:** Debate is expensive. Self-consistency is cheap and proven.

**Implementation:**
- Add `mode="self_consistency"` to `reason()`
- Sample N times (default 5) at temperature > 0
- Extract final answers, majority vote
- Use as baseline for debate comparison

### 8. Local → Cloud Escalation Router
**Issue:** Local 9B can't match Claude. Cloud costs money. Need smart routing.

**Implementation:**
- Start with local model
- Escalate to cloud when:
  - Verification fails
  - Self-consistency is low (< 0.6)
  - Task type is known to be hard (config-based)
- Add cost cap per request
- Measure: ≥80% queries handled locally, accuracy within few points of cloud-only

### 9. Wire Sandbox into Hermes
**Issue:** Sandbox not connected to Hermes toolset.

**Implementation:**
- Add `execute_python` tool to Hermes toolset
- Route through `SandboxedTool` or container
- Add per-action confirmation for file system access

---

## P2 — Compounding Improvements (Weeks 4-6)

### 10. Memory Bridge Hardening
**Issue:** Memory poisoning risk. No provenance or caps.

**Implementation:**
- Store summaries + final answer + verifier result + provenance (not raw traces)
- Retrieve top-k (k ≤ 3) with minimum similarity threshold
- Inject once at SCOPE, clearly labelled "past notes, may be outdated"
- Add decay/eviction (LRU with cap), manual pinning only for curated items
- Store hash, refuse to inject untrusted tool content
- Measure: does memory improve eval accuracy on repeated questions?

### 11. Verified-Data Collection Pipeline
**Issue:** Fine-tuning needs verified examples, not self-graded traces.

**Implementation:**
- Collect only traces where final answer passed external verifier
- Or manually reviewed examples
- Format: (prompt → concise reasoning summary → final answer)
- Split: held-out test set never used for training
- Target: ~1-2k verified examples before fine-tuning

### 12. LoRA Fine-Tuning (Only After Verifiers + Evals)
**Issue:** Fine-tuning on self-graded data makes model worse.

**Implementation:**
- QLoRA on 9B base
- Start with small rank (r=16), 1-3 epochs
- Watch held-out accuracy AND general-ability check
- Compare with eval harness against un-tuned model + pipeline
- Ship only if it wins on ≥2/3 datasets
- Check licensing: cloud outputs may restrict training use

### 13. Structured Output / Citations
**Issue:** Plain text answers are hard to parse and verify.

**Implementation:**
- Add JSON mode to `/v1/reason`
- Structured sections: answer, confidence, citations, tool calls
- Per-section confidence from verifier scores
- Citation format: source + claim + confidence

---

## P3 — Later or Reconsider

### Debate Scaling (3→5 agents)
- Only if eval shows debate beats self-consistency at equal compute
- Add adversarial critic agent
- Use different models/temperatures for diversity

### Speculative Decoding
- Check if LM Studio already supports draft models
- "Sharing KV across gates" isn't possible over HTTP API
- Use stable prompt prefixes instead (LM Studio/llama.cpp handles this)

### Computer Use
- High risk. Needs P0 sandbox model first
- Per-action confirmation
- Scoped permissions
- Audit logging

### Plugin Registry
- Third-party plugins = third-party code execution
- Needs signing and sandboxing
- Not a priority for v1.0

### Paid Tier
- MIT code + license keys = anyone can remove check
- Put paid value in hosted service, support, or proprietary add-ons
- Don't rely on DRM in MIT code

---

## Success Criteria (Measurable)

Replace "match Claude paid quality" with:

1. **Domain accuracy:** ≥X% on fiber/OTDR eval set (set X after baseline)
2. **Pipeline lift:** Best pipeline config beats `baseline_native_thinking` by measurable margin on ≥2/3 datasets, or gates get cut
3. **Escalation efficiency:** ≥80% queries handled locally, router accuracy within few points of cloud-only
4. **Security:** 0 sandbox escapes in test suite, 0 successful injections in `injection.jsonl`
5. **Latency:** p95 for `medium` effort under agreed limit on your hardware

---

## Implementation Order

**Start now:**
1. P0.1 — Sandbox container isolation
2. P0.2 — API security lockdown
3. P0.3 — Eval harness + baseline run
4. P0.4 — Documentation cleanup

**Then:**
5. P1.5 — External verifiers
6. P1.6 — Gate ablation
7. P1.7 — Self-consistency mode
8. P1.8 — Escalation router
9. P1.9 — Wire sandbox into Hermes

**Then:**
10. P2.10-13 — Memory hardening, verified data, fine-tuning, structured output

**Then evaluate:**
11. P3 items based on eval results

---

## Notes

- **Don't fine-tune yet.** Wait for verifiers and evals. Fine-tuning on self-graded data will make the model worse.
- **Don't scale debate yet.** Prove self-consistency works first.
- **Fix security first.** Current sandbox can be escaped. Fix before wiring into Hermes.
- **Measure everything.** Every feature must show improvement on the eval harness.
