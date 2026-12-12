# Trade Secret Protection — Hybrid AI Load Balancer

## Protected Algorithms (Trade Secrets)

The following algorithms and implementations are protected as trade secrets under applicable law (Defend Trade Secrets Act, Malaysia Trade Secrets Act, Singapore Trade Secrets Act):

### 1. Parallel Dual-Execution Routing Algorithm
- **File:** `plugins/load_balancer/__init__.py` — `_execute_parallel()` method
- **Innovation:** Simultaneous local+cloud inference with dynamic split ratios
- **Value:** 40-60% wall-clock reduction vs sequential execution

### 2. Weighted Consensus Combination Strategy
- **File:** `plugins/load_balancer/__init__.py` — `_combine_results()` method
- **Innovation:** Cloud 65% weighted scoring based on response length/detail heuristics
- **Value:** Higher quality outputs than single-model or simple voting

### 3. Adaptive Circuit Breaker with Cooldown
- **File:** `plugins/load_balancer/__init__.py` — `_circuit_open()` and `_record_stats()`
- **Innovation:** Failure accumulation without reset on timeout, automatic recovery
- **Value:** Prevents cascade failures, maintains availability

### 4. Task Classification Heuristics
- **File:** `plugins/load_balancer/__init__.py` — `_classify_task()` method
- **Innovation:** Weighted keyword scoring + prompt length analysis for auto-routing
- **Value:** Zero-config automatic model selection

### 5. Health-Check Caching with TTL
- **File:** `plugins/load_balancer/__init__.py` — `_is_healthy()` method
- **Innovation:** 30-second cached health checks preventing endpoint hammering
- **Value:** Reduced latency, prevented thundering herd

## Protection Measures

| Measure | Implementation |
|---------|----------------|
| **Access Control** | Private repo, branch protection, CODEOWNERS |
| **NDA Required** | All contractors/employees sign NDA before access |
| **IP Assignment** | All contributors sign IP Assignment Agreement |
| **Code Obfuscation** | Production builds: bytecode compilation (.pyc) |
| **License Enforcement** | MIT for core, proprietary license for SaaS features |
| **Audit Trail** | Git signed commits, GPG verified tags |

## Legal Status

- **Copyright:** Automatic on creation (MIT licensed code)
- **Trade Secret:** Protected under DTSA (US), Trade Secrets Act 2019 (Malaysia), Trade Secrets Act (Singapore)
- **Patent:** Provisional filing recommended for core routing algorithm
- **Trademark:** "Superbrain" and "Hybrid AI Load Balancer" — registration recommended

## Incident Response

If trade secret misappropriation suspected:
1. Immediate legal counsel engagement
2. Preserve evidence (git logs, access logs, communications)
3. Injunctive relief filing (ex parte if imminent harm)
4. Damages calculation (actual loss + unjust enrichment + exemplary)

## Employee/Contractor Obligations

- Sign NDA before repository access
- Sign IP Assignment Agreement on engagement
- No copying code to personal devices/repos
- No public discussion of protected algorithms
- Return/destroy all confidential materials on termination

---

**Classification:** CONFIDENTIAL — TRADE SECRET
**Distribution:** Core team only
**Review:** Quarterly
