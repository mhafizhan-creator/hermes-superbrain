# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 3.x.x | ✅ |
| 2.x.x | Security fixes only |
| < 2.0 | ❌ |

## Reporting a Vulnerability

**Do not open public issues for security vulnerabilities.**

Email: **security@superbrain.ai** (or create private GitHub Security Advisory)

Include:
- Description of vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

**Response timeline:**
- Acknowledgment: 48 hours
- Initial assessment: 5 business days
- Fix timeline: Based on severity (Critical: 7 days, High: 30 days, Medium: 90 days)

## Security Measures

- All API communication over TLS 1.3
- JWT tokens with RS256, short expiry (15min access, 1yr refresh)
- API keys hashed with bcrypt before storage
- Rate limiting: 100 req/min default, configurable per tier
- Input validation on all endpoints
- Dependency scanning: `pip-audit` in CI
- Container scanning: Trivy in CI
- Secrets scanning: GitLeaks in CI

## Data Handling

- No prompt/response logging by default (opt-in for analytics)
- No training on customer data
- TLS 1.3 for all external API calls (LM Studio, NVIDIA)
- API keys never logged
- Audit logs retained 90 days

## Compliance

- GDPR: Data Processing Agreement available
- PDPA (Malaysia): Compliant
- SOC 2 Type II: In progress (Enterprise tier)

## Responsible Disclosure

We appreciate responsible disclosure. No legal action against good-faith researchers.
