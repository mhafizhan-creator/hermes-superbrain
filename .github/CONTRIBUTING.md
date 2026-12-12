# Contributing Guidelines

## Development Workflow

1. **Fork & Branch** — Create from latest `main`:
   ```bash
   git checkout -b feat/your-feature-name main
   ```

2. **Develop** — Follow existing patterns:
   - One feature per branch
   - Descriptive commit messages (Conventional Commits)
   - Run tests locally: `pytest`

3. **PR Requirements**:
   - ✅ Passes all CI pipelines (security scan, lint, test, build)
   - ✅ Squash commits into logical changes
   - ✅ Includes tests for new features
   - ✅ Updates docs if API changed
   - ✅ Mentions which issue this PR addresses

## Code Style

- **Linter:** Ruff (configured in `pyproject.toml`)
- **Formatter:** Black (auto-formatted on lint)
- **Type Hints:** Encouraged but optional for non-critical paths
- **Docstrings:** Google-style or NumPy-style preferred

## Security & IP

- All contributions licensed under MIT (core code only)
- Trade secrets remain proprietary (documented in `TRADE_SECRETS.md`)
- Sign NDA before contributing sensitive algorithms
- Never commit `.env` files, API keys, or production credentials

## Review Process

1. Automated: CI pipelines run on every PR (security → lint → test → build)
2. Peer review: Maintainer review within 48 hours
3. Merge: Squash and merge into `main` after approval

**Questions?** Open an issue with `[question]` tag or schedule a call via Discord.
