# Changelog

## 2026-12-06

- Fix Windows checkout integrity: preserve exact bytes under `campaign/` so the published SHA256 manifest remains valid with `core.autocrlf=true`. The original Windows verification failed at `REPRODUCE.txt`; no campaign values or manifest hashes are changed.
- Add `scripts/verify_published.py`: retain the unchanged campaign verifier receipt, unit-check output, return codes, source revision and file hashes in one new run directory. Verification is explicitly distinguished from model re-inference.
- Run artifact verification on both Windows and Linux in CI and retain success/failure receipts as downloadable artifacts for 30 days. Historical campaign files remain unchanged.
