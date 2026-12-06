# Changelog

## 2026-12-06

- Fix Windows checkout integrity: preserve exact bytes under `campaign/` so the published SHA256 manifest remains valid with `core.autocrlf=true`. The original Windows verification failed at `REPRODUCE.txt`; no campaign values or manifest hashes are changed.
