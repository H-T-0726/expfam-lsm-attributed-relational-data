# Aborted attempt 1 (2026-12-02)

- Stopped at the first job by the NPZ sha256 gate: the runner compared the full SHA-256 of main10 NPZ files with main/per_fit.csv state_sha256, which stores only the first 16 hex digits.
- The file itself was intact: its full SHA-256 equals main/states_sha256_manifest.csv (d79fa3df...a74886) and its 16-digit prefix equals per_fit.csv.
- No evaluation completed. Fix: main10 hashes are taken from main/states_sha256_manifest.csv (full); other sources' per_fit.csv already hold 64-digit hashes.
- Runner commit at the attempt: d757cd0.
