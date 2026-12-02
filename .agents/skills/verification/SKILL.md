---
name: verification
description: Deliver reproducible tests, CI artifacts and evidence-based reports.
---
# Verification before completion
1. Run formatting, lint, Rust tests, native host build, real distributed integration and ARM64 artifact checks; independent CI jobs concurrently.
2. Cover 2/3/4-node planning, memory overflow/shortage, invalid metadata, unsupported precision, mismatched versions, timeouts, cancellation and worker loss.
3. Require evidence for each acceptance gate. No mocks as replacement for actual inference, no compile-only runtime claims, no false green CI.
4. Record run IDs, SHA, commands, exit results, artifacts, exact model/test conditions and open blockers. Match CI to final implementation commit.
5. During CI use productive review/documentation/tests; check in grouped bounded intervals permitted by instructions. On a genuine blocker/session limit, checkpoint reproducibly.
