---
name: distributed-inference
description: Design and validate actual distributed model inference and memory-aware placement.
---
# Distributed inference
1. Inspect pinned backend code: supported devices, tensor/layer split, allocation, KV, compute and transfer paths.
2. Prove a deterministic single-device baseline, then a real one-model multi-worker run. Capture useful allocations and compute participation from backend evidence. Reject silent local fallback.
3. Use available RAM, per-node caps and safety reserves, weight/KV/scratch/runtime costs; checked arithmetic throughout. Distinguish planned and actual placement.
4. Validate small models first; F16/F32 must match actual GGUF tensor precision, not just a CLI flag. Do not assume larger capacity means faster inference.
5. Label mock, multiprocess host and real multi-phone tests separately. Record model hash, settings, topology, timing and correctness. Document unavailable metrics as unknown.
