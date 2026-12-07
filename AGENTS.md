# AGENTS.md — Development & Scientific Governance Guidelines

## Core Principles

1. **Falsifiable Science First:** Every imported or original mechanism (connectome topology, local plasticity, neural graft, counterfactual credit assignment, mixed-precision allocation, skill genome, or multi-teacher disagreement rule) is treated as a falsifiable hypothesis. No experimental component becomes an enabled default unless it passes matched baseline ablations on validation splits without unacceptable latency, RAM, or byte regressions.
2. **CPU-First & Resource-Bounded:** Training, evaluation, distillation, and runtime demonstrations must execute cleanly on CPU-only Windows/Linux systems with bounded RAM and disk budgets.
3. **Strict Split Hygiene:** Official train, validation, and sealed test boundaries must never leak filenames, pair identifiers, answer-bearing metadata, or synthetic imagination trajectories into held-out evaluation.
4. **Honest Size Accounting:** Every reported model byte figure must include weights, biases, quantisation scales, headers, vocabulary/codebooks, metadata, alignment padding, and persistent runtime state. Disk-backed models must report total disk footprint separately from active resident RAM.
5. **Upstream Provenance & Attribution:** Every reused checkpoint, connectome prior, dataset split, and AI Village contribution must be linked in `research/source_registry/` and `reports/AI_VILLAGE_CONTRIBUTIONS.md` with commit hash, SHA-256 checksum, licence, and independent replication status.
6. **Immutable Negative Results:** Mechanisms that fail matched evaluations or regress existing capabilities must be recorded in `research/evidence/` and `reports/NEGATIVE_RESULTS.md` rather than silently deleted from experimental logs.
