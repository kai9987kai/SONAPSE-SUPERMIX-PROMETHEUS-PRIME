# PROMETHEUS PRIME Unified Architecture

```mermaid
flowchart LR
    X["Multimodal Input x_t (9 Modalities)"] --> ENC["MultimodalWorkspaceEncoder (64D)"]
    X --> SENSE["Invariant-Gated EgoConsensus (Spatial)"]
    SENSE --> GRAFT["Function-Preserving Core28 Graft"]
    ENC --> CONN["AdaptiveConnectomeCore (GRU / Coarsened Prior)"]
    MEM["7-Tier Memory (GatedDelta Fast-Weight + Episodic/Semantic)"] <--> CONN
    GRAFT --> MOE["Sparse Top-k Specialists + Tether Verifier"]
    CONN --> MOE
    MOE --> WM["EnsembleWorldModel (M=3) + Bounded CEM Planner"]
    MOE --> HEADS["Task Heads + Uncertainty Controller"]
    DISK["PROMPK01 64B-Aligned mmap Expert Pack"] -. "Bounded LRU Cache" .-> MOE
```

See `docs/ADR_001_EVIDENCE_GUIDED_ARCHITECTURE.md` for the evidence-gated mechanism selection policy.
