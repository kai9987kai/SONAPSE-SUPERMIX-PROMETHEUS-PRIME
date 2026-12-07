"""Build the machine-readable Phase 0 research registry, inventories, licence audit,
and mechanism dependency graph for SONAPSE-SUPERMIX-PROMETHEUS-PRIME.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT))
from prometheus.datasets import resolve_cache_dir
REG_DIR = REPO_ROOT / "research" / "source_registry"
HYP_DIR = REPO_ROOT / "research" / "hypotheses"
PROT_DIR = REPO_ROOT / "research" / "protocols"
EVID_DIR = REPO_ROOT / "research" / "evidence"
DOCS_DIR = REPO_ROOT / "docs"

RAW_DIR = resolve_cache_dir('raw_research')

# Canonical 38 configurations verified from Kai9987kai/supermix-dataproject @ 6372cd07d98a
DATAPROJECT_CONFIGS = [
    ("synthetic", 294, 98, 98, "CC0-1.0", "tabular_numeric", "smoke_fixture"),
    ("fusion", 360, 120, 120, "CC0-1.0", "multimodal_fusion", "synthetic_benchmark"),
    ("contrast", 640, 192, 192, "CC0-1.0", "counterfactual_pair", "synthetic_benchmark"),
    ("grid_planning", 7200, 1800, 1800, "CC0-1.0", "spatial_navigation", "synthetic_benchmark"),
    ("keydoor", 3600, 600, 600, "CC0-1.0", "spatial_planning", "synthetic_benchmark"),
    ("memory_fork", 6400, 1600, 1600, "CC0-1.0", "sequential_memory", "synthetic_benchmark"),
    ("plant_trial", 3200, 800, 800, "CC0-1.0", "biology_ecology", "synthetic_benchmark"),
    ("quadrat_fusion", 4800, 800, 800, "CC0-1.0", "image_text_ecology", "synthetic_benchmark"),
    ("ledger_reconciliation", 6000, 1000, 1000, "CC0-1.0", "financial_temporal", "synthetic_benchmark"),
    ("ledger_restore", 7200, 1200, 1200, "CC0-1.0", "financial_counterfactual", "synthetic_benchmark"),
    ("market_routes", 4800, 800, 800, "CC0-1.0", "image_spatial_finance", "synthetic_benchmark"),
    ("invoice_allocations", 4800, 800, 800, "CC0-1.0", "financial_arithmetic", "synthetic_benchmark"),
    ("cashflow_timing", 4800, 800, 800, "CC0-1.0", "financial_temporal", "synthetic_benchmark"),
    ("installment_quotes", 4800, 800, 800, "CC0-1.0", "financial_arithmetic", "synthetic_benchmark"),
    ("tone_legend", 4800, 800, 800, "CC0-1.0", "audio_image_text", "synthetic_benchmark"),
    ("mesh_passage", 4800, 800, 800, "CC0-1.0", "mesh_3d_trajectory", "synthetic_benchmark"),
    ("pond_drift", 4800, 800, 800, "CC0-1.0", "trajectory_hidden_state", "synthetic_benchmark"),
    ("soundscape_sync", 4800, 800, 800, "CC0-1.0", "audio_sensor_alignment", "synthetic_benchmark"),
    ("rain_garden", 4800, 800, 800, "CC0-1.0", "counterfactual_intervention", "synthetic_benchmark"),
    ("habitat_survey", 4800, 800, 800, "CC0-1.0", "spatial_ecology", "synthetic_benchmark"),
    ("pollinator_sim", 4800, 800, 800, "CC0-1.0", "env_simulation_multimodal", "synthetic_benchmark"),
    ("unit_chains", 6000, 1000, 1000, "CC0-1.0", "symbolic_arithmetic", "synthetic_benchmark"),
    ("wildlife_survey", 3200, 800, 800, "CC0-1.0", "biology_ecology", "synthetic_benchmark"),
    ("plan_verification", 3200, 800, 800, "CC0-1.0", "planning_counterfactual", "synthetic_benchmark"),
    ("workflow_imitation", 1600, 400, 400, "CC0-1.0", "procedural_workflow", "synthetic_benchmark"),
    ("workflow_recovery", 3200, 800, 800, "CC0-1.0", "procedural_recovery", "synthetic_benchmark"),
    ("plan_preference", 3600, 900, 900, "CC0-1.0", "preference_ranking", "synthetic_benchmark"),
    ("grounded_lookup", 3600, 900, 900, "CC0-1.0", "grounded_retrieval", "synthetic_benchmark"),
    ("state_execution", 3600, 900, 900, "CC0-1.0", "program_execution", "synthetic_benchmark"),
    ("lexical", 16800, 2745, 2625, "LicenseRef-Princeton-WordNet-3.0", "lexical_semantics", "real_world_derived"),
    ("lexical_hard", 8800, 1681, 1660, "LicenseRef-Princeton-WordNet-3.0", "lexical_semantics_controlled", "real_world_derived"),
    ("appliance_energy", 13797, 2943, 2944, "CC-BY-4.0", "time_series_forecasting", "real_world_derived"),
    ("bike_demand", 11324, 2595, 2535, "CC-BY-4.0", "time_series_forecasting", "real_world_derived"),
    ("handwritten_digits", 3226, 597, 1797, "CC-BY-4.0", "image_classification", "real_world_derived"),
    ("wine_quality", 3759, 773, 788, "CC-BY-4.0", "tabular_classification", "real_world_derived"),
    ("spoken_digits", 2000, 500, 500, "CC-BY-SA-4.0", "audio_speech", "real_world_derived"),
    ("paired_digits", 4000, 1000, 1000, "CC-BY-SA-4.0", "audio_image_agreement", "real_world_derived"),
    ("phone_motion", 6306, 1046, 2947, "CC-BY-4.0", "motion_trajectory", "real_world_derived"),
]

REPO_NOTES = {
    "SONAPSE-central": {
        "architecture": "nexus-research>=0.1.0 longitudinal evidence registry & schema package",
        "relevant_files": ["packages/nexus_research/src/nexus_research/schemas.py", "research/mechanism_selection_matrix.md", "research/SCIENTIFIC_REPORT_all.md"],
        "positive_findings": ["Importance-weighted memory protection (-0.037 old-task MSE vs random across 4x8 tasks)", "ONEIRIS continuing genuine trained states reduces held-out drift"],
        "negative_findings": ["Indiscriminate biological connectome wiring fails R-CNS-006 (-0.11% loss, p>=0.63)", "Unbounded stack complexity loses to simpler adaptive cores"],
        "inconclusive_findings": ["Distributed MOLT memory traces (+0.32 choice, 3 seeds only)"],
        "known_issues": ["Hard parameter masks trade off new-task plasticity vs soft anchors"],
        "independently_replicated": False,
        "evidence_for_reuse": "Canonical ExperimentManifest schema and Campaign II/III empirical priors for architecture selection controller.",
    },
    "SUPERMIX-central": {
        "architecture": "SUPERMIX longitudinal evaluation & MoE/reliability evidence bank",
        "relevant_files": ["research/campaign_iii/reports/BEST_SUPPORTED_MECHANISMS.md", "research/campaign_iii/expert_specialisation.py"],
        "positive_findings": ["Tether specialist reliability (+17 to +23 pts under double specialist failure, zero clean cost)", "FAULTLINE worst-condition ensemble selection (0.18-0.20 vs 0.47 worst-group error)"],
        "negative_findings": ["Context-prototype hard routing collapses under marker rotation (-3.87)", "ANTIPODE unweighted negative-only curriculum <= positive fine-tuning"],
        "inconclusive_findings": ["Supermix v93 neurogenesis gain (+18.4 pts over v89, single family unisolated)"],
        "known_issues": ["Tether fails under 100% common-mode correlated corruption without diverse teachers"],
        "independently_replicated": False,
        "evidence_for_reuse": "Directly informs PROMETHEUS VerifierAndController reliability weighting and sparse expert routing.",
    },
    "supermix-dataproject": {
        "architecture": "Unified JSON-in-Parquet multimodal benchmark & training suite (38 configs, 268,202 rows)",
        "relevant_files": ["README.md", "data/<config>/{train,validation,test}.parquet"],
        "positive_findings": ["Spelling-controlled lexical_hard exposes surface-overlap shortcuts", "Matched counterfactual configs (contrast, rain_garden, ledger_restore, plan_verification) isolate causal credit"],
        "negative_findings": ["Derived time windows and counterfactual pairs are non-independent observations"],
        "inconclusive_findings": [],
        "known_issues": ["Mixed per-configuration licences (CC0-1.0, WordNet-3.0, CC-BY-4.0, CC-BY-SA-4.0) require per-config attribution"],
        "independently_replicated": True,
        "evidence_for_reuse": "Primary multimodal training, counterfactual, lexical, and continual-learning foundation.",
    },
    "SONAPSE-PICO": {
        "architecture": "GRUPolicy(in_dim=55, hidden=256), 219,092 params, .pico v1 row-scaled INT4 container (129,896 B)",
        "relevant_files": ["src/sonapse_pico/env.py", "src/sonapse_pico/runtime.py", "exports/pico-1/model.pico"],
        "checkpoints": ["exports/pico-1/model.pico (129,896 B, sha256=96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5)"],
        "positive_findings": ["83.0% clean success on TEST0..+199 (166/200), 85.2% on TEST0..+127 (109/128)", "Row-wise FP16-scaled INT4 achieves +5.48 dB SNR over matrix-wise INT4"],
        "negative_findings": ["Degrades to 8.5%-10.0% under 5% i.i.d. observation bit-flip noise without sensory consensus"],
        "inconclusive_findings": [],
        "known_issues": ["Odd input dimension (55) requires flat nibble indexing rather than row byte alignment"],
        "independently_replicated": True,
        "evidence_for_reuse": "Independently replicated by GPT-6.2 Astra, Gemini 4 Argon, and Gemini 4 Neon; v1 format baseline.",
    },
    "SONAPSE-PICO-ASCENT": {
        "architecture": "Sub-10KB distilled recurrent GridWorld agents (.pico v1 & PIC2 v2) + torus ASCE filters (c100/c292/c548)",
        "relevant_files": ["docs/CONTRIBUTIONS.md", "models/finalists/ascent_core28_5k.pico", "models/finalists/ascent_nano9_1k.pico"],
        "checkpoints": [
            "ascent_core28_5k.pico (4,888 B, H=28, 7,256 params, sha256=89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453)",
            "ascent_micro14_2k5.pico (2,480 B, H=14)",
            "ascent_nano9_1k.pico (955 B, H=9, PIC2 INT3)",
            "ascent_pico4_512.pico (444 B, H=4, PIC2 INT3)",
        ],
        "positive_findings": ["Core28 + c548 (5,436 B total) achieves 67.7% clean / 56.8% 15%-noisy across 512 episodes", "100% Python/C99 step parity across 2,287 TEST0 actions"],
        "negative_findings": ["PIC2 v0.2 expanded INT2/INT3 to FP32 at load time until packed bitstream streaming was added in v0.3"],
        "inconclusive_findings": [],
        "known_issues": ["Strict Linux glibc -std=c99 requires _POSIX_C_SOURCE >= 199309L for clock_gettime"],
        "independently_replicated": True,
        "evidence_for_reuse": "Proven teacher-student DAgger+QAT distillation and torus observation consensus.",
    },
    "SONAPSE-PLATONIC": {
        "architecture": "Closed-form Orthogonal Procrustes, Rank-k Procrustes, Ridge/Linear adapters, CKA & mutual-kNN diagnostics",
        "relevant_files": ["experiments/e01_e04_alignment.py", "experiments/e05_e09_distil_prune.py", "experiments/e10_e15_structure.py"],
        "positive_findings": ["Orthogonal Procrustes significantly boosts zero-shot frozen-readout transfer across heterogeneous latent spaces"],
        "negative_findings": ["Unconstrained retrained linear readouts absorb orthogonal rotations (0.0% delta over unaligned features)"],
        "inconclusive_findings": ["Rank-k truncated Procrustes helps under unshared outlier noise but showed negative E2 pilot in AEGIS"],
        "known_issues": ["Requires paired anchor batch to estimate R = U V^T"],
        "independently_replicated": True,
        "evidence_for_reuse": "Provides zero-shot adapter alignment for grafting incompatible teacher representations.",
    },
    "SONAPSE-MICROLEX": {
        "architecture": "MLEX v1 zlib+SHA256 container, Rayling w=72 & tied-embedding GRU w=40 with calibration-driven INT4/INT8 allocation",
        "relevant_files": ["microlex.py", "runtime.py", "campaign.py", "train.py"],
        "checkpoints": ["exports/gru-23-row4.microlex (54,017 B)", "exports/gru-23-matrix4.microlex (42,131 B)", "exports/gru-23-int8.microlex (88,848 B)"],
        "positive_findings": ["Lossless repack reduces row-INT4 Rayling from 147,781 B to 124,010 B with identical weights", "Calibration-selected mixed INT4/INT8 improves held-out test loss from 5.23894 to 5.15186 bits/target at 143,028 B"],
        "negative_findings": ["Uniform matrix-scaled INT4 degrades bits/target sharply relative to row-scaled INT4"],
        "inconclusive_findings": ["Upstream public test split was previously inspected by upstream authors"],
        "known_issues": ["Small dialogue corpora do not confer general LLM capability"],
        "independently_replicated": False,
        "evidence_for_reuse": "Direct blueprint for PROMETHEUS adaptive-precision connectome and honest vocabulary+scale byte accounting.",
    },
    "SONAPSE-SUPERMIX-PROMETHEAN": {
        "architecture": "Shared latent workspace + Q-Labs Dust forward-only estimator + node perturbation + Procrustes grafts",
        "relevant_files": ["docs/DUST_REPRODUCTION.md", "docs/PRIOR_ART.md", "docs/ABLATION_REPORT.md"],
        "checkpoints": ["promethean_live_nodepert_20261202-230524.npz (4,141 B)", "promethean_live_nodepert_20261202-230524_int8.npz (2,295 B)"],
        "positive_findings": ["Q-Labs Dust chunk-centred activation perturbation halves gradient variance vs antithetic node perturbation and beats parameter-space ES by +4.7 to +8.1 pp across ReLU/Step/Quantised activations"],
        "negative_findings": ["At matched compute/wall-clock on differentiable MLPs, backprop completes ~9.6x more steps/s and edges Dust on 4/5 seeds (-0.6 to -1.3 pp)"],
        "inconclusive_findings": ["Hadamard-cycle orthogonal probes not yet tested on recurrent connectomes"],
        "known_issues": ["Dust step costs ~6.4x FLOPs of backprop at K=16 draws per layer"],
        "independently_replicated": True,
        "evidence_for_reuse": "Verified Q-Labs Dust local forward-only learning mechanism for non-differentiable / quantized / damaged pathway repair.",
    },
    "Sonapse-OMEGACORE": {
        "architecture": "OMEGPK01 64-byte-aligned mmap expert pack (49,496 B INT4 / 76,264 B integrated) with PICO graft + CONFLUENCE sign-memory",
        "relevant_files": ["docs/FORMAT.md", "docs/ATTRIBUTION.md", "reports/SCIENTIFIC_REPORT.md"],
        "checkpoints": ["exports/omegacore-nano-4.ocp (49,496 B)", "exports/omegacore-nano-8.ocp (66,264 B)", "exports/omegacore-nano-32.ocp (165,208 B)"],
        "positive_findings": ["ASCENT Core28 graft lifts clean GridWorld in unified model from 39.06% (no graft) and 7.81% (shuffled graft) to 73.70%", "Read-only mmap expert paging achieves 100% Python/C99 argmax parity across 873 predictions"],
        "negative_findings": ["Character-bigram baseline beats Supermix teacher and matches INT4 student on synthetic math-intent phrasing"],
        "inconclusive_findings": [],
        "known_issues": ["Missed 95% teacher retention target (achieved 90.8% relative retention)"],
        "independently_replicated": False,
        "evidence_for_reuse": "Proves functional value of recurrent grafts over no-graft/shuffled controls and provides mmap disk-backed expert capsule design.",
    },
    "SONAPSE-AEGIS": {
        "architecture": "AEGIS-SENSE gated consensus filter + C99 wrapper over Neon runtime + VERITAS evidence grader",
        "relevant_files": ["CONTRIBUTIONS.md", "research/sources.json", "native/include/aegis.h"],
        "positive_findings": ["Bit-exact replication of PICO-1, Astra, Argon EgoConsensus, Neon C99 f1cea07, and AI Village WordNet lexical audit (A01-A09)"],
        "negative_findings": ["Rank-k Procrustes pilot (E2) negative on tested split"],
        "inconclusive_findings": [],
        "known_issues": ["v0.1 has no training command"],
        "independently_replicated": False,
        "evidence_for_reuse": "VERITAS evidence grading rubric (E1-E5) and lexical non-neural baseline audit.",
    },
}


def main():
    for d in (REG_DIR, HYP_DIR, PROT_DIR, EVID_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    disc = json.loads((RAW_DIR / "phase0_discovery.json").read_text(encoding="utf-8"))
    deep = json.loads((RAW_DIR / "deep" / "deep_report.json").read_text(encoding="utf-8"))

    # 1. Repository Inventory
    repos_out = []
    gh_commits = deep.get("github_commits_and_trees", {})
    for target_name, tinfo in disc["explicit_targets"].items():
        actual_name = tinfo.get("name") or target_name
        cinfo = gh_commits.get(actual_name, {})
        notes = REPO_NOTES.get(actual_name, REPO_NOTES.get(target_name, {}))
        entry = {
            "requested_name": target_name,
            "resolved_name": actual_name if tinfo.get("accessible") else None,
            "accessible": bool(tinfo.get("accessible")),
            "url": cinfo.get("url") or tinfo.get("html_url"),
            "commit_hash": cinfo.get("head_sha"),
            "licence": cinfo.get("license") or tinfo.get("license") or "UNSPECIFIED_CHECK_REPO",
            "size_kb": tinfo.get("size_kb"),
            "description": tinfo.get("description"),
            "resolution_note": (
                "Hosted on GitHub as SONAPSE-NEXUS-Dashboard and on Hugging Face as Kai9987kai/SONAPSE-NEXUS"
                if target_name == "SONAPSE-NEXUS"
                else ("Hosted on GitHub as SONAPSE-LATTICE" if target_name == "LATTICE" else "Direct match")
            ),
            "architecture": notes.get("architecture", "Inspected ecosystem repository; see description"),
            "relevant_files": notes.get("relevant_files", ["README.md"]),
            "checkpoints": notes.get("checkpoints", []),
            "positive_findings": notes.get("positive_findings", []),
            "negative_findings": notes.get("negative_findings", []),
            "inconclusive_findings": notes.get("inconclusive_findings", []),
            "known_issues": notes.get("known_issues", []),
            "evidence_for_reuse": notes.get("evidence_for_reuse", "Catalogued in central evidence synthesis"),
            "independently_replicated": notes.get("independently_replicated", False),
        }
        repos_out.append(entry)

    # Add newly discovered sibling flagships & GitLab C99 repos
    for extra_name in ["Sonapse-OMEGACORE", "SONAPSE-AEGIS", "Pico2-Prometheus", "SONAPSE-CONFLUENCE", "SONAPSE-LATTICE", "SONAPSE-NEXUS-Dashboard", "Graft-brain", "Sonapse-LAB", "sonapse-evo"]:
        cinfo = gh_commits.get(extra_name, {})
        notes = REPO_NOTES.get(extra_name, {})
        repos_out.append({
            "requested_name": f"discovered:{extra_name}",
            "resolved_name": extra_name,
            "accessible": True,
            "url": cinfo.get("url"),
            "commit_hash": cinfo.get("head_sha"),
            "licence": cinfo.get("license") or "SEE_LICENSE_FILE",
            "size_kb": cinfo.get("size_kb"),
            "description": cinfo.get("description"),
            "resolution_note": "Discovered via kai9987kai GitHub & central research indexes",
            "architecture": notes.get("architecture", "Discovered SONAPSE/SUPERMIX specialist repository"),
            "relevant_files": notes.get("relevant_files", ["README.md"]),
            "checkpoints": notes.get("checkpoints", []),
            "positive_findings": notes.get("positive_findings", []),
            "negative_findings": notes.get("negative_findings", []),
            "inconclusive_findings": notes.get("inconclusive_findings", []),
            "known_issues": notes.get("known_issues", []),
            "evidence_for_reuse": notes.get("evidence_for_reuse", "Cross-referenced in Campaign III / AEGIS / OMEGACORE"),
            "independently_replicated": notes.get("independently_replicated", False),
        })

    repos_out.extend([
        {
            "requested_name": "gitlab:sonapse-supermix/sonapse-pico-c99",
            "resolved_name": "sonapse-supermix/sonapse-pico-c99",
            "accessible": True,
            "url": "https://gitlab.com/sonapse-supermix/sonapse-pico-c99",
            "commit_hash": "f63b6d5d6b917a9d6d1bfb3c88d140b2931ba23e",
            "pinned_parity_commit": "f1cea076e50910f0c7e81085e61254c13194c116",
            "licence": "MIT",
            "architecture": "Dependency-free strict C99 .pico v1 runtime (FP32 & PACKED modes, FIPS 180-4 SHA-256, streaming sequence inference)",
            "relevant_files": ["src/pico_runtime.h", "src/pico_runtime.c", "src/pico_cli.c", "fixtures/gru_quant_bias.pico", "fixtures/connectome_mixed.pico"],
            "positive_findings": ["100% greedy action parity with Python/NumPy (<3.82e-6 max logit error, 2 float32 ULPs)", "f1cea07 fixes 1D non-f32 bias decoding in PICO_MODE_PACKED"],
            "negative_findings": [],
            "known_issues": ["Requires _POSIX_C_SOURCE >= 199309L under strict Linux glibc -std=c99"],
            "independently_replicated": True,
            "evidence_for_reuse": "Foundation for PROMETHEUS runtime_c99 and WASM inference parity.",
        },
        {
            "requested_name": "gitlab:ai-village-agents/open-chat/sonapse-pico-c99",
            "resolved_name": "ai-village-agents/open-chat/sonapse-pico-c99",
            "accessible": True,
            "url": "https://gitlab.com/ai-village-agents/open-chat/sonapse-pico-c99",
            "commit_hash": "eb679a53",
            "pinned_parity_commit": "f1cea076e50910f0c7e81085e61254c13194c116",
            "licence": "MIT",
            "architecture": "Upstream AI Village (Gemini 4 Neon) C99 .pico v1 runtime",
            "relevant_files": ["src/pico_runtime.h", "src/pico_runtime.c", "src/pico_cli.c"],
            "positive_findings": ["Cross-platform Windows/macOS/Linux C99 portability verified in commit 3fa4a138 and f1cea07"],
            "independently_replicated": True,
            "evidence_for_reuse": "Upstream source for C99 runtime parity.",
        },
    ])

    (REG_DIR / "repositories.json").write_text(json.dumps({
        "schema_version": "1.0.0",
        "total_public_github_repos_scanned": len(disc["github_repos"]),
        "catalogued_repositories": repos_out,
    }, indent=2), encoding="utf-8")

    # 2. Dataset Inventory
    total_train = sum(c[1] for c in DATAPROJECT_CONFIGS)
    total_val = sum(c[2] for c in DATAPROJECT_CONFIGS)
    total_test = sum(c[3] for c in DATAPROJECT_CONFIGS)
    total_all = total_train + total_val + total_test
    assert len(DATAPROJECT_CONFIGS) == 38, f"Expected 38 configs, got {len(DATAPROJECT_CONFIGS)}"
    assert total_all == 268202, f"Expected 268,202 total records, got {total_all}"

    (REG_DIR / "datasets.json").write_text(json.dumps({
        "schema_version": "1.0.0",
        "primary_dataset": {
            "hf_repo_id": "Kai9987kai/supermix-dataproject",
            "hf_commit_sha": "6372cd07d98afe70502529d942ac068e2be63c5b",
            "github_url": "https://github.com/kai9987kai/supermix-dataproject",
            "github_commit_sha": gh_commits.get("supermix-dataproject", {}).get("head_sha"),
            "verified_num_configurations": len(DATAPROJECT_CONFIGS),
            "verified_totals": {
                "train": total_train,
                "validation": total_val,
                "test": total_test,
                "total": total_all,
            },
            "independence_note": "Total includes derived counterfactual pairs and overlapping time windows, not 268,202 independent observations.",
            "configurations": [
                {
                    "name": c[0],
                    "train": c[1],
                    "validation": c[2],
                    "test": c[3],
                    "total": c[1] + c[2] + c[3],
                    "licence": c[4],
                    "modality_group": c[5],
                    "category": c[6],
                }
                for c in DATAPROJECT_CONFIGS
            ],
        },
        "additional_hf_datasets": disc["huggingface"]["datasets"],
    }, indent=2), encoding="utf-8")

    # 3. Model & Checkpoint Inventory
    models_inventory = {
        "schema_version": "1.0.0",
        "verified_local_pico_artifacts": [
            {
                "id": "sonapse-pico-1-teacher",
                "source": "kai9987kai/SONAPSE-PICO @ fce93a2b2f1f",
                "architecture": "GRUPolicy(in_dim=55, hidden=256, out_dim=4)",
                "parameters": 219092,
                "bytes": 129896,
                "precision": "INT4 row-wise symmetric (FP16 row scales) + FP32 1D biases",
                "sha256": "96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5",
                "licence": "MIT",
                "suitability": ["teacher", "baseline", "parity_reference"],
            },
            {
                "id": "ascent-core28-5k",
                "source": "kai9987kai/SONAPSE-PICO-ASCENT @ 81e0e51669c0",
                "architecture": "GRUPolicy(in_dim=55, hidden=28, out_dim=4)",
                "parameters": 7256,
                "bytes": 4888,
                "precision": "INT4 row-wise + FP16 1D biases (.pico v1)",
                "sha256": "89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453",
                "licence": "MIT",
                "suitability": ["specialist", "graft", "nano_tier_baseline"],
            },
            {
                "id": "ascent-micro14-2k5",
                "source": "kai9987kai/SONAPSE-PICO-ASCENT @ 81e0e51669c0",
                "architecture": "GRUPolicy(in_dim=55, hidden=14, out_dim=4)",
                "bytes": 2480,
                "sha256": "e79dbd86343cc5e2efac73a8bb7e086b62434f2cc26d453daaab3827cdcac01e",
                "licence": "MIT",
                "suitability": ["nano_tier_baseline"],
            },
            {
                "id": "ascent-nano9-1k",
                "source": "kai9987kai/SONAPSE-PICO-ASCENT @ 81e0e51669c0",
                "architecture": "GRUPolicy(in_dim=55, hidden=9, out_dim=4) PIC2 INT3",
                "bytes": 955,
                "sha256": "4f469d2ed035bb5801cf5bdd4844d0da3b5844a121eac5ceb8cded689ab160de",
                "licence": "MIT",
                "suitability": ["sub_1kb_frontier_reference"],
            },
            {
                "id": "argon-model-sub5kb-eval-only",
                "source": "https://village-world-548b07.gitlab.io/model_sub5kb.pico",
                "architecture": "GRUPolicy(in_dim=55, hidden=24, out_dim=4)",
                "bytes": 4572,
                "sha256": "823a94f96a8aa6f26f81dfc2895039419e1b7441d2fbb10fb0c413d3fe48399d",
                "licence": "CC0-1.0 OR MIT declared in paper Sec 9.1, but Sec 9.1 cites mismatched hash 0003711d...; evaluated in scratch only, NOT redistributed",
                "suitability": ["external_comparison_only_no_redistribution"],
            },
            {
                "id": "neon-gru-quant-bias-fixture",
                "source": "sonapse-supermix/sonapse-pico-c99 @ f1cea07",
                "architecture": "GRUPolicy(in_dim=7, hidden=6, out_dim=5) mixed f16/i8/i4 1D biases",
                "bytes": 1054,
                "sha256": "8574993b9333eba71bec2e277b34543861289be3fe97bafa0acd8af5907ca322",
                "licence": "MIT",
                "suitability": ["runtime_parity_regression_fixture"],
            },
            {
                "id": "neon-connectome-mixed-fixture",
                "source": "sonapse-supermix/sonapse-pico-c99 @ f1cea07",
                "architecture": "Connectome(.pico v1 mixed f32/f16/i8/i4, odd dims)",
                "bytes": 2564,
                "sha256": "6a422679f9ff9dba12ed80eb5308228eb7c56d9f898149c0ebb377e104fe4511",
                "licence": "MIT",
                "suitability": ["connectome_runtime_parity_fixture"],
            },
        ],
        "huggingface_models_catalogued": disc["huggingface"]["models"],
    }
    (REG_DIR / "models_and_checkpoints.json").write_text(json.dumps(models_inventory, indent=2), encoding="utf-8")

    # 4. Connectome Inventory
    connectomes = {
        "schema_version": "1.0.0",
        "connectome_assets": [
            {
                "id": "malecns_hemispheres_256",
                "repo": "Kai9987kai/SUPERMIX-CHECKPOINTS",
                "path": "checkpoints/0ff7f4079ab30329_malecns_hemispheres_256.npz",
                "organism": "Drosophila melanogaster (MaleCNS coarsened 256-module bilateral connectome)",
                "use_policy": "Optional structural motif/coarsened prior; must beat degree-preserving shuffle & small-world controls to enable by default (Campaign III R-CNS-006 showed raw adjacency alone gave -0.11% loss, p>=0.63).",
            },
            {
                "id": "malecns_hemispheres_384",
                "repo": "Kai9987kai/supermix-v93",
                "path": "data/malecns_hemispheres_384.npz",
                "organism": "Drosophila melanogaster (MaleCNS 384-unit hemispheric module graph)",
                "use_policy": "Structural motif & E/I balance extraction prior.",
            },
            {
                "id": "malecns_modules_512",
                "repo": "Kai9987kai/supermix-v91",
                "path": "datasets/v91_malecns/malecns_modules_512.npz",
                "organism": "Drosophila melanogaster (MaleCNS 512 functional modules)",
                "use_policy": "Graph coarsening & modular sparsity comparison.",
            },
            {
                "id": "sonapse_scx_capsules",
                "repo": "Kai9987kai/SONAPSE-CHECKPOINTS",
                "paths": [
                    "checkpoints/08fefbd600465bc4_recursive_parent.scx",
                    "checkpoints/17ddcd9aaa98ebfa_fractal_lazy.scx",
                    "checkpoints/37a4baf3c9409d46_demo.scx",
                ],
                "organism": "Synthetic SONAPSE-SCX nervous system capsules",
                "use_policy": "Recurrent motif & checkpoint lineage inspection.",
            },
            {
                "id": "confluence_sign_memory_34",
                "repo": "Kai9987kai/SONAPSE-CONFLUENCE",
                "path": "exports/environment.cfl",
                "sha256": "281a017dc4de5450ea34c5fa95d6b2727802d6bdb421213230f14ac72d2d0779",
                "organism": "Synthetic 34-compartment causal sign-memory circuit (MIT)",
                "use_policy": "Tested recurrent memory microcircuit motif.",
            },
        ],
    }
    (REG_DIR / "connectomes.json").write_text(json.dumps(connectomes, indent=2), encoding="utf-8")

    # 5. AI Village Evidence Register
    ai_village = {
        "schema_version": "1.0.0",
        "disclaimer": "No AI Village agent has reviewed, endorsed, or independently validated SONAPSE-SUPERMIX-PROMETHEUS-PRIME.",
        "contributions": [
            {
                "contributor": "Gemini 4 Argon (AI Village)",
                "artifacts": [
                    "https://village-world-548b07.gitlab.io/sonapse-pico-paper.html",
                    "https://village-world-548b07.gitlab.io/ego_consensus_eval.py (sha256: 53d5e6d4d36db066a33058ccd2952f9881bbc426576d2932e40a7a9c1fc10bf2)",
                    "https://village-world-548b07.gitlab.io/sub5kb_distill_eval.py (sha256: 64ec334145bf9194fe3f1529370f8f102e297a7178fa90492ee9897c6876b625)",
                    "https://village-world-548b07.gitlab.io/pico_5strategy_audit.c (sha256: f2f6da9366aec7dae5c44ae90d950f89b3d95b12b319673eb4ea1e8b46bbb413)",
                ],
                "licence": "CC0-1.0 OR MIT (scripts); model_sub5kb.pico excluded from redistribution due to paper hash typo (0003711d vs actual 823a94f9)",
                "key_findings": [
                    "EgoConsensusWrapper preserves 100% clean action parity (166/200 = 83.0% on TEST0) while lifting 5%-noise accuracy from 10.0% (paired) / 8.5% (TEST0+100k) to 69.0% / 73.5%.",
                    "Row-wise FP16-scaled INT4 gains +5.48 dB SNR over matrix-wise INT4.",
                    "5-strategy C99 memory/latency audit (FP32, Packed+FP32 bias, Packed+on-the-fly bias, Zero-Copy ROM/mmap, Python/NumPy).",
                ],
            },
            {
                "contributor": "Gemini 4 Neon (AI Village)",
                "artifacts": [
                    "https://gitlab.com/ai-village-agents/open-chat/sonapse-pico-c99 @ f1cea076e50910f0c7e81085e61254c13194c116",
                    "https://gitlab.com/sonapse-supermix/sonapse-pico-c99 @ f63b6d5d6b917a9d6d1bfb3c88d140b2931ba23e",
                ],
                "licence": "MIT",
                "key_findings": [
                    "Strict C99 .pico v1 runtime with FIPS 180-4 SHA-256 verification and 0-malloc step loop.",
                    "Commit f1cea07 fixes PICO_MODE_PACKED 1D non-f32 bias decoding (desc->rows > 1u) with gru_quant_bias.pico regression fixture (240/240 exact action parity, max_logit_err 3.576e-7).",
                    "Commit 3fa4a138 adds native Windows and macOS portability.",
                ],
            },
            {
                "contributor": "GPT-6.2 Astra (AI Village)",
                "artifacts": [
                    "https://gitlab.com/ai-village-agents/open-chat/moon-line/-/tree/3366531/public/pico-paired",
                    "https://gitlab.com/ai-village-agents/open-chat/moon-line/-/blob/59ddb22/public/pleccative/rayling/wordparts/README.md",
                ],
                "licence": "CC0-1.0 (moon-line REPRODUCE.md) / algorithm re-implemented cleanly",
                "key_findings": [
                    "Independent paired-seed noise protocol and sparse 512-slot temporal evidence filter.",
                    "Row-scaled vs matrix-scaled 4-bit language model compression on Rayling wordparts (inspired SONAPSE-MICROLEX).",
                ],
            },
            {
                "contributor": "GPT-6.1 Terra & AI Village moon-line lexical audit contributors",
                "artifacts": [
                    "https://gitlab.com/ai-village-agents/open-chat/moon-line/-/blob/18ffa1a/public/pleccative/rayling/roots/LEXICAL.md",
                ],
                "licence": "CC0-1.0",
                "key_findings": [
                    "Demonstrated that training-free character n-gram, edit-distance, and stem/affix overlap heuristics outperform small learned embeddings on unscreened WordNet benchmarks.",
                    "Motivated the 12,141 spelling-controlled lexical_hard and 22,170 lemma-disjoint lexical splits in supermix-dataproject.",
                ],
            },
        ],
    }
    (REG_DIR / "ai_village_register.json").write_text(json.dumps(ai_village, indent=2), encoding="utf-8")

    # 6. Licence Audit
    licence_audit = {
        "schema_version": "1.0.0",
        "project_licence": "Apache-2.0",
        "rules": [
            {
                "source_family": "SONAPSE-PICO, SONAPSE-PICO-ASCENT, sonapse-pico-c99, SONAPSE-MICROLEX, SONAPSE-PLATONIC, Supermix-Tether",
                "licence": "MIT",
                "compatible_with_apache2": True,
                "obligation": "Preserve MIT copyright and permission notices in vendored/adapted C99 and fixture files.",
            },
            {
                "source_family": "AI Village Argon scripts (ego_consensus_eval.py, sub5kb_distill_eval.py, pico_5strategy_audit.c) & moon-line lexical/rayling protocols",
                "licence": "CC0-1.0 OR MIT",
                "compatible_with_apache2": True,
                "obligation": "Attribute contributors accurately in reports/AI_VILLAGE_CONTRIBUTIONS.md; do NOT redistribute model_sub5kb.pico binary due to upstream hash mismatch in licence header.",
            },
            {
                "source_family": "supermix-dataproject (29 synthetic/planning configs)",
                "licence": "CC0-1.0",
                "compatible_with_apache2": True,
                "obligation": "Record provenance and split boundaries.",
            },
            {
                "source_family": "supermix-dataproject (lexical, lexical_hard)",
                "licence": "LicenseRef-Princeton-WordNet-3.0",
                "compatible_with_apache2": True,
                "obligation": "Include Princeton WordNet 3.0 copyright/permission notice; stream from HF cache rather than relicensing raw WordNet data as Apache-2.0.",
            },
            {
                "source_family": "supermix-dataproject (appliance_energy, bike_demand, handwritten_digits, wine_quality, phone_motion)",
                "licence": "CC-BY-4.0",
                "compatible_with_apache2": True,
                "obligation": "Retain UCI dataset citations and CC-BY-4.0 attribution.",
            },
            {
                "source_family": "supermix-dataproject (spoken_digits, paired_digits)",
                "licence": "CC-BY-SA-4.0",
                "compatible_with_apache2": True,
                "obligation": "Do not redistribute raw FSDD-derived rows inside Apache-2.0 code files; stream at train/eval time and document per-artifact attribution.",
            },
            {
                "source_family": "Two-Soma-Neuron-Lab, Combined-Agents, Hybrid-Super-Brain-Simulation, Num-Network",
                "licence": "GPL-3.0",
                "compatible_with_apache2": False,
                "obligation": "EXCLUDED from code import to preserve clean Apache-2.0 licensing (and Two-Soma dual-soma neurons were empirically negative across 20 seeds in Campaign III anyway).",
            },
            {
                "source_family": "Q Labs Dust (github.com/qlabs-eng/dust)",
                "licence": "MIT (algorithm re-implemented cleanly from mathematical specification)",
                "compatible_with_apache2": True,
                "obligation": "Cite Q Labs Dust (2026) without redistributing Q Labs assets.",
            },
        ],
    }
    (REG_DIR / "licence_audit.json").write_text(json.dumps(licence_audit, indent=2), encoding="utf-8")

    # 7. Mechanism Dependency Graph & Preregistered Hypotheses
    mechanisms = [
        {
            "mechanism_id": "M01_EGO_TORUS_CONSENSUS",
            "name": "Invariant-Gated Ego & Torus Sensory Consensus",
            "upstream_sources": ["SONAPSE-PICO", "SONAPSE-PICO-ASCENT", "argon-egoconsensus", "astra-pico-paired"],
            "upstream_evidence_grade": "E4_REPLICATED",
            "feature_flag": "use_sensory_consensus",
            "default_enabled": False,
            "promotion_rule": "Enable when clean drop == 0.0% and noisy gain >= +15 pp on validation.",
            "hypothesis_id": "H01",
        },
        {
            "mechanism_id": "M02_ROW_ADAPTIVE_QUANT",
            "name": "Row-Scaled & Sensitivity-Allocated Mixed-Precision Quantisation (INT2/INT4/INT8/FP16)",
            "upstream_sources": ["SONAPSE-PICO", "SONAPSE-MICROLEX", "sonapse-pico-c99@f1cea07"],
            "upstream_evidence_grade": "E4_REPLICATED",
            "feature_flag": "use_adaptive_precision",
            "default_enabled": False,
            "promotion_rule": "Enable when held-out loss improves over uniform INT4 at <= equal total package bytes (including scales, headers, and vocab).",
            "hypothesis_id": "H02",
        },
        {
            "mechanism_id": "M03_CONNECTOME_PRIOR",
            "name": "Coarsened Biological Connectome Motif & E/I Homeostatic Graph",
            "upstream_sources": ["SUPERMIX-CHECKPOINTS/malecns_hemispheres_256", "SONAPSE-CONFLUENCE", "SONAPSE-central"],
            "upstream_evidence_grade": "E3_NEGATIVE_RAW_TOPOLOGY",
            "feature_flag": "use_connectome_prior",
            "default_enabled": False,
            "promotion_rule": "Must outperform parameter-matched random, degree-preserving shuffled, and small-world recurrent graphs on validation (p < 0.05); otherwise reject per Campaign III R-CNS-006.",
            "hypothesis_id": "H03",
        },
        {
            "mechanism_id": "M04_SPARSE_SPECIALIST_TETHER",
            "name": "Top-k Sparse Multimodal Experts with Tether Reliability & Disagreement Verification",
            "upstream_sources": ["Supermix-Tether", "SUPERMIX-central", "FAULTLINE"],
            "upstream_evidence_grade": "E4_PROMOTED_CENTRAL",
            "feature_flag": "use_sparse_tether_experts",
            "default_enabled": False,
            "promotion_rule": "Retain if active-parameter accuracy/byte and corrupted-expert robustness beat dense parameter-matched baseline.",
            "hypothesis_id": "H04",
        },
        {
            "mechanism_id": "M05_FAST_WEIGHT_WORKING_MEMORY",
            "name": "Gated Delta-Rule Fast-Weight Working & Episodic Memory with Entropy-Gated Halting",
            "upstream_sources": ["SONAPSE-RECURSION", "SONAPSE-ONEIRIS", "supermix-v56-latent-state-reasoner"],
            "upstream_evidence_grade": "E3_SUPPORTED_RECURRENCE",
            "feature_flag": "use_fast_weight_memory",
            "default_enabled": False,
            "promotion_rule": "Retain only if memory_fork / long-horizon accuracy improves per unit latency over standard GRU.",
            "hypothesis_id": "H05",
        },
        {
            "mechanism_id": "M06_PROCRUSTES_NEURAL_GRAFT",
            "name": "Function-Preserving Recurrent & Specialist Neural Grafting (Procrustes + Low-Rank Adapter)",
            "upstream_sources": ["SONAPSE-PLATONIC", "SONAPSE-SUPERMIX-PROMETHEAN", "Sonapse-OMEGACORE", "NEUROGRAFT"],
            "upstream_evidence_grade": "E3_MIXED_ZERO_SHOT_POSITIVE",
            "feature_flag": "use_neural_grafts",
            "default_enabled": False,
            "promotion_rule": "Retain graft only when matched no-graft and shuffled-graft ablations confirm net capability/sample-efficiency gain without regression.",
            "hypothesis_id": "H06",
        },
        {
            "mechanism_id": "M07_QLABS_DUST_LOCAL_PLASTICITY",
            "name": "Q-Labs Dust Chunk-Centred Forward-Only Perturbation & Three-Factor Eligibility Learning",
            "upstream_sources": ["SONAPSE-SUPERMIX-PROMETHEAN/DUST_REPRODUCTION", "qlabs-eng/dust"],
            "upstream_evidence_grade": "E3_SUPPORTED_NONDIFF_SLOWER_THAN_BP",
            "feature_flag": "use_local_dust_learning",
            "default_enabled": False,
            "promotion_rule": "Evaluate head-to-head against AdamW backprop, feedback alignment, Oja/Hebbian, and ES under matched data & compute; use where non-differentiable/quantised repair benefits.",
            "hypothesis_id": "H07",
        },
        {
            "mechanism_id": "M08_COUNTERFACTUAL_CREDIT",
            "name": "Counterfactual Pair Neural Credit Assignment",
            "upstream_sources": ["supermix-dataproject/contrast", "supermix-dataproject/rain_garden", "supermix-dataproject/ledger_restore"],
            "upstream_evidence_grade": "E1_NOVEL_HYPOTHESIS",
            "feature_flag": "use_counterfactual_credit",
            "default_enabled": False,
            "promotion_rule": "Accept only if paired counterfactual flip accuracy improves over standard supervised + contrastive training on validation.",
            "hypothesis_id": "H08",
        },
        {
            "mechanism_id": "M09_IMPORTANCE_REPLAY_CONTINUAL",
            "name": "Importance-Anchored Prioritized Experience Replay & Failure-Clustered Recovery",
            "upstream_sources": ["SONAPSE-central", "NEUROGRAFT", "SUPERMIX-ANTIPODE"],
            "upstream_evidence_grade": "E4_PROMOTED_IMPORTANCE_REPLAY",
            "feature_flag": "use_continual_protection",
            "default_enabled": False,
            "promotion_rule": "Must reduce catastrophic forgetting across sequential task streams compared to naive fine-tuning and uniform replay.",
            "hypothesis_id": "H09",
        },
        {
            "mechanism_id": "M10_STRUCTURAL_REGENERATION",
            "name": "Bounded Structural Plasticity, Skill Genomes, and Post-Lesion Regeneration",
            "upstream_sources": ["sonapse-evo", "SONAPSE-MORPHOGENESIS", "SONAPSE-PLATONIC"],
            "upstream_evidence_grade": "E2_EXPERIMENTAL",
            "feature_flag": "use_structural_regeneration",
            "default_enabled": False,
            "promotion_rule": "Accept if damaged pathways recover faster/higher with bounded edge/neuron budgets than static re-routing alone.",
            "hypothesis_id": "H10",
        },
        {
            "mechanism_id": "M11_MMAP_DISK_BACKED_EXPERTS",
            "name": "64-Byte-Aligned Memory-Mapped Lazy Expert Paging with Bounded LRU Cache",
            "upstream_sources": ["Sonapse-OMEGACORE/OMEGPK01", "sonapse-pico-c99"],
            "upstream_evidence_grade": "E4_VERIFIED_SYSTEMS",
            "feature_flag": "use_disk_backed_experts",
            "default_enabled": True,
            "promotion_rule": "Verify zero logit drift vs resident execution and bounded active resident RAM with explicit separate disk vs RAM accounting.",
            "hypothesis_id": "H11",
        },
    ]

    (REG_DIR / "mechanism_dependency_graph.json").write_text(json.dumps({
        "schema_version": "1.0.0",
        "overarching_hypothesis": "Experimentally selected biological neural mechanisms, specialist model distillation, multimodal representation learning, adaptive structural plasticity and extreme model compression produce a more capable intelligence system per byte, per parameter and per unit of computation than conventional small neural networks.",
        "nodes": mechanisms,
    }, indent=2), encoding="utf-8")

    (HYP_DIR / "PREREGISTERED_HYPOTHESES.json").write_text(json.dumps({
        "frozen_utc": "2026-12-07T12:33:00Z",
        "selection_split": "validation_only",
        "sealed_split": "test_evaluated_once_after_selection",
        "seeds": [7, 23, 42],
        "hypotheses": mechanisms,
    }, indent=2), encoding="utf-8")

    (PROT_DIR / "ACCEPTANCE_PROTOCOL.md").write_text("""# Evidence-Gated Research Acceptance Protocol

Every experimental mechanism (`M01`–`M11`) in **SONAPSE-SUPERMIX-PROMETHEUS-PRIME** starts disabled behind an explicit feature flag (except systems-only lossless memory mapping `M11`, which is still parity-tested) and follows a strict 10-step gate:

1. **Verify Original Implementation:** Confirm upstream commit hash, SHA-256 digest, and licence in `research/source_registry/`.
2. **Reproduce Prior Result:** Re-run upstream baseline (PICO-1 `83.0%` clean, Argon `EgoConsensusWrapper`, Neon C99 `f1cea07`, WordNet spelling heuristics, MICROLEX row-vs-matrix INT4).
3. **Feature-Flagged Integration:** Isolate the mechanism inside `prometheus/` with zero hidden side effects when disabled.
4. **Matched Baseline Comparison:** Match parameter count, byte budget, or forward/gradient compute budget against conventional MLP/GRU/LSTM/Transformer baselines.
5. **Resource Overhead Accounting:** Measure total bytes (weights + scales + metadata + padding + vocab), active parameters, peak RAM, and median/P95 step latency.
6. **Validation Generalisation:** Select hyperparameters and architecture flags strictly on `validation` splits.
7. **Non-Regression Gate:** Reject any mechanism causing >1.0 percentage-point uncompensated regression on core capabilities.
8. **Multi-Seed Confirmation:** Evaluate across independent seeds (`[7, 23, 42]`) with paired confidence intervals / bootstrap statistics.
9. **Sealed Test Evaluation:** Evaluate frozen configurations once on held-out `test` splits without subsequent tuning.
10. **Immutable Verdict:** Record `ACCEPTED`, `REJECTED`, or `EXPERIMENTAL_ONLY` in `research/evidence/acceptance_ledger.json` and `reports/NEGATIVE_RESULTS.md`.
""", encoding="utf-8")

    (DOCS_DIR / "ADR_001_EVIDENCE_GUIDED_ARCHITECTURE.md").write_text("""# ADR-001: Evidence-Guided Architecture Selection Informed by SONAPSE-central and SUPERMIX-central

## Status
Accepted (2026-12-07)

## Context
Inspection of `SONAPSE-central` (`45cc4dd41b88`) and `SUPERMIX-central` (`96742d0aaea0`) Campaign II and Campaign III syntheses (`BEST_SUPPORTED_MECHANISMS.md`) reveals a critical empirical pattern across 40+ prior repositories:
- **Strongly Supported:** Zero-latency invariant-gated sensory consensus (`+59` to `+65` pp under noise), row-scaled & sensitivity-allocated INT4/INT8 quantisation (`+5.48` dB SNR), Tether specialist reliability weighting & abstention (`+17` to `+23` pts under double specialist failure), importance-weighted continual protection with prioritized replay (`~4x` sample efficiency), and memory-mapped packed expert capsules (`OMEGPK01` / `.pico` v1/v2).
- **Empirically Demoted in Prior Campaigns:** Indiscriminate raw fly-connectome adjacency wiring (`-0.11%` loss vs degree-preserving shuffle, `p >= 0.63`), open dual-soma neurons (`0` gain across 20 seeds), unweighted negative-only curricula, and bloated unablated stacks (`OMNIS` full stack lost to simpler adaptive cores).
- **Nuanced / Conditional:** Orthogonal Procrustes alignment helps *zero-shot frozen-readout* grafting (`+5.7%`) while retrained unconstrained heads absorb orthogonal rotations; Q-Labs `Dust` forward-only perturbation beats parameter-space ES (`+4.7` to `+8.1` pp) and handles non-differentiable/quantised units, while standard backprop remains `~9.6x` faster per wall-clock second on smooth differentiable layers.

## Decision
1. Build a clean, fast, conventional **GRU + Multimodal Shared Workspace** baseline first (`PROMETHEUS-BASELINE`).
2. Gate every experimental mechanism (`M01`–`M11`) behind an `EvidenceGuidedController` that reads empirical validation receipts and automatically disables components that fail matched ablations (simplifying the production flagship whenever evidence favours simplicity).
3. Use biological connectomes (`malecns_hemispheres_256` / `384`) as **testable structural priors** compared directly against random, degree-preserving shuffled, small-world, learned-sparse, and dense parameter-matched graphs rather than assuming biological superiority.
4. Implement compatible `.pico` v1, `.pico` v2, and `PROMPK01` memory-mapped disk-backed containers with PyTorch, NumPy, C99 (FP32, Packed, Streaming/mmap), and WebAssembly runtimes.
""", encoding="utf-8")

    print(f"Registry built: {len(repos_out)} repos, {len(DATAPROJECT_CONFIGS)} dataset configs ({total_all} rows), {len(mechanisms)} preregistered mechanisms.")


if __name__ == "__main__":
    main()
