"""Comprehensive automated pytest suite for SONAPSE-SUPERMIX-PROMETHEUS-PRIME."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from environments.gridworld import TEST0, EgoConsensusWrapper, GridWorld, evaluate_gridworld
from prometheus.architecture import (
    EvidenceGuidedArchitectureController,
    PrometheusConfig,
    PrometheusPrimeModel,
)
from prometheus.compression import allocate_adaptive_precision
from prometheus.connectome import build_matched_topology, coarsen_connectome
from prometheus.datasets import AdaptiveCurriculumScheduler, featurize_payload
from prometheus.distillation import CompactGRUPolicy
from prometheus.evaluation import (
    char_ngram_similarity,
    predict_multiple_choice_heuristic,
    surface_overlap_stratum,
)
from prometheus.evaluation.nexus_bridge import NexusExperimentManifest, is_valid_scientific_metric_key
from prometheus.learning import (
    ContinualProtectionController,
    ForwardOnlyMLP,
    counterfactual_credit_loss,
    qlabs_dust_step,
)
from prometheus.memory import (
    BoundedEpisodicAndSemanticMemory,
    FunctionalSkillGenome,
    GatedDeltaFastWeightMemory,
)
from prometheus.modalities import (
    SUPPORTED_MODALITIES,
    apply_procrustes,
    fit_orthogonal_procrustes,
    linear_cka,
)
from prometheus.planning import BoundedLookaheadPlanner
from prometheus.plasticity import StructuralBudget, StructuralPlasticityController, compute_effective_rank
from prometheus.runtime import (
    C99PicoAgent,
    DiskBackedExpertPack,
    DiskPackFormatError,
    NumPyPicoAgent,
    PicoFormatError,
    PyTorchPicoAgent,
    load_pico_any,
    migrate_pico_v1_to_v2,
    migrate_pico_v2_to_v1,
    write_expert_pack,
)


def test_research_registry_and_dataproject_totals() -> None:
    ds_json = json.loads((REPO_ROOT / "research" / "source_registry" / "datasets.json").read_text(encoding="utf-8"))
    prim = ds_json["primary_dataset"]
    assert prim["verified_num_configurations"] == 38
    assert prim["verified_totals"]["total"] == 268202
    mech = json.loads((REPO_ROOT / "research" / "source_registry" / "mechanism_dependency_graph.json").read_text(encoding="utf-8"))
    assert len(mech["nodes"]) >= 11


def test_pico_v1_v2_integrity_and_five_runtime_parity(tmp_path: Path) -> None:
    # Verify upstream f1cea07 non-f32 1D bias regression fixture across all 5 host runtimes
    bias_fix = REPO_ROOT / "runtime_c99" / "fixtures" / "gru_quant_bias.pico"
    agents = [
        PyTorchPicoAgent(bias_fix),
        NumPyPicoAgent(bias_fix),
        C99PicoAgent(bias_fix, mode="fp32"),
        C99PicoAgent(bias_fix, mode="packed"),
        C99PicoAgent(bias_fix, mode="mmap_stream"),
    ]
    for ag in agents:
        ag.reset(1)
    rng = np.random.default_rng(42)
    for _ in range(15):
        obs = rng.standard_normal(7).astype(np.float32)
        outs = [ag.step(obs, return_logits=True) for ag in agents]
        acts = [o[0] for o in outs]
        assert len(set(acts)) == 1, f"Action mismatch across runtimes: {acts}"
        ref_lg = outs[1][1]
        for _, lg in outs:
            assert np.max(np.abs(lg - ref_lg)) < 1e-5

    # Verify C99 mmap_stream uses strictly less heap weight RAM than C99 fp32
    assert agents[4].heap_weight_bytes < agents[2].heap_weight_bytes
    for ag in agents[2:]:
        ag.close()

    # Verify 1-bit payload corruption is rejected by SHA-256
    corrupted = bytearray(bias_fix.read_bytes())
    corrupted[-40] ^= 0x01
    with pytest.raises(PicoFormatError):
        load_pico_any(bytes(corrupted), verify=True)

    # Verify v1 -> PIC2 v2 -> v1 migration round-trip & INT2 support
    stu = CompactGRUPolicy(in_dim=11, hidden_dim=8, out_dim=4)
    v1_p = tmp_path / "m_v1.pico"
    stu.export_v1(v1_p, weight_dtype="i4", bias_dtype="f16")
    v2_b = migrate_pico_v1_to_v2(v1_p, weight_bits=4)
    v1_rt = migrate_pico_v2_to_v1(v2_b)
    hdr_rt, _ = load_pico_any(v1_rt)
    assert hdr_rt["model"]["hidden"] == 8

    int2_b = stu.export_v2(None, weight_bits=2, bias_bits=16)
    assert len(int2_b) < len(v2_b)
    ag_i2 = NumPyPicoAgent(int2_b)
    ag_i2.reset(2)
    assert ag_i2.step(np.zeros((2, 11), dtype=np.float32)).shape == (2,)

    # Verify compiled WebAssembly binary header
    wasm_p = REPO_ROOT / "runtime_wasm" / "prometheus_pico.wasm"
    assert wasm_p.read_bytes()[:4] == b"\x00asm"


def test_ego_consensus_clean_zero_drop_and_missing_frame_recovery() -> None:
    core28 = REPO_ROOT / "checkpoints" / "upstream_baselines" / "ascent_core28_5k.pico"
    raw_res = evaluate_gridworld(NumPyPicoAgent(core28), range(TEST0, TEST0 + 16), {"noise": 0.0})
    ego_res = evaluate_gridworld(EgoConsensusWrapper(NumPyPicoAgent(core28)), range(TEST0, TEST0 + 16), {"noise": 0.0})
    assert raw_res["per_episode_success"] == ego_res["per_episode_success"]

    # Missing frame (-1 sentinel) reconstruction
    wrap = EgoConsensusWrapper(NumPyPicoAgent(core28))
    wrap.reset(1)
    env = GridWorld(TEST0, noise=0.05, noise_kind="missing_obs")
    for _ in range(10):
        act = wrap.step(env.obs())
        env.step(int(act[0]))


def test_disk_backed_prompk01_lru_and_tamper_detection(tmp_path: Path) -> None:
    res = {"trunk": np.ones((16, 16), dtype=np.float32)}
    exps = {f"exp_{i}": {"w": np.full((32, 16), float(i + 1), dtype=np.float32)} for i in range(5)}
    pk_path = tmp_path / "test_pack.prompk"
    receipt = write_expert_pack(pk_path, res, exps, precision_map={f"exp_{i}": "i8" for i in range(5)})
    assert receipt["block_region_start"] % 64 == 0

    pack = DiskBackedExpertPack(pk_path, max_cached_experts=2, enable_async_prefetch=False)
    for i in range(5):
        blk = pack.get_expert(f"exp_{i}")
        assert np.allclose(blk["w"], float(i + 1), atol=0.1)
    tel = pack.telemetry()
    assert len(tel["cached_expert_names"]) <= 2
    assert tel["evictions"] >= 3
    assert tel["active_resident_ram_bytes"] < tel["total_disk_storage_bytes"] * 4
    pack.close()

    # Corrupt a block byte and verify SHA-256 tamper rejection
    raw = bytearray(pk_path.read_bytes())
    raw[-10] ^= 0xFF
    bad_path = tmp_path / "bad.prompk"
    bad_path.write_bytes(bytes(raw))
    bad_pack = DiskBackedExpertPack(bad_path, max_cached_experts=2, enable_async_prefetch=False)
    with pytest.raises(DiskPackFormatError):
        bad_pack.get_expert("exp_4")
    bad_pack.close()


def test_unified_architecture_all_modalities_and_experimental_mechanisms(tmp_path: Path) -> None:
    core28 = REPO_ROOT / "checkpoints" / "upstream_baselines" / "ascent_core28_5k.pico"
    cfg = PrometheusConfig(
        latent_dim=32,
        hidden_dim=32,
        connectome_mode="connectome",
        use_sparse_tether_experts=True,
        use_fast_weight_memory=True,
        use_neural_grafts=True,
        use_adaptive_halting=True,
        use_hierarchical_timescales=True,
        task_heads={"gridworld": 4, "probe": 3},
    )
    mask = build_matched_topology("small_world", 32, density=0.25, seed=7)
    model = PrometheusPrimeModel(cfg, adjacency_mask=mask, graft_pico_path=core28)
    pa = model.parameter_accounting()
    assert pa["active_parameters_per_step"] < pa["total_parameters"]

    st = model.init_runtime_state(4)
    for mod in SUPPORTED_MODALITIES:
        x = torch.randn(4, 64)
        lg, st, tel = model.forward_step(x, task_name="probe", modality=mod, state=st)
        assert lg.shape == (4, 3)
        assert tel["ponder_steps"] >= 1

    # World model + bounded CEM planner
    planner = BoundedLookaheadPlanner(model.world_model, num_actions=4, horizon=2, num_candidates=8)
    planned_a, pinfo = planner.plan(st["h"])
    assert planned_a.shape == (4,)
    assert pinfo["planned_expected_return"].shape == (4,)

    # Q-Labs Dust forward-only training reduces loss on non-differentiable step units without autograd
    torch.manual_seed(7)
    fmlp = ForwardOnlyMLP(16, 24, 3, activation="step")
    x_toy = torch.randn(48, 16)
    y_toy = (x_toy[:, 0] + x_toy[:, 1] > 0).long()
    vels: dict[str, torch.Tensor] = {}
    l0 = qlabs_dust_step(fmlp, x_toy, y_toy, vels, k_draws=16, lr=0.1, orthogonal_draws=True)
    for _ in range(35):
        l_last = qlabs_dust_step(fmlp, x_toy, y_toy, vels, k_draws=16, lr=0.1, orthogonal_draws=True)
    assert all(p.grad is None for p in fmlp.parameters())
    assert l_last < l0

    # Bounded structural plasticity & effective rank
    pctrl = StructuralPlasticityController(StructuralBudget(max_active_neurons=32, max_synapses=300, min_synapses=32))
    clayer = model.connectome.compartment_layer
    assert clayer is not None
    ev = pctrl.prune_and_regrow(clayer.rec_raw, clayer.adj_mask, torch.randn_like(clayer.rec_raw), prune_fraction=0.15)
    assert ev["active_after"] <= 300
    assert compute_effective_rank(torch.randn(32, 16)) > 2.0

    # Continual rollback protection
    cprot = ContinualProtectionController()
    cprot.snapshot_for_rollback(fmlp)
    w_before = fmlp.fc1.weight.detach().clone()
    with torch.no_grad():
        fmlp.fc1.weight.zero_()
    assert cprot.rollback(fmlp)
    assert torch.allclose(fmlp.fc1.weight, w_before)

    # Functional skill genome round-trip
    gen = FunctionalSkillGenome(
        skill_id="test_skill",
        domain="probe",
        required_input_dim=32,
        hidden_dim=32,
        rank=4,
        out_dim=3,
        applicable_conditions={},
        memory_bytes=512,
        expected_accuracy=0.8,
        confidence_calibration_ece=0.05,
        evaluation_receipt={},
        dependencies=[],
        lora_down=np.random.randn(4, 32).astype(np.float32),
        lora_up=np.random.randn(32, 4).astype(np.float32),
        head_weight=np.random.randn(3, 32).astype(np.float32),
        head_bias=np.zeros(3, dtype=np.float32),
    )
    gp = tmp_path / "skill.npz"
    gen.save(gp)
    gen2 = FunctionalSkillGenome.load(gp)
    assert gen2.apply(torch.randn(5, 32)).shape == (5, 3)

    # Evidence-guided controller rejects regressive mechanism
    ctrl = EvidenceGuidedArchitectureController()
    dec = ctrl.evaluate_mechanism("M03_CONNECTOME_PRIOR", [0.80, 0.81, 0.79], [0.78, 0.77, 0.78], max_capability_regression=0.03)
    assert dec["verdict"] == "REJECTED"
    assert not dec["enabled_in_flagship_default"]


def test_lexical_heuristics_and_nexus_metric_hygiene() -> None:
    assert char_ngram_similarity("running", "runner") > char_ngram_similarity("running", "octopus")
    assert surface_overlap_stratum("submarine", "underwater vessel") == "zero_overlap"
    pred = predict_multiple_choice_heuristic("astronomy", ["biology", "astronomical", "geology"], "char_ngram")
    assert pred == 1
    assert is_valid_scientific_metric_key("test_accuracy")
    assert not is_valid_scientific_metric_key("random_seed")
    assert not is_valid_scientific_metric_key("batch_size")
    man = NexusExperimentManifest(
        experiment_id="TEST-001",
        architecture_identity="PROMETHEUS-SMOKE",
        protocol="pytest",
        hypothesis="test",
        evaluation_metrics={"test_accuracy": 0.9, "random_seed": 7.0},
    ).to_dict()
    assert "test_accuracy" in man["evaluation_metrics"]
    assert "random_seed" not in man["evaluation_metrics"]
