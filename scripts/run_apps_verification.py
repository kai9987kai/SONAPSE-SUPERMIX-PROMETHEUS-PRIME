"""Execute offline verification of all four flagship applications using the real
trained checkpoints and save measured JSON receipts to `research/evidence/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from applications.chat.app import run_chat_benchmark
from applications.connectome_studio.app import run_connectome_studio_demo
from applications.multimodal_lab.app import run_multimodal_lab_demo
from applications.world.app import run_headless_world_demo


def main() -> None:
    print("[Apps 1/4] Verifying PROMETHEUS World (2D + 3D + C99 parity + world-model counterfactuals)...", flush=True)
    w_res = run_headless_world_demo()
    print(f"  World clean={w_res['clean_episode']} noisy_ego={w_res['noisy5_with_consensus']}", flush=True)

    print("[Apps 2/4] Verifying PROMETHEUS Chat (free generation vs grounded retrieval + tools + user memory)...", flush=True)
    c_res = run_chat_benchmark()
    print(f"  Chat eval={c_res['evaluation']}", flush=True)

    print("[Apps 3/4] Verifying PROMETHEUS Multimodal Lab (7-modality fusion + cross-modal retrieval)...", flush=True)
    m_res = run_multimodal_lab_demo()
    print(f"  Multimodal retrieval={m_res['heldout_test_audio_to_image_prototype_retrieval']} paired_acc={m_res['paired_digits_multimodal_agreement_test_acc']}", flush=True)

    print("[Apps 4/4] Verifying PROMETHEUS Connectome Studio (live runtime telemetry vs causal interventions)...", flush=True)
    s_res = run_connectome_studio_demo()
    print(f"  Studio causal delta={s_res['actual_runtime_telemetry']['causal_impact_delta']}", flush=True)


if __name__ == "__main__":
    main()
