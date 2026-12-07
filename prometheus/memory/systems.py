"""Seven-Tier Bounded Memory Architecture & Skill Consolidation (Sections 5.4, 5.6, 8.4).

Implements distinct, bounded memory systems:
1. Working memory (Gated DeltaNet-style fast-weight outer-product associative state)
2. Episodic memory (cosine-deduplicated ring/priority buffer with retention decay)
3. Semantic memory (prototype concept bank with Engram-style conditional lookup)
4. Procedural skill memory & Functional Skill Genomes (compact transplantable adapters + receipts)
5. Fast-weight associative memory (inference-time rapid key-value binding)
6. Failure memory (ANTIPODE-inspired clustered error & overconfidence registry)
7. Persistent long-term memory (JSON/NPZ serialisable user/agent store with capacity bounds)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaFastWeightMemory(nn.Module):
    """Sections 5.4 & 5.6: Gated DeltaNet-style fast-weight associative working memory.

    Maintains a per-episode fast matrix `S_t in R^{B x D x D}` updated via delta rule:
        v_old = S_{t-1} k_t
        S_t   = decay_t * S_{t-1} + beta_t * (v_t - v_old) @ k_t^T
    providing O(D^2) persistent working memory without unbounded KV-cache growth.
    """

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.beta_gate = nn.Linear(dim, 1)
        self.decay_gate = nn.Linear(dim, 1)
        self.out_proj = nn.Linear(dim, dim)

    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.dim, self.dim, dtype=torch.float32, device=device)

    def forward(self, h: torch.Tensor, fast_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.q_proj(h), dim=-1)
        k = F.normalize(self.k_proj(h), dim=-1)
        v = torch.tanh(self.v_proj(h))
        beta = torch.sigmoid(self.beta_gate(h)).unsqueeze(-1)   # [B, 1, 1]
        decay = (0.75 + 0.24 * torch.sigmoid(self.decay_gate(h))).unsqueeze(-1)

        v_old = torch.bmm(fast_state, k.unsqueeze(-1)).squeeze(-1)
        delta = (v - v_old).unsqueeze(-1) * k.unsqueeze(1)
        next_state = (decay * fast_state + beta * delta).clamp(-5.0, 5.0)
        readout = torch.bmm(next_state, q.unsqueeze(-1)).squeeze(-1)
        return self.out_proj(readout), next_state


class BoundedEpisodicAndSemanticMemory:
    """Bounded episodic buffer + consolidated semantic prototype bank with cosine deduplication."""

    def __init__(
        self,
        dim: int = 64,
        max_episodes: int = 256,
        max_semantic_concepts: int = 64,
        dedup_cosine_threshold: float = 0.96,
    ) -> None:
        self.dim = dim
        self.max_episodes = max_episodes
        self.max_semantic_concepts = max_semantic_concepts
        self.dedup_cosine_threshold = dedup_cosine_threshold

        self.ep_keys = np.zeros((0, dim), dtype=np.float32)
        self.ep_vals = np.zeros((0, dim), dtype=np.float32)
        self.ep_priority = np.zeros((0,), dtype=np.float32)
        self.ep_hits = np.zeros((0,), dtype=np.int32)
        self.ep_tags: list[str] = []

        self.sem_keys = np.zeros((0, dim), dtype=np.float32)
        self.sem_vals = np.zeros((0, dim), dtype=np.float32)
        self.sem_counts = np.zeros((0,), dtype=np.int32)
        self.deduplicated_writes = 0
        self.evictions = 0

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)

    def write_episode(self, key: np.ndarray, value: np.ndarray, priority: float = 1.0, tag: str = "") -> bool:
        kn = self._norm(key)[0]
        vn = np.asarray(value, dtype=np.float32).ravel()[: self.dim]
        if len(self.ep_keys) > 0:
            sims = self.ep_keys @ kn
            best_i = int(np.argmax(sims))
            if float(sims[best_i]) >= self.dedup_cosine_threshold:
                # Merge duplicate experience & increment hit count for skill/semantic consolidation
                self.ep_vals[best_i] = 0.7 * self.ep_vals[best_i] + 0.3 * vn
                self.ep_priority[best_i] = max(float(self.ep_priority[best_i]), float(priority))
                self.ep_hits[best_i] += 1
                self.deduplicated_writes += 1
                if self.ep_hits[best_i] >= 3:
                    self._consolidate_to_semantic(self.ep_keys[best_i], self.ep_vals[best_i])
                return False

        if len(self.ep_keys) >= self.max_episodes:
            # Decay priorities and evict lowest-priority entry (strict memory bound)
            self.ep_priority *= 0.98
            drop_i = int(np.argmin(self.ep_priority))
            self.ep_keys = np.delete(self.ep_keys, drop_i, axis=0)
            self.ep_vals = np.delete(self.ep_vals, drop_i, axis=0)
            self.ep_priority = np.delete(self.ep_priority, drop_i, axis=0)
            self.ep_hits = np.delete(self.ep_hits, drop_i, axis=0)
            self.ep_tags.pop(drop_i)
            self.evictions += 1

        self.ep_keys = np.vstack([self.ep_keys, kn[None, :]]) if len(self.ep_keys) else kn[None, :]
        self.ep_vals = np.vstack([self.ep_vals, vn[None, :]]) if len(self.ep_vals) else vn[None, :]
        self.ep_priority = np.append(self.ep_priority, np.float32(priority))
        self.ep_hits = np.append(self.ep_hits, np.int32(1))
        self.ep_tags.append(tag)
        return True

    def _consolidate_to_semantic(self, key: np.ndarray, val: np.ndarray) -> None:
        kn = self._norm(key)[0]
        if len(self.sem_keys) > 0:
            sims = self.sem_keys @ kn
            bi = int(np.argmax(sims))
            if float(sims[bi]) >= 0.85:
                c = self.sem_counts[bi] + 1
                self.sem_keys[bi] = self._norm(((c - 1) * self.sem_keys[bi] + kn))[0]
                self.sem_vals[bi] = ((c - 1) * self.sem_vals[bi] + val) / float(c)
                self.sem_counts[bi] = c
                return
        if len(self.sem_keys) >= self.max_semantic_concepts:
            drop_i = int(np.argmin(self.sem_counts))
            self.sem_keys = np.delete(self.sem_keys, drop_i, axis=0)
            self.sem_vals = np.delete(self.sem_vals, drop_i, axis=0)
            self.sem_counts = np.delete(self.sem_counts, drop_i, axis=0)
        self.sem_keys = np.vstack([self.sem_keys, kn[None, :]]) if len(self.sem_keys) else kn[None, :]
        self.sem_vals = np.vstack([self.sem_vals, val[None, :]]) if len(self.sem_vals) else val[None, :]
        self.sem_counts = np.append(self.sem_counts, np.int32(1))

    def retrieve(self, query: np.ndarray, top_k: int = 4) -> np.ndarray:
        qn = self._norm(query)
        B = qn.shape[0]
        out = np.zeros((B, self.dim), dtype=np.float32)
        if len(self.ep_keys) == 0 and len(self.sem_keys) == 0:
            return out
        all_k = np.vstack([a for a in (self.ep_keys, self.sem_keys) if len(a) > 0])
        all_v = np.vstack([a for a in (self.ep_vals, self.sem_vals) if len(a) > 0])
        sims = qn @ all_k.T
        k = min(top_k, all_k.shape[0])
        idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        for b in range(B):
            sel = idx[b]
            w = np.exp(5.0 * (sims[b, sel] - sims[b, sel].max()))
            w /= max(float(w.sum()), 1e-8)
            out[b] = (w[:, None] * all_v[sel]).sum(axis=0)
        return out

    def stats(self) -> dict[str, Any]:
        ep_bytes = int(self.ep_keys.nbytes + self.ep_vals.nbytes + self.ep_priority.nbytes + self.ep_hits.nbytes)
        sem_bytes = int(self.sem_keys.nbytes + self.sem_vals.nbytes + self.sem_counts.nbytes)
        return {
            "episodic_entries": int(len(self.ep_keys)),
            "semantic_concepts": int(len(self.sem_keys)),
            "deduplicated_writes": self.deduplicated_writes,
            "evictions": self.evictions,
            "total_memory_bytes": ep_bytes + sem_bytes,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            ep_keys=self.ep_keys,
            ep_vals=self.ep_vals,
            ep_priority=self.ep_priority,
            ep_hits=self.ep_hits,
            sem_keys=self.sem_keys,
            sem_vals=self.sem_vals,
            sem_counts=self.sem_counts,
        )

    def load(self, path: str | Path) -> None:
        d = np.load(path, allow_pickle=False)
        self.ep_keys = d["ep_keys"].astype(np.float32)
        self.ep_vals = d["ep_vals"].astype(np.float32)
        self.ep_priority = d["ep_priority"].astype(np.float32)
        self.ep_hits = d["ep_hits"].astype(np.int32)
        self.sem_keys = d["sem_keys"].astype(np.float32)
        self.sem_vals = d["sem_vals"].astype(np.float32)
        self.sem_counts = d["sem_counts"].astype(np.int32)
        self.ep_tags = ["restored"] * len(self.ep_keys)


class FailureMemoryBank:
    """Section 5.6 & 7.4: Structured ANTIPODE-inspired failure & overconfidence store."""

    def __init__(self, max_records: int = 256) -> None:
        self.max_records = max_records
        self.records: list[dict[str, Any]] = []

    def log_failure(
        self,
        kind: str,
        task_name: str,
        input_vec: np.ndarray,
        target_label: int,
        predicted_label: int,
        confidence: float,
    ) -> None:
        severity = float(confidence) * (1.5 if confidence >= 0.80 else 1.0)
        entry = {
            "kind": kind,
            "task_name": task_name,
            "input_vec": np.asarray(input_vec, dtype=np.float32),
            "target_label": int(target_label),
            "predicted_label": int(predicted_label),
            "confidence": float(confidence),
            "severity": severity,
        }
        if len(self.records) >= self.max_records:
            min_i = int(np.argmin([r["severity"] for r in self.records]))
            self.records.pop(min_i)
        self.records.append(entry)

    def sample_corrective_batch(self, task_name: str | None, batch_size: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        pool = [r for r in self.records if (task_name is None or r["task_name"] == task_name)]
        if not pool:
            return []
        weights = np.array([max(0.05, r["severity"]) for r in pool], dtype=np.float64)
        weights /= weights.sum()
        k = min(batch_size, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False, p=weights)
        return [pool[int(i)] for i in idx]


@dataclass
class FunctionalSkillGenome:
    """Section 8.4: Compact transplantable procedural skill package with evaluation receipt."""

    skill_id: str
    domain: str
    required_input_dim: int
    hidden_dim: int
    rank: int
    out_dim: int
    applicable_conditions: dict[str, Any]
    memory_bytes: int
    expected_accuracy: float
    confidence_calibration_ece: float
    evaluation_receipt: dict[str, Any]
    dependencies: list[str]
    lora_down: np.ndarray
    lora_up: np.ndarray
    head_weight: np.ndarray
    head_bias: np.ndarray

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        down = torch.from_numpy(self.lora_down).to(h.device)
        up = torch.from_numpy(self.lora_up).to(h.device)
        hw = torch.from_numpy(self.head_weight).to(h.device)
        hb = torch.from_numpy(self.head_bias).to(h.device)
        h_adapted = h + F.gelu(h @ down.t()) @ up.t()
        return h_adapted @ hw.t() + hb

    def save(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            k: v
            for k, v in asdict(self).items()
            if k not in ("lora_down", "lora_up", "head_weight", "head_bias")
        }
        np.savez_compressed(
            p,
            meta_json=np.array(json.dumps(meta)),
            lora_down=self.lora_down.astype(np.float16),
            lora_up=self.lora_up.astype(np.float16),
            head_weight=self.head_weight.astype(np.float16),
            head_bias=self.head_bias.astype(np.float32),
        )
        raw = p.read_bytes()
        return {"path": str(p), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    @classmethod
    def load(cls, path: str | Path) -> FunctionalSkillGenome:
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta_json"].item()))
        return cls(
            **meta,
            lora_down=d["lora_down"].astype(np.float32),
            lora_up=d["lora_up"].astype(np.float32),
            head_weight=d["head_weight"].astype(np.float32),
            head_bias=d["head_bias"].astype(np.float32),
        )
