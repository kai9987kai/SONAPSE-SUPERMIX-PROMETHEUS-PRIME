"""Non-neural lexical and spelling baselines for Section 3.5 (AI Village WordNet audit).

Implements character n-gram Jaccard/cosine matching, normalised Levenshtein edit
distance, token/stem overlap heuristics, morphological family overlap detection,
and stratified evaluation across zero-overlap, low-overlap, and high-overlap subsets.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(s: str) -> str:
    return " ".join(TOKEN_RE.findall(str(s).lower()))


def char_ngrams(s: str, n: int = 3) -> Counter[str]:
    clean = f"^{normalize_text(s)}$"
    if len(clean) < n:
        return Counter({clean: 1})
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def char_ngram_similarity(a: str, b: str, n: int = 3) -> float:
    ca = char_ngrams(a, n=n)
    cb = char_ngrams(b, n=n)
    if not ca or not cb:
        return 0.0
    keys = set(ca) | set(cb)
    dot = sum(ca[k] * cb[k] for k in keys)
    na = float(np.sqrt(sum(v * v for v in ca.values())))
    nb = float(np.sqrt(sum(v * v for v in cb.values())))
    return dot / max(na * nb, 1e-12)


def normalized_edit_similarity(a: str, b: str) -> float:
    sa = normalize_text(a)
    sb = normalize_text(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    # Dynamic programming Levenshtein distance
    m, n = len(sa), len(sb)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ca = sa[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == sb[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    dist = prev[n]
    return 1.0 - (dist / max(m, n))


def lexical_overlap_score(a: str, b: str) -> float:
    ta = set(TOKEN_RE.findall(str(a).lower()))
    tb = set(TOKEN_RE.findall(str(b).lower()))
    if not ta or not tb:
        return 0.0
    # Exact token Jaccard + 4-char stem prefix Jaccard (morphological family detector)
    exact = len(ta & tb) / len(ta | tb)
    pa = {t[:4] for t in ta if len(t) >= 4}
    pb = {t[:4] for t in tb if len(t) >= 4}
    stem = (len(pa & pb) / len(pa | pb)) if (pa and pb) else 0.0
    return 0.5 * exact + 0.5 * stem


def surface_overlap_stratum(query: str, answer_choice: str) -> str:
    """Classify a lexical item by surface/morphological overlap between query and target."""
    ov = max(
        lexical_overlap_score(query, answer_choice),
        char_ngram_similarity(query, answer_choice, n=3),
    )
    if ov <= 0.05:
        return "zero_overlap"
    if ov <= 0.25:
        return "low_overlap"
    return "high_overlap"


def predict_multiple_choice_heuristic(
    prompt: str,
    choices: list[str],
    method: str = "char_ngram",
) -> int:
    scores = []
    for idx, ch in enumerate(choices):
        if method == "char_ngram":
            sc = 0.6 * char_ngram_similarity(prompt, ch, n=3) + 0.4 * char_ngram_similarity(prompt, ch, n=4)
        elif method == "edit_distance":
            sc = normalized_edit_similarity(prompt, ch)
        elif method == "lexical_overlap":
            sc = lexical_overlap_score(prompt, ch)
        else:
            raise ValueError(f"Unknown heuristic {method}")
        # Deterministic tie-break by index
        scores.append((sc, -idx))
    return int(-max(scores)[1])


class CooccurrenceDictionaryRetriever:
    """Non-neural TF-IDF / character+word co-occurrence dictionary baseline."""

    def __init__(self, max_features: int = 4096) -> None:
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.assoc: np.ndarray | None = None

    def _tokens(self, text: str) -> list[str]:
        words = TOKEN_RE.findall(text.lower())
        bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        return words + bigrams

    def fit(self, pairs: list[tuple[str, str]]) -> None:
        df: Counter[str] = Counter()
        for q, ans in pairs:
            for tok in set(self._tokens(q)) | set(self._tokens(ans)):
                df[tok] += 1
        top = [tok for tok, _ in df.most_common(self.max_features)]
        self.vocab = {t: i for i, t in enumerate(top)}
        V = len(self.vocab)
        N = max(1, len(pairs))
        self.idf = np.log((N + 1.0) / (np.array([df[t] for t in top], dtype=np.float32) + 1.0)) + 1.0
        # Sparse positive point-wise association matrix in compressed low-rank SVD form
        qx = np.zeros((len(pairs), V), dtype=np.float32)
        ay = np.zeros((len(pairs), V), dtype=np.float32)
        for row_i, (q, ans) in enumerate(pairs):
            for tok in self._tokens(q):
                idx = self.vocab.get(tok)
                if idx is not None:
                    qx[row_i, idx] += self.idf[idx]
            for tok in self._tokens(ans):
                idx = self.vocab.get(tok)
                if idx is not None:
                    ay[row_i, idx] += self.idf[idx]
        qn = np.maximum(np.linalg.norm(qx, axis=1, keepdims=True), 1e-8)
        an = np.maximum(np.linalg.norm(ay, axis=1, keepdims=True), 1e-8)
        qx /= qn
        ay /= an
        # Ridge-shrunk association operator M = (Q^T A) / N + I
        self.assoc = (qx.T @ ay) / float(N) + 0.05 * np.eye(V, dtype=np.float32)

    def _vec(self, text: str) -> np.ndarray:
        assert self.idf is not None
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for tok in self._tokens(text):
            idx = self.vocab.get(tok)
            if idx is not None:
                v[idx] += self.idf[idx]
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            v /= norm
        return v

    def score_choices(self, prompt: str, choices: list[str]) -> list[float]:
        assert self.assoc is not None
        qv = self._vec(prompt) @ self.assoc
        return [float(qv @ self._vec(c)) for c in choices]

    def predict(self, prompt: str, choices: list[str]) -> int:
        sc = self.score_choices(prompt, choices)
        return int(np.argmax(sc))


def evaluate_lexical_suite(
    items: list[dict[str, Any]],
    predictors: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate multiple predictors on a WordNet MC dataset stratified by overlap."""
    results: dict[str, Any] = {}
    for name, fn in predictors.items():
        correct_all = []
        strata: dict[str, list[int]] = {"zero_overlap": [], "low_overlap": [], "high_overlap": []}
        for it in items:
            q = it["prompt"]
            choices = it["choices"]
            gold = int(it["label"])
            pred = int(fn(q, choices))
            ok = int(pred == gold)
            correct_all.append(ok)
            st = surface_overlap_stratum(q, choices[gold])
            strata[st].append(ok)
        results[name] = {
            "n": len(correct_all),
            "accuracy": float(np.mean(correct_all)) if correct_all else 0.0,
            "by_overlap_stratum": {
                k: {
                    "n": len(v),
                    "accuracy": float(np.mean(v)) if v else None,
                }
                for k, v in strata.items()
            },
        }
    return results
