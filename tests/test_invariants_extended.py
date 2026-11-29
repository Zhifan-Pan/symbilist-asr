"""Extended invariant unit tests: anti-symmetry, 3-way quorum containment, zero-OOV closure, CRC monotonicity."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agree_phrase_asr.align import (
    build_projection_bundle,
    flatten_cells,
    make_projector,
    splice_cells,
)
from agree_phrase_asr.features import build_phrase_graph
from agree_phrase_asr.lm import CharNgramLM, WordBigramLM
from agree_phrase_asr.partition import agreement_partition, validate_partition
from agree_phrase_asr.risk import antisymmetric_delta, crc_calibrate_lambda, eval_deferral_metrics


def test_antisymmetric_delta_exact_negation():
    rng = np.random.default_rng(42)
    w = rng.normal(size=30)
    b = 0.37

    def arbitrary_biased_model(X: np.ndarray) -> np.ndarray:
        return X @ w + b + 0.1 * np.sin(X[:, 0])

    for _ in range(25):
        fa = rng.normal(size=15)
        fb = rng.normal(size=15)
        gab = antisymmetric_delta(arbitrary_biased_model, fa, fb)
        gba = antisymmetric_delta(arbitrary_biased_model, fb, fa)
        gaa = antisymmetric_delta(arbitrary_biased_model, fa, fa)
        assert np.isclose(gab, -gba, atol=1e-12)
        assert np.isclose(gaa, 0.0, atol=1e-12)


def test_zero_oov_vocab_closure_in_H_agree():
    r1 = {
        "hypotheses": ["alpha beta gamma delta", "alpha beta gamma epsilon"],
        "greedy_index": 0,
        "exact_ctc_logprobs": [-0.5, -1.2],
    }
    r2 = {
        "hypotheses": ["zeta beta gamma delta", "alpha beta omega delta"],
        "greedy_index": 0,
        "exact_ctc_logprobs": [-0.6, -1.5],
    }
    b = build_projection_bundle(r1, r2, anchor_idx=0)
    part = agreement_partition(b)
    validate_partition(b, part)
    c4 = CharNgramLM(order=4).fit(r1["hypotheses"] + r2["hypotheses"])
    w2 = WordBigramLM().fit(r1["hypotheses"] + r2["hypotheses"])
    cells, blocks = build_phrase_graph(b, part, c4.score, w2, add_block_context_feats=True)

    input_vocab = {w for h in b["texts"] for w in h.split()}
    # Enumerate every path in H_agree and assert Vocab(path) subseteq Vocab(H_whole)
    from itertools import product

    alt_lists = [[(bl["lo"], bl["hi"], a) for a in bl["alts"]] for bl in blocks]
    all_paths = [splice_cells(cells, list(comb)) for comb in product(*alt_lists)]
    for path in all_paths:
        assert set(path.split()).issubset(input_vocab)
    # Full containment: every input sentence appears in H_agree
    for h in b["texts"]:
        assert h in all_paths


def test_three_source_majority_selectable_preserves_full_containment():
    """Verify q=2 majority-selectable boundaries retain 100% H_whole containment even when source 3 dissents."""
    proj = make_projector()
    anchor = "the quick brown fox"
    hyps_s1 = ["the quick brown fox", "the quick brown dog"]
    hyps_s2 = ["a quick brown fox", "the quick brown fox"]
    # Source 3 dissents on agreed word 'quick' -> writes 'fast'
    hyps_s3 = ["the fast brown fox", "the fast brown cat"]
    all_hyps = list(dict.fromkeys(hyps_s1 + hyps_s2 + hyps_s3))
    cells = proj(anchor, anchor)
    projs = {h: proj(anchor, h) for h in all_hyps}

    # Quorum q=2: a word cell 2i-1 is a boundary if >=2 sources unanimously project w_i there
    sources = [hyps_s1, hyps_s2, hyps_s3]
    boundaries = set()
    for idx in range(1, len(cells), 2):
        votes = sum(1 for src in sources if all(projs[h][idx] == cells[idx] for h in src))
        if votes >= 2:
            boundaries.add(idx)
    assert 3 in boundaries  # 'quick' agreed by s1 & s2, dissented by s3

    # Build majority-selectable partition (boundaries are singleton intervals (i, i+1), dissenting tokens kept!)
    ranges, lo = [], 0
    for idx in range(len(cells)):
        if idx in boundaries:
            if idx > lo:
                ranges.append((lo, idx))
            ranges.append((idx, idx + 1))
            lo = idx + 1
    if lo < len(cells):
        ranges.append((lo, len(cells)))

    # Selectable: EVERY input hypothesis (including dissenting s3) is losslessly reconstructed
    for h in all_hyps:
        rebuilt = " ".join(w for a, b in ranges for w in flatten_cells(projs[h][a:b]))
        assert rebuilt == h
    # Check that boundary cell 3 indeed has dissenting token ('fast',) selectable alongside ('quick',)
    b3_alts = {flatten_cells(projs[h][3:4]) for h in all_hyps}
    assert ("quick",) in b3_alts and ("fast",) in b3_alts


def test_crc_threshold_monotonicity_and_finite_sample_guarantee():
    rng = np.random.default_rng(17)
    n = 200
    uids = [f"u{i}" for i in range(n)]
    meta, whole, phrase, margins = {}, {}, {}, {}
    for i, u in enumerate(uids):
        meta[u] = {"reference": "a b c d"}
        whole[u] = "a b c x"  # 1 error
        m = float(rng.uniform(0.0, 5.0))
        margins[u] = m
        # Higher margin -> more likely repair; low margin -> higher harm chance
        if m < 1.5 and rng.random() < 0.45:
            phrase[u] = "a b y z"  # 2 errors (harm)
        elif m >= 1.5 and rng.random() < 0.70:
            phrase[u] = "a b c d"  # 0 errors (repair)
        else:
            phrase[u] = whole[u]

    grid = np.concatenate([[0.0], np.linspace(0.05, 5.0, 100), [1e6]])
    alphas = [0.02, 0.04, 0.06, 0.08, 0.12]
    lams = [crc_calibrate_lambda(uids, phrase, whole, margins, meta, a, grid) for a in alphas]
    # Monotonicity: larger alpha -> smaller or equal threshold lambda
    for a1, a2 in zip(lams, lams[1:]):
        assert a1 >= a2 - 1e-12

    # Finite-sample calibration inequality strictly satisfied at every alpha
    for a, lam in zip(alphas, lams):
        pr = {u: (phrase[u] if margins[u] >= lam else whole[u]) for u in uids}
        m = eval_deferral_metrics(uids, pr, whole, meta)
        assert (1.0 + m["n_harm"]) / (n + 1.0) <= a + 1e-12


def test_speaker_disjoint_folds_have_zero_overlap():
    from hashlib import sha256

    spk_by_uid = {f"u{i}": f"spk_{i % 25}" for i in range(100)}
    by_spk = defaultdict(list)
    for u, s in spk_by_uid.items():
        by_spk[s].append(u)
    spks = sorted(by_spk.keys(), key=lambda s: (-len(by_spk[s]), sha256(s.encode()).hexdigest()))
    fold_sizes = [0] * 5
    fold_of = {}
    for s in spks:
        f_min = int(np.argmin(fold_sizes))
        for u in by_spk[s]:
            fold_of[u] = f_min
        fold_sizes[f_min] += len(by_spk[s])

    for f in range(5):
        tr_spks = {spk_by_uid[u] for u in spk_by_uid if fold_of[u] != f}
        ev_spks = {spk_by_uid[u] for u in spk_by_uid if fold_of[u] == f}
        assert len(tr_spks & ev_spks) == 0
