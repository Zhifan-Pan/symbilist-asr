"""Partition policies over 2n+1 anchor projection cells.

Every partition strictly covers [0, 2n+1) without gaps or overlaps, guaranteeing
that every original list member is exactly reconstructible (H_whole subseteq H_part).
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from .align import flatten_cells, lev_dist


def validate_partition(bundle: dict, ranges: list[tuple[int, int]]) -> None:
    n_cells = len(bundle["cells"])
    assert ranges and ranges[0][0] == 0 and ranges[-1][1] == n_cells
    for k, (lo, hi) in enumerate(ranges):
        assert lo < hi
        if k + 1 < len(ranges):
            assert hi == ranges[k + 1][0]
    for h, z in bundle["proj"].items():
        rebuilt = " ".join(w for lo, hi in ranges for w in flatten_cells(z[lo:hi]))
        assert rebuilt == h, f"Reconstruction failed: {rebuilt!r} != {h!r}"


def agreement_partition(bundle: dict) -> list[tuple[int, int]]:
    """Original strict unanimous agreement partition (A)."""
    cells = bundle["cells"]
    proj_vals = list(bundle["proj"].values())
    ranges: list[tuple[int, int]] = []
    lo = 0
    for i, cell in enumerate(cells):
        if i % 2 == 1 and all(z[i] == cell for z in proj_vals):
            if i > lo:
                ranges.append((lo, i))
            ranges.append((i, i + 1))
            lo = i + 1
    if lo < len(cells):
        ranges.append((lo, len(cells)))
    return ranges


def soft_agreement_partition(
    bundle: dict,
    tau: float = 0.90,
    mode: str = "min_source",
) -> list[tuple[int, int]]:
    """Probability-weighted consensus boundary partition (Direction A2).

    Places block boundaries around anchor word cell i (odd index) whenever
    consensus mass >= tau, while STILL retaining all observed phrases in (i, i+1)
    if a rare tail hypothesis disagreed. Strictly guarantees H_whole subseteq H_tau,
    and reduces identically to strict agreement when tau = 1.0 (with positive masses).

    Modes:
      - 'min_source': min(P_1(cell_i == anchor_i), P_2(cell_i == anchor_i)) >= tau
      - 'mean_source': 0.5 * (P_1 + P_2) >= tau
      - 'greedy_agree': both greedy hypotheses agree on anchor_i (equivalent to anchor-donor greedy consensus)
    """
    cells = bundle["cells"]
    proj = bundle["proj"]
    p1 = bundle["p1"]
    p2 = bundle["p2"]
    g1 = bundle["g1"]
    g2 = bundle["g2"]

    ranges: list[tuple[int, int]] = []
    lo = 0
    for i, cell in enumerate(cells):
        if i % 2 == 1:
            is_anchor_cut = False
            if mode == "greedy_agree":
                is_anchor_cut = (proj[g1][i] == cell) and (proj[g2][i] == cell)
            else:
                m1 = sum(w for h, w in p1.items() if proj[h][i] == cell)
                m2 = sum(w for h, w in p2.items() if proj[h][i] == cell)
                score = min(m1, m2) if mode == "min_source" else 0.5 * (m1 + m2)
                if tau >= 1.0:
                    is_anchor_cut = all(z[i] == cell for z in proj.values())
                else:
                    is_anchor_cut = score >= tau - 1e-12
            if is_anchor_cut:
                if i > lo:
                    ranges.append((lo, i))
                ranges.append((i, i + 1))
                lo = i + 1
    if lo < len(cells):
        ranges.append((lo, len(cells)))
    return ranges


def whole_partition(bundle: dict) -> list[tuple[int, int]]:
    return [(0, len(bundle["cells"]))]


def fixed_partition(bundle: dict, block_len: int = 3) -> list[tuple[int, int]]:
    n = len(bundle["cells"])
    return [(i, min(n, i + block_len)) for i in range(0, n, block_len)]


def random_length_matched_partition(bundle: dict, uid: str, seed: int) -> list[tuple[int, int]]:
    """Original Q control: permutes all agreement block lengths (including invariant 1-cells)."""
    a = agreement_partition(bundle)
    sizes = [hi - lo for lo, hi in a]
    key = f"random_length_matched|{seed}|{uid}".encode("utf-8")
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest(), "big")))
    rng.shuffle(sizes)
    ends = np.cumsum([0, *sizes]).tolist()
    return list(zip(ends, ends[1:]))


def random_varcount_matched_partition(bundle: dict, uid: str, seed: int) -> list[tuple[int, int]]:
    """Decision-count-matched random partition (Q_var): isolates pure boundary position from block count.

    Counts the number K of variable blocks in A for this utterance, then places exactly
    K-1 random cut points among cells [1, n_cells-1] so the partition has at most K
    contiguous blocks (closely matching variable decision count without cutting at unanimous words).
    """
    a = agreement_partition(bundle)
    proj_vals = list(bundle["proj"].values())
    k_var = sum(
        1 for lo, hi in a if len({flatten_cells(z[lo:hi]) for z in proj_vals}) > 1
    )
    n = len(bundle["cells"])
    if k_var <= 1 or n <= 1:
        return [(0, n)]
    k_cuts = min(k_var - 1, n - 1)
    key = f"random_varcount_matched|{seed}|{uid}".encode("utf-8")
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest(), "big")))
    cuts = sorted(rng.choice(np.arange(1, n), size=k_cuts, replace=False).tolist())
    pts = [0, *cuts, n]
    return list(zip(pts[:-1], pts[1:]))


def shifted_agreement_partition(bundle: dict, uid: str, seed: int, shift: int = 2) -> list[tuple[int, int]]:
    """Boundary-shift control (Q_shift): shifts every unanimous anchor cut by +/- shift cells.

    Preserves the exact topology and number of cut points of A while moving boundaries off
    the unanimous anchor words.
    """
    a = agreement_partition(bundle)
    n = len(bundle["cells"])
    internal_cuts = sorted({lo for lo, _ in a if 0 < lo < n})
    if not internal_cuts:
        return [(0, n)]
    key = f"shifted_agreement|{shift}|{seed}|{uid}".encode("utf-8")
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest(), "big")))
    new_cuts = set()
    for c in internal_cuts:
        delta = int(rng.choice([-shift, shift]))
        nc = min(max(1, c + delta), n - 1)
        new_cuts.add(nc)
    pts = [0, *sorted(new_cuts), n]
    return list(zip(pts[:-1], pts[1:]))


def _cell_consensus_masses(bundle: dict) -> dict[int, tuple[float, float]]:
    """Return {odd_word_cell_idx: (m1, m2)} consensus mass matching each anchor word cell."""
    cells = bundle["cells"]
    proj = bundle["proj"]
    p1 = bundle["p1"]
    p2 = bundle["p2"]
    return {
        i: (
            sum(w for h, w in p1.items() if proj[h][i] == cells[i]),
            sum(w for h, w in p2.items() if proj[h][i] == cells[i]),
        )
        for i in range(1, len(cells), 2)
    }


def is_whitespace_split_hazard(bundle: dict, cell_i: int, min_mass: float = 0.05) -> bool:
    """Detect whether cutting at odd word cell_i would split a space/compound merge-split pair."""
    cells = bundle["cells"]
    proj = bundle["proj"]
    p1, p2 = bundle["p1"], bundle["p2"]
    n = len(cells)
    c_i = cells[cell_i]
    for h, z in proj.items():
        if max(p1.get(h, 0.0), p2.get(h, 0.0)) < min_mass:
            continue
        if (
            z[cell_i] == c_i
            and (cell_i - 1 < 0 or z[cell_i - 1] == ())
            and (cell_i + 1 >= n or z[cell_i + 1] == ())
        ):
            continue
        for a, b in ((max(0, cell_i - 2), min(n, cell_i + 2)), (max(0, cell_i - 1), min(n, cell_i + 3))):
            anc_toks = flatten_cells(cells[a:b])
            hyp_toks = flatten_cells(z[a:b])
            if anc_toks != hyp_toks:
                anc_chr = "".join(anc_toks)
                hyp_chr = "".join(hyp_toks)
                if anc_chr and hyp_chr:
                    if anc_chr == hyp_chr:
                        return True
                    if abs(len(anc_toks) - len(hyp_toks)) >= 1 and lev_dist(anc_chr, hyp_chr) <= 1 and len(anc_chr) >= 4:
                        return True
    return False


def adaptive_agreement_partition(
    bundle: dict,
    tau: float = 0.50,
    l_max: int = 5,
    tau_sub: float = 0.10,
    morph_safe: bool = True,
) -> list[tuple[int, int]]:
    """Adaptive confidence-weighted agreement partition with morph-safe long-block refinement.

    1. Primary cuts at odd anchor word cells with geometric consensus sqrt(m1*m2) >= tau
       (excluding whitespace/compound split-merge hazards when morph_safe=True).
    2. Recursive refinement of any remaining span with (hi - lo) > l_max at the highest-consensus
       non-hazard internal word cell (>= tau_sub), falling back to the nearest non-hazard internal cut.
    Strictly preserves H_whole subseteq H_adapt.
    """
    cells = bundle["cells"]
    n = len(cells)
    masses = _cell_consensus_masses(bundle)

    def cell_score(i: int) -> float:
        m1, m2 = masses[i]
        return math.sqrt(max(0.0, m1 * m2)) + 0.05 * 0.5 * (m1 + m2)

    primary, lo = [], 0
    for i in range(1, n, 2):
        m1, m2 = masses[i]
        if math.sqrt(max(0.0, m1 * m2)) >= tau - 1e-12:
            if morph_safe and is_whitespace_split_hazard(bundle, i):
                continue
            if i > lo:
                primary.append((lo, i))
            primary.append((i, i + 1))
            lo = i + 1
    if lo < n:
        primary.append((lo, n))

    def refine(a: int, b: int) -> list[tuple[int, int]]:
        if b - a <= l_max:
            return [(a, b)]
        mid = 0.5 * (a + b)
        cands = []
        for i in range(a, b):
            if i % 2 == 1 and not (i == a and i + 1 == b):
                if morph_safe and is_whitespace_split_hazard(bundle, i):
                    continue
                sc = cell_score(i)
                if sc >= tau_sub - 1e-12:
                    cands.append((sc - 0.02 * abs(i - mid) / max(1.0, b - a), i))
        if cands:
            _, best_i = max(cands)
            out = []
            if best_i > a:
                out.extend(refine(a, best_i))
            out.append((best_i, best_i + 1))
            if best_i + 1 < b:
                out.extend(refine(best_i + 1, b))
            return out
        best_cut, best_key = None, (-1e9, -1e9)
        for cut in range(a + 1, b):
            if morph_safe and any(
                0 <= ci < n and ci % 2 == 1 and is_whitespace_split_hazard(bundle, ci)
                for ci in (cut - 1, cut)
            ):
                continue
            sc = cell_score(cut) if cut % 2 == 1 else 0.5 * sum(masses.get(cut - 1, (0.0, 0.0)))
            key = (-abs(cut - mid), sc)
            if key > best_key:
                best_key, best_cut = key, cut
        if best_cut is not None:
            return refine(a, best_cut) + refine(best_cut, b)
        return [(a, b)]

    final: list[tuple[int, int]] = []
    for a, b in primary:
        final.extend(refine(a, b))
    return final


def reliability_soft_partition(
    bundle: dict,
    w1: float = 0.5,
    w2: float = 0.5,
    tau: float = 0.65,
    morph_safe: bool = True,
) -> list[tuple[int, int]]:
    """Source-reliability-weighted soft agreement partition for balanced or asymmetric pairs.

    Blends weighted geometric consensus (when balanced, b=2*min(w1,w2) -> 1) with weighted
    arithmetic consensus (when skewed, b -> 0) so a collapsed source cannot shatter a strong
    source's anchors. Strictly guarantees H_whole subseteq H_rel.
    """
    cells = bundle["cells"]
    n = len(cells)
    masses = _cell_consensus_masses(bundle)
    balance = 2.0 * min(w1, w2)
    ranges, lo = [], 0
    for i in range(1, n, 2):
        m1, m2 = masses[i]
        s_arith = w1 * m1 + w2 * m2
        s_geom = (max(0.0, m1) ** w1) * (max(0.0, m2) ** w2) if (m1 > 0 and m2 > 0) else 0.0
        score = balance * s_geom + (1.0 - balance) * s_arith
        if score >= tau - 1e-12:
            if morph_safe and is_whitespace_split_hazard(bundle, i):
                continue
            if i > lo:
                ranges.append((lo, i))
            ranges.append((i, i + 1))
            lo = i + 1
    if lo < n:
        ranges.append((lo, n))
    return ranges
