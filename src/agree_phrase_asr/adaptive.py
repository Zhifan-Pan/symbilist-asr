"""Adaptive SYMBILIST: model and inference functions used for the primary and CV26 comparisons.

Inputs are caller-supplied scored lists, block graphs, language models and fitted parameters.
The paper fixes the constants below; experimental defaults in the individual helpers are retained.
"""
from __future__ import annotations
import math
import re
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from .align import flatten_cells, lev_dist, splice_cells
from .eval import edit_counts
from .features import build_phrase_graph, nonspace_len
from .partition import agreement_partition, fixed_partition, soft_agreement_partition

PAPER_PARTITION = "adapt_geom0.50_L5_tsub0.10_msafe_midfb"
PAPER_ALPHA_C = 2.0
PAPER_ALPHA_SYM = 1.5
PAPER_ENSEMBLE_SIZE = 3
PAPER_EPOCHS = 40


class ListwiseBlockNet(nn.Module):
    def __init__(self, d_in: int, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def symmetric_sentence_feats(h: str, b0: dict, char_lm, word_lm) -> np.ndarray:
    hw = h.split()
    hc = "".join(hw)
    c4_raw = float(char_lm(h))
    c4_per = c4_raw / (len(h) + 1)
    w2 = np.asarray(word_lm.scores(h), dtype=np.float64)
    g1w, g2w = b0["g1"].split(), b0["g2"].split()
    g1c, g2c = "".join(g1w), "".join(g2w)
    A_sym = max(1.0, 0.5 * (len(g1w) + len(g2w)))
    C_sym = max(1.0, 0.5 * (len(g1c) + len(g2c)))
    r1w = sum(wt * lev_dist(hw, k.split()) for k, wt in b0["p1"].items()) / A_sym
    r2w = sum(wt * lev_dist(hw, k.split()) for k, wt in b0["p2"].items()) / A_sym
    r1c = sum(wt * lev_dist(hc, "".join(k.split())) for k, wt in b0["p1"].items()) / C_sym
    r2c = sum(wt * lev_dist(hc, "".join(k.split())) for k, wt in b0["p2"].items()) / C_sym
    return np.array([
        c4_per, c4_raw / (C_sym + 1.0),
        w2[0], w2[1], w2[2],
        r1w, r2w, 0.5 * (r1w + r2w),
        r1c, r2c, 0.5 * (r1c + r2c),
        float(len(hw)) / A_sym, float(len(hc)) / C_sym,
        float(h in b0["p1"]), float(h in b0["p2"]),
    ], dtype=np.float64)


def precompute_block_errors(graphs, meta, train_uids):
    """Precompute exact [word_E, char_E] matrix per block ONCE for train_uids."""
    for u in train_uids:
        ref = meta[u]["reference"]
        for bl in graphs[u][1]:
            bl["err_wc"] = np.array(
                [[edit_counts(ref, h)[0]["E"], edit_counts(ref, h)[1]["E"]] for h in bl["full"]],
                dtype=np.float64,
            )


def fit_listwise_ens_fast(train_uids, graphs, meta, col_indices=None, alpha_c=0.5, seed=1701, n_ens=3, epochs=35):
    per_lang = defaultdict(list)
    active = defaultdict(int)
    for u in train_uids:
        rw = meta[u]["reference"].split()
        per_lang[meta[u]["language"]].append([len(rw), len("".join(rw))])
        if graphs[u][1]:
            active[meta[u]["language"]] += 1
    scale = {l: np.mean(v, axis=0) for l, v in per_lang.items()}
    all_rows, block_recs = [], []
    for u in train_uids:
        _, blocks = graphs[u]
        if not blocks:
            continue
        lang = meta[u]["language"]
        sc = scale[lang]
        wt = 1.0 / (active[lang] * len(blocks))
        for bl in blocks:
            xa = bl["X_all"] if col_indices is None else bl["X_all"][:, col_indices]
            errs = bl["err_wc"] / sc
            ce = errs[:, 0] + alpha_c * errs[:, 1]
            ce = ce - ce.min()
            all_rows.append(xa)
            block_recs.append((xa, ce, wt))
    scaler = StandardScaler().fit(np.vstack(all_rows))
    w_sum = sum(r[2] for r in block_recs)
    max_m = max(len(r[0]) for r in block_recs)
    B, D = len(block_recs), block_recs[0][0].shape[1]
    X_pad = np.zeros((B, max_m, D), dtype=np.float32)
    Y_pad = np.zeros((B, max_m), dtype=np.float32)
    M_pad = np.zeros((B, max_m), dtype=np.bool_)
    W_arr = np.zeros(B, dtype=np.float32)
    for i, (xa, ye, wt) in enumerate(block_recs):
        m = len(xa)
        X_pad[i, :m] = scaler.transform(xa).astype(np.float32)
        Y_pad[i, :m] = ye.astype(np.float32)
        M_pad[i, :m] = True
        W_arr[i] = float(wt * B / w_sum)
    Xt, Yt, Mt, Wt = torch.from_numpy(X_pad), torch.from_numpy(Y_pad), torch.from_numpy(M_pad), torch.from_numpy(W_arr)
    models = []
    for ei in range(n_ens):
        torch.manual_seed(seed + ei * 17)
        np.random.seed(seed + ei * 17)
        mod = ListwiseBlockNet(D, hidden=48)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=2e-2)
        mod.train()
        for _ in range(epochs):
            perm = torch.randperm(B)
            for s in range(0, B, 512):
                idx = perm[s : s + 512]
                logits = mod(Xt[idx]).masked_fill(~Mt[idx], -1e9)
                probs = torch.softmax(logits, dim=-1)
                loss = ((probs * Yt[idx]).sum(dim=-1) * Wt[idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        mod.eval()
        models.append(mod)
    return models, scaler


def _cell_consensus_masses(bundle: dict) -> dict[int, tuple[float, float]]:
    """Return {odd_cell_idx: (m1, m2)} probability mass matching anchor word cell."""
    cells = bundle["cells"]
    proj = bundle["proj"]
    p1 = bundle["p1"]
    p2 = bundle["p2"]
    out = {}
    for i in range(1, len(cells), 2):
        c = cells[i]
        m1 = sum(w for h, w in p1.items() if proj[h][i] == c)
        m2 = sum(w for h, w in p2.items() if proj[h][i] == c)
        out[i] = (m1, m2)
    return out


def _is_whitespace_split_hazard(bundle: dict, cell_i: int, min_mass: float = 0.05) -> bool:
    """Detect whether cutting around odd word cell_i would bisect a space/compound split-merge.

    A split-merge hazard exists if a hypothesis with combined mass >= min_mass disagrees on cell_i
    (or deletes it / inserts into adjacent gaps i-1 or i+1) WHILE matching the anchor's concatenated
    non-space characters across the local 2-word neighborhood [i-2, i+3).
    """
    cells = bundle["cells"]
    proj = bundle["proj"]
    p1, p2 = bundle["p1"], bundle["p2"]
    n = len(cells)
    c_i = cells[cell_i]

    for h, z in proj.items():
        mass = max(p1.get(h, 0.0), p2.get(h, 0.0))
        if mass < min_mass:
            continue
        # Check if hypothesis h disagrees on cell_i OR has non-empty adjacent gap
        if z[cell_i] == c_i and (cell_i - 1 < 0 or z[cell_i - 1] == ()) and (cell_i + 1 >= n or z[cell_i + 1] == ()):
            continue
        # Check local left neighborhood [max(0, i-2), min(n, i+2)) and right [max(0, i-1), min(n, i+3))
        for a, b in ((max(0, cell_i - 2), min(n, cell_i + 2)), (max(0, cell_i - 1), min(n, cell_i + 3))):
            anc_toks = flatten_cells(cells[a:b])
            hyp_toks = flatten_cells(z[a:b])
            if anc_toks != hyp_toks:
                anc_chr = "".join(anc_toks)
                hyp_chr = "".join(hyp_toks)
                if anc_chr and hyp_chr:
                    # Pure space split/merge or tiny 1-char morphological fusion across boundary
                    if anc_chr == hyp_chr:
                        return True
                    # Also flag if char distance is much smaller than word-boundary shift (compound word)
                    if abs(len(anc_toks) - len(hyp_toks)) >= 1 and lev_dist(anc_chr, hyp_chr) <= 1 and len(anc_chr) >= 4:
                        return True
    return False


def make_partition(bundle: dict, spec: str) -> list[tuple[int, int]]:
    """Dispatch partition policy by spec string. Strictly guarantees H_whole subseteq H_part."""
    cells = bundle["cells"]
    n = len(cells)
    if spec == "strict_tau1.0":
        return agreement_partition(bundle)
    if spec == "fixed_L3":
        return fixed_partition(bundle, 3)
    if spec == "fixed_L5":
        return fixed_partition(bundle, 5)
    if spec.startswith("soft_min_"):
        tau = float(spec.split("_")[-1])
        return soft_agreement_partition(bundle, tau=tau, mode="min_source")
    if spec.startswith("soft_mean_"):
        tau = float(spec.split("_")[-1])
        return soft_agreement_partition(bundle, tau=tau, mode="mean_source")
    if spec == "greedy_agree":
        return soft_agreement_partition(bundle, tau=0.0, mode="greedy_agree")

    # Geometric mean: sqrt(m1 * m2) >= tau (strictly zero if either source has 0 mass!)
    if spec.startswith("soft_geom_"):
        parts = spec.split("_")
        morph_safe = "msafe" in parts
        tau = float(parts[-1])
        masses = _cell_consensus_masses(bundle)
        ranges, lo = [], 0
        for i in range(1, n, 2):
            m1, m2 = masses[i]
            score = math.sqrt(max(0.0, m1 * m2))
            if score >= tau - 1e-12:
                if morph_safe and _is_whitespace_split_hazard(bundle, i):
                    continue
                if i > lo:
                    ranges.append((lo, i))
                ranges.append((i, i + 1))
                lo = i + 1
        if lo < n:
            ranges.append((lo, n))
        return ranges

    # Adaptive Hierarchical Confidence-Capped Agreement:
    # Step 1: Primary cuts at consensus >= tau (geom or min or greedy_agree), optionally morph-safe.
    # Step 2: Any remaining block with (hi - lo) > L_max is recursively split at the internal odd word cell
    #         maximizing confidence score (optionally requiring score >= tau_sub and morph-safe, or fallback midpoint).
    if spec.startswith("adapt_"):
        # Format: adapt_<base>_L<Lmax>_tsub<tsub>[_msafe][_midfallback]
        toks = spec.split("_")
        base_mode = toks[1]  # strict | greedy | geom0.75 | geom0.60 | min0.70 | min0.50
        l_max = int([t for t in toks if t.startswith("L")][0][1:])
        t_sub = float([t for t in toks if t.startswith("tsub")][0][4:])
        morph_safe = "msafe" in toks
        mid_fallback = "midfb" in toks

        masses = _cell_consensus_masses(bundle)
        proj = bundle["proj"]
        g1, g2 = bundle["g1"], bundle["g2"]

        def cell_score(i: int) -> float:
            m1, m2 = masses[i]
            # Weighted geometric + tiny mean tie-breaker so nonzero one-sided mass is ordered cleanly
            return math.sqrt(max(0.0, m1 * m2)) + 0.05 * 0.5 * (m1 + m2)

        def is_primary_cut(i: int) -> bool:
            m1, m2 = masses[i]
            if base_mode == "strict":
                ok = all(z[i] == cells[i] for z in proj.values())
            elif base_mode == "greedy":
                ok = (proj[g1][i] == cells[i]) and (proj[g2][i] == cells[i])
            elif base_mode.startswith("geom"):
                ok = math.sqrt(max(0.0, m1 * m2)) >= float(base_mode[4:]) - 1e-12
            elif base_mode.startswith("min"):
                ok = min(m1, m2) >= float(base_mode[3:]) - 1e-12
            elif base_mode.startswith("mean"):
                ok = 0.5 * (m1 + m2) >= float(base_mode[4:]) - 1e-12
            else:
                raise ValueError(base_mode)
            if ok and morph_safe and _is_whitespace_split_hazard(bundle, i):
                return False
            return ok

        # Primary cuts
        primary_ranges, lo = [], 0
        for i in range(1, n, 2):
            if is_primary_cut(i):
                if i > lo:
                    primary_ranges.append((lo, i))
                primary_ranges.append((i, i + 1))
                lo = i + 1
        if lo < n:
            primary_ranges.append((lo, n))

        # Recursive long-block refinement
        def refine(a: int, b: int) -> list[tuple[int, int]]:
            if b - a <= l_max:
                return [(a, b)]
            # Candidate internal odd word cells strictly inside (a, b) such that splitting produces non-empty left & right
            mid = 0.5 * (a + b)
            cands = []
            for i in range(a, b):
                if i % 2 == 1 and (i > a or i + 1 < b):
                    # Avoid trivial 0-progress split where [a,b) is just (i, i+1)
                    if i == a and i + 1 == b:
                        continue
                    if morph_safe and _is_whitespace_split_hazard(bundle, i):
                        continue
                    sc = cell_score(i)
                    if sc >= t_sub - 1e-12:
                        # Prefer high consensus, tie-break toward center to balance sub-blocks
                        dist_pen = 0.02 * abs(i - mid) / max(1.0, b - a)
                        cands.append((sc - dist_pen, i))
            if cands:
                _, best_i = max(cands)
                out = []
                if best_i > a:
                    out.extend(refine(a, best_i))
                out.append((best_i, best_i + 1))
                if best_i + 1 < b:
                    out.extend(refine(best_i + 1, b))
                return out
            if mid_fallback:
                # Split at best non-hazard internal boundary near midpoint (even or odd, preferring odd)
                best_cut = None
                best_key = (-1e9, -1e9)
                for cut in range(a + 1, b):
                    # Check if cut sits right next to a split hazard
                    haz = False
                    if morph_safe:
                        for check_i in (cut - 1, cut):
                            if 0 <= check_i < n and check_i % 2 == 1 and _is_whitespace_split_hazard(bundle, check_i):
                                haz = True
                    if haz:
                        continue
                    sc = cell_score(cut) if cut % 2 == 1 else (0.5 * (masses.get(cut - 1, (0, 0))[0] + masses.get(cut - 1, (0, 0))[1]))
                    key = (-abs(cut - mid), sc)
                    if key > best_key:
                        best_key = key
                        best_cut = cut
                if best_cut is not None:
                    return refine(a, best_cut) + refine(best_cut, b)
            return [(a, b)]

        final_ranges = []
        for a, b in primary_ranges:
            final_ranges.extend(refine(a, b))
        return final_ranges

    raise ValueError(f"Unknown spec: {spec}")


def predict_listwise_detailed(graphs, bundles, uids, models, scaler):
    """Return phrase pred, whole pred, margin, and per-block learned neural posteriors."""
    out_phrase, out_whole, margins, details = {}, {}, {}, {}
    with torch.no_grad():
        for u in uids:
            cells, blocks = graphs[u]
            pool = bundles[u]["texts"]
            proj = bundles[u]["proj"]
            if not blocks:
                out_phrase[u] = bundles[u]["base"]
                out_whole[u] = bundles[u]["base"]
                margins[u] = 0.0
                details[u] = {"blocks": [], "path_logp": 0.0, "mean_ent": 0.0, "min_gap": 1.0}
                continue
            acts = []
            phrase_logp = 0.0
            whole_logp = np.zeros(len(pool), dtype=np.float64)
            bl_post = []
            ents = []
            gaps = []
            for bl in blocks:
                x = torch.from_numpy(scaler.transform(bl["X_all"]).astype(np.float32))
                probs = np.mean([torch.softmax(m(x), dim=-1).numpy() for m in models], axis=0)
                probs = np.clip(probs, 1e-12, 1.0)
                probs = probs / probs.sum()
                logp = np.log(probs)
                j = int(np.argmax(probs))
                acts.append((bl["lo"], bl["hi"], bl["alts"][j]))
                phrase_logp += float(logp[j])
                s_p = np.sort(probs)[::-1]
                gaps.append(float(s_p[0] - (s_p[1] if len(s_p) > 1 else 0.0)))
                ent = float(-(probs * logp).sum()) / max(math.log(len(probs)), 1e-9)
                ents.append(ent)
                bl_post.append((bl["lo"], bl["hi"], bl["alts"], probs))
                for pi, h in enumerate(pool):
                    whole_logp[pi] += float(logp[bl["alts"].index(flatten_cells(proj[h][bl["lo"]:bl["hi"]]))])
            h_p = splice_cells(cells, acts)
            best_w = int(np.argmax(whole_logp))
            h_w = pool[best_w]
            out_phrase[u] = h_p
            out_whole[u] = h_w
            margins[u] = max(0.0, float(phrase_logp - whole_logp[best_w])) if h_p != h_w else 0.0
            details[u] = {
                "blocks": bl_post,
                "path_logp": float(phrase_logp),
                "mean_ent": float(np.mean(ents)),
                "min_gap": float(np.min(gaps)),
            }
    return out_phrase, out_whole, margins, details


def score_hyp_under_view(h: str, bundle_d: dict, detail_d: dict, proj_fn) -> tuple[float, float, float, float]:
    """Score ANY hypothesis h under View d's learned Pass-1 neural block posteriors.

    Returns (neural_exp_wer, neural_exp_cer, mean_logp_soft, mean_match_prob).
    Strictly well-defined even for novel cross-view phrases not in View d's block list!
    """
    bl_post = detail_d["blocks"]
    if not bl_post:
        base = bundle_d["base"]
        A = max(1.0, float(len(base.split())))
        C = max(1.0, float(nonspace_len(base)))
        rw = lev_dist(h.split(), base.split()) / A
        rc = lev_dist("".join(h.split()), "".join(base.split())) / C
        return rw, rc, 0.0 if h == base else -4.0, 1.0 if h == base else 0.0

    base = bundle_d["base"]
    z = proj_fn(base, h)
    A = max(1.0, float(len(base.split())))
    C = max(1.0, float(nonspace_len(base)))

    exp_w = 0.0
    exp_c = 0.0
    logp_sum = 0.0
    match_sum = 0.0
    for lo, hi, alts, probs in bl_post:
        u_phr = flatten_cells(z[lo:hi])
        u_str = "".join(u_phr)
        p_hit = 0.0
        p_soft = 0.0
        for alt, p in zip(alts, probs):
            pf = float(p)
            if alt == u_phr:
                p_hit = pf
                p_soft += pf
            else:
                dw = lev_dist(u_phr, alt)
                dc = lev_dist(u_str, "".join(alt))
                exp_w += pf * dw
                exp_c += pf * dc
                p_soft += pf * math.exp(-1.5 * dw)
        match_sum += p_hit
        logp_sum += math.log(max(1e-4, p_soft))

    nb = float(len(bl_post))
    return exp_w / A, exp_c / C, logp_sum / nb, match_sum / nb


def extract_disagreement_spans(y1: str, y2: str, proj_fn):
    """Align y1 and y2 and return (cells_r, [(lo, hi, pa, pb), ...]) for disagreeing spans."""
    cells_r = proj_fn(y1, y1)
    proj_y2 = proj_fn(y1, y2)
    rranges, lo = [], 0
    for idx_c, cval in enumerate(cells_r):
        if idx_c % 2 == 1 and proj_y2[idx_c] == cval:
            if idx_c > lo:
                rranges.append((lo, idx_c))
            lo = idx_c + 1
    if lo < len(cells_r):
        rranges.append((lo, len(cells_r)))
    spans = []
    for a, b in rranges:
        pa, pb = flatten_cells(cells_r[a:b]), flatten_cells(proj_y2[a:b])
        if pa != pb:
            spans.append((a, b, pa, pb))
    return cells_r, spans


def enumerate_reconciled_hybrids(y1: str, y2: str, proj_fn, max_exact_spans: int = 5) -> tuple[list[str], tuple, list]:
    """Generate candidate reconciled strings between y1 and y2 (exact 2^M if M <= max_exact_spans)."""
    cells_r, spans = extract_disagreement_spans(y1, y2, proj_fn)
    M = len(spans)
    if M == 0:
        return [y1], cells_r, spans
    if M <= max_exact_spans:
        cands = []
        seen = set()
        for mask in range(1 << M):
            acts = [(spans[m][0], spans[m][1], spans[m][3]) for m in range(M) if (mask >> m) & 1]
            h = splice_cells(cells_r, acts)
            if h not in seen:
                seen.add(h)
                cands.append(h)
        # Always guarantee y2 is present (proj_fn is exact, so mask=(1<<M)-1 == y2)
        if y2 not in seen:
            cands.append(y2)
        return cands, cells_r, spans
    # Fallback for very long utterances with M > 5: y1, y2, plus all single-span flips from y1
    cands = [y1, y2]
    seen = {y1, y2}
    for a, b, pa, pb in spans:
        h = splice_cells(cells_r, [(a, b, pb)])
        if h not in seen:
            seen.add(h)
            cands.append(h)
    return cands, cells_r, spans


def bidir_neural_feats(
    h: str, pb1_u: dict, pb2_u: dict, det1_u: dict, det2_u: dict,
    char_lm, word_lm, proj_fn, w1: float = 0.5, w2: float = 0.5,
) -> np.ndarray:
    """Symmetric Pass-1 Neural Posterior + LM + Raw Risk feature vector (24 dims)."""
    base15 = symmetric_sentence_feats(h, pb1_u, char_lm, word_lm)
    rw1, rc1, lp1, mp1 = score_hyp_under_view(h, pb1_u, det1_u, proj_fn)
    rw2, rc2, lp2, mp2 = score_hyp_under_view(h, pb2_u, det2_u, proj_fn)
    # Weighted bidirectional combinations (symmetric when w1 == w2 == 0.5!)
    rw_w = w1 * rw1 + w2 * rw2
    rc_w = w1 * rc1 + w2 * rc2
    lp_w = w1 * lp1 + w2 * lp2
    mp_w = w1 * mp1 + w2 * mp2
    # Max risk (worst-case view) and abs disagreement between views
    rw_max = max(rw1, rw2)
    rc_max = max(rc1, rc2)
    extra = np.array([
        rw1, rw2, rw_w,
        rc1, rc2, rc_w,
        lp1, lp2, lp_w,
        mp1, mp2, mp_w,
        rw_max, rc_max,
    ], dtype=np.float64)
    return np.concatenate([base15, extra])


def fit_dual_hgb_neural_pass2(tr_ids, in_p1, in_p2, pb1, pb2, det1, det2, meta, char_lm, word_lm, proj_fn):
    """Dual-head antisymmetric HGB Pass-2 augmented with Pass-1 Bidirectional Neural Posterior features!"""
    per_lang = defaultdict(list)
    for u in tr_ids:
        rw = meta[u]["reference"].split()
        per_lang[meta[u]["language"]].append([len(rw), len("".join(rw))])
    lscale = {l: np.mean(v, axis=0) for l, v in per_lang.items()}
    Xas, Yas, Xap, Yap = [], [], [], []
    for u in tr_ids:
        y1, y2 = in_p1[u], in_p2[u]
        if y1 == y2:
            continue
        ref = meta[u]["reference"]
        sc = lscale[meta[u]["language"]]
        f1 = bidir_neural_feats(y1, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
        f2 = bidir_neural_feats(y2, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
        e1 = np.array([edit_counts(ref, y1)[0]["E"], edit_counts(ref, y1)[1]["E"]], dtype=np.float64) / sc
        e2 = np.array([edit_counts(ref, y2)[0]["E"], edit_counts(ref, y2)[1]["E"]], dtype=np.float64) / sc
        Xas.append(np.concatenate([f2 - f1, 0.5 * (f1 + f2)])); Yas.append(e2 - e1)
        Xas.append(np.concatenate([f1 - f2, 0.5 * (f1 + f2)])); Yas.append(e1 - e2)

        cells_r, spans = extract_disagreement_spans(y1, y2, proj_fn)
        for a, b, pa, pb in spans:
            hb = splice_cells(cells_r, [(a, b, pb)])
            fb = bidir_neural_feats(hb, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
            eb = np.array([edit_counts(ref, hb)[0]["E"], edit_counts(ref, hb)[1]["E"]], dtype=np.float64) / sc
            Xap.append(np.concatenate([fb - f1, 0.5 * (f1 + fb)])); Yap.append(eb - e1)
            Xap.append(np.concatenate([f1 - fb, 0.5 * (f1 + fb)])); Yap.append(e1 - eb)

    arb_p = dict(
        max_iter=60, learning_rate=0.05, max_leaf_nodes=7, max_depth=3,
        min_samples_leaf=25, l2_regularization=8.0, early_stopping=False, random_state=1701,
    )
    arb_sent = [HistGradientBoostingRegressor(**arb_p).fit(np.asarray(Xas), np.asarray(Yas)[:, i]) for i in (0, 1)]
    arb_span = [HistGradientBoostingRegressor(**arb_p).fit(np.asarray(Xap), np.asarray(Yap)[:, i]) for i in (0, 1)]
    return arb_sent, arb_span


def apply_dual_hgb_neural_pass2(
    uids, y1_map, y2_map, wh1_map, wh2_map, pb1, pb2, det1, det2,
    char_lm, word_lm, proj_fn, arb_sent, arb_span, a_sym: float = 0.5,
):
    sym_phrase, sym_whole = {}, {}
    for u in uids:
        w1, w2 = wh1_map[u], wh2_map[u]
        if w1 == w2:
            sym_whole[u] = w1
        else:
            f1 = bidir_neural_feats(w1, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
            f2 = bidir_neural_feats(w2, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
            xf = np.concatenate([f2 - f1, 0.5 * (f1 + f2)])[None, :]
            xr = np.concatenate([f1 - f2, 0.5 * (f1 + f2)])[None, :]
            dw = 0.5 * (arb_sent[0].predict(xf)[0] - arb_sent[0].predict(xr)[0])
            dc = 0.5 * (arb_sent[1].predict(xf)[0] - arb_sent[1].predict(xr)[0])
            r0 = max(max(0.0, -dw), a_sym * max(0.0, -dc))
            r1 = max(max(0.0, dw), a_sym * max(0.0, dc))
            sym_whole[u] = w2 if r1 < r0 else w1

        y1, y2 = y1_map[u], y2_map[u]
        if y1 == y2:
            sym_phrase[u] = y1
            continue
        f1 = bidir_neural_feats(y1, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
        cells_r, spans = extract_disagreement_spans(y1, y2, proj_fn)
        acts = []
        for a, b, pa, pb in spans:
            hb = splice_cells(cells_r, [(a, b, pb)])
            fb = bidir_neural_feats(hb, pb1[u], pb2[u], det1[u], det2[u], char_lm, word_lm, proj_fn)
            xf = np.concatenate([fb - f1, 0.5 * (f1 + fb)])[None, :]
            xr = np.concatenate([f1 - fb, 0.5 * (f1 + fb)])[None, :]
            dw = 0.5 * (arb_span[0].predict(xf)[0] - arb_span[0].predict(xr)[0])
            dc = 0.5 * (arb_span[1].predict(xf)[0] - arb_span[1].predict(xr)[0])
            r0 = max(max(0.0, -dw), a_sym * max(0.0, -dc))
            r1 = max(max(0.0, dw), a_sym * max(0.0, dc))
            if r1 < r0:
                acts.append((a, b, pb))
        sym_phrase[u] = splice_cells(cells_r, acts)
    return sym_phrase, sym_whole
REP_RE = re.compile(r"(.)\1{7,}")



def has_char_loop(s: str) -> bool:
    return bool(REP_RE.search(s))


def estimate_fold_source_reliability(
    tr_uids: list[str],
    pb1: dict,
    meta: dict,
    beta: float = 8.0,
    global_fallback: tuple[float, float] = (0.5, 0.5),
) -> dict[str, tuple[float, float]]:
    """Estimate fold-local per-language source reliability weights (w1, w2) strictly on training fold."""
    stats = defaultdict(lambda: [0.0, 0.0, 0.0])  # [e1, e2, N_ref_words]
    for u in tr_uids:
        lang = meta[u]["language"]
        ref = meta[u]["reference"]
        g1, g2 = pb1[u]["g1"], pb1[u]["g2"]
        c1 = edit_counts(ref, g1)[0]
        c2 = edit_counts(ref, g2)[0]
        stats[lang][0] += c1["E"]
        stats[lang][1] += c2["E"]
        stats[lang][2] += max(1, c1["N"])

    weights = {}
    for lang, (e1, e2, n_w) in stats.items():
        wer1 = e1 / max(1.0, n_w)
        wer2 = e2 / max(1.0, n_w)
        if beta <= 0.0:
            weights[lang] = (0.5, 0.5)
        else:
            # Softmax over negative training-fold WER (strictly bounded in [0.001, 0.999])
            # Clip extreme WER (>1.0) gracefully so numerical exp stays well-behaved
            z1 = -beta * min(wer1, 1.5)
            z2 = -beta * min(wer2, 1.5)
            zm = max(z1, z2)
            a1 = math.exp(z1 - zm)
            a2 = math.exp(z2 - zm)
            w1 = float(np.clip(a1 / (a1 + a2), 0.005, 0.995))
            weights[lang] = (w1, 1.0 - w1)
    weights["__default__"] = global_fallback
    return weights


def utterance_effective_weights(bundle: dict, lang_w: tuple[float, float]) -> tuple[float, float]:
    """Combine fold-local language reliability with label-free utterance collapse guard."""
    w1, w2 = lang_w
    g1, g2 = bundle["g1"], bundle["g2"]
    l1, l2 = max(1, len(g1.split())), max(1, len(g2.split()))
    # Label-free collapse detection: explicit char repetition loop OR >2.5x length explosion
    c1_bad = has_char_loop(g1) or (l1 >= 12 and l1 > 2.5 * l2)
    c2_bad = has_char_loop(g2) or (l2 >= 12 and l2 > 2.5 * l1)
    if c2_bad and not c1_bad:
        w2 = min(w2, 0.02)
        w1 = 1.0 - w2
    elif c1_bad and not c2_bad:
        w1 = min(w1, 0.02)
        w2 = 1.0 - w1
    return w1, w2


def reliability_soft_partition(
    bundle: dict,
    w1: float,
    w2: float,
    tau: float = 0.75,
    morph_safe: bool = True,
) -> list[tuple[int, int]]:
    """Source-Reliability-Weighted Soft Agreement Partition.

    Score(i) = w1 * m1(i) + w2 * m2(i) when sources are asymmetric;
    requires BOTH sources when balanced (via smooth interpolation with geometric consensus),
    and protects against whitespace split-merge hazards.
    Strictly guarantees H_whole subseteq H_part!
    """
    cells = bundle["cells"]
    n = len(cells)
    masses = _cell_consensus_masses(bundle)
    # Balance factor in [0, 1]: 1 when w1=w2=0.5 (balanced), 0 when one source dominates (w_min -> 0)
    balance = 2.0 * min(w1, w2)  # 1.0 at (0.5, 0.5), 0.02 at (0.99, 0.01)

    ranges, lo = [], 0
    for i in range(1, n, 2):
        m1, m2 = masses[i]
        # Weighted arithmetic consensus (lets strong source keep its own anchors when weak source collapses)
        s_arith = w1 * m1 + w2 * m2
        # Weighted geometric consensus (requires cross-source agreement when sources are balanced)
        s_geom = (max(0.0, m1) ** w1) * (max(0.0, m2) ** w2) if (m1 > 0 and m2 > 0) else 0.0
        # Smooth blend: balanced -> mostly geometric; skewed -> weighted arithmetic!
        score = balance * s_geom + (1.0 - balance) * s_arith
        if score >= tau - 1e-12:
            if morph_safe and _is_whitespace_split_hazard(bundle, i):
                continue
            if i > lo:
                ranges.append((lo, i))
            ranges.append((i, i + 1))
            lo = i + 1
    if lo < n:
        ranges.append((lo, n))
    return ranges


def build_reliability_phrase_graph(
    bundle: dict,
    ranges: list[tuple[int, int]],
    char_lm_fn,
    word_lm,
    w1: float,
    w2: float,
):
    """Build standard 32d phrase graph + 10 source-reliability-aware features (42 dims total)."""
    cells, blocks = build_phrase_graph(bundle, ranges, char_lm_fn, word_lm, add_block_context_feats=True)
    anchor_idx = bundle["anchor_idx"]
    w_anc = w1 if anchor_idx == 0 else w2
    w_don = w2 if anchor_idx == 0 else w1

    for bl in blocks:
        X = bl["X_all"]  # shape (M, 32): cols 12=s1_mass, 14=s1_wr, 15=s1_cr, 18=s2_mass, 20=s2_wr, 21=s2_cr
        M = len(X)
        rel_mass = w1 * X[:, 12] + w2 * X[:, 18]
        rel_wr = w1 * X[:, 14] + w2 * X[:, 20]
        rel_cr = w1 * X[:, 15] + w2 * X[:, 21]
        loop_flag = np.array([1.0 if has_char_loop(h) else 0.0 for h in bl["full"]], dtype=np.float64)
        extra = np.column_stack([
            np.full(M, w1),
            np.full(M, w2),
            np.full(M, w_anc - w_don),
            rel_mass,
            rel_wr,
            rel_cr,
            rel_mass - rel_mass.max(),
            rel_wr - rel_wr.min(),
            rel_cr - rel_cr.min(),
            loop_flag,
        ])
        bl["X_all"] = np.hstack([X, extra])
    return cells, blocks


def apply_reliability_bidir_nmbr(
    uids, y1_map, y2_map, w1_map, w2_map,
    pb1, pb2, det1, det2, proj_fn,
    eff_weights: dict[str, tuple[float, float]],
    alpha_c: float = 0.5,
    logp_w: float = 0.0,
    phrase_level: bool = True,
    whole_only_mode: bool = False,
):
    """Reliability-weighted Bidirectional Neural Posterior MBR for BOTH phrase and matched whole!"""
    out_phrase, out_whole = {}, {}
    for u in uids:
        rw1_wt, rw2_wt = eff_weights[u]

        # Matched reliability-weighted Bidirectional Whole arbitration between (w1_map[u], w2_map[u])
        wh1, wh2 = w1_map[u], w2_map[u]
        if wh1 == wh2:
            out_whole[u] = wh1
        else:
            def wcost(h: str) -> float:
                r1w, r1c, lp1, _ = score_hyp_under_view(h, pb1[u], det1[u], proj_fn)
                r2w, r2c, lp2, _ = score_hyp_under_view(h, pb2[u], det2[u], proj_fn)
                # Penalize explicit char repetition loops heavily
                lpen = 5.0 if has_char_loop(h) else 0.0
                return (rw1_wt * r1w + rw2_wt * r2w) + alpha_c * (rw1_wt * r1c + rw2_wt * r2c) - logp_w * (rw1_wt * lp1 + rw2_wt * lp2) + lpen
            out_whole[u] = wh1 if wcost(wh1) <= wcost(wh2) else wh2

        if whole_only_mode:
            out_phrase[u] = out_whole[u]
            continue

        # Phrase reconciliation between y1_map[u] and y2_map[u]
        y1, y2 = y1_map[u], y2_map[u]
        if y1 == y2:
            out_phrase[u] = y1
            continue

        # If one source is severely unreliable (e.g. Swahili Whisper w < 0.08), directly trust reliable view!
        if rw2_wt < 0.08:
            out_phrase[u] = y1
            continue
        if rw1_wt < 0.08:
            out_phrase[u] = y2
            continue

        def pcost(h: str) -> float:
            r1w, r1c, lp1, _ = score_hyp_under_view(h, pb1[u], det1[u], proj_fn)
            r2w, r2c, lp2, _ = score_hyp_under_view(h, pb2[u], det2[u], proj_fn)
            lpen = 5.0 if has_char_loop(h) else 0.0
            return (rw1_wt * r1w + rw2_wt * r2w) + alpha_c * (rw1_wt * r1c + rw2_wt * r2c) - logp_w * (rw1_wt * lp1 + rw2_wt * lp2) + lpen

        if not phrase_level:
            out_phrase[u] = y1 if pcost(y1) <= pcost(y2) else y2
        else:
            cands, cells_r, spans = enumerate_reconciled_hybrids(y1, y2, proj_fn, max_exact_spans=5)
            if len(spans) <= 5:
                out_phrase[u] = min(cands, key=pcost)
            else:
                c1 = pcost(y1)
                acts = []
                for a, b, pa, pb in spans:
                    hb = splice_cells(cells_r, [(a, b, pb)])
                    if pcost(hb) < c1:
                        acts.append((a, b, pb))
                out_phrase[u] = min([y1, y2, splice_cells(cells_r, acts)], key=pcost)

    return out_phrase, out_whole
