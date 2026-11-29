"""Matched-input N-best e-ROVER (Goel, Kumar and Byrne 2000, 2004)."""
import collections
import ctypes
import itertools
import math
import re
import subprocess
import os
import sys
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parent
ROVER = os.environ.get('SCTK_ROVER', 'rover')
from agree_phrase_asr.align import collapse_candidates, normalize_text

TOL = 1e-12
LIMIT = 4096
integer_vector = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
real_vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
solver = ctypes.CDLL(str(HERE / "segment_search.so")).solve_wtn
solver.argtypes = [ctypes.c_int, integer_vector, integer_vector, ctypes.c_int, integer_vector,
                   integer_vector, real_vector, ctypes.c_int, integer_vector, ctypes.c_double,
                   ctypes.c_int, integer_vector, real_vector]
solver.restype = ctypes.c_int
ATTR = re.compile(r'<attrib tag="([@w0-9]+)" .*tag1="(?:q([0-9]+)\.ctm)?"')
START = "<putative_tag "
END = "</putative_tag"

def distribution(row_1, row_2):
    merged = collections.Counter()
    for row in (row_1, row_2):
        assert len(row["exact_ctc_logprobs"]) == len(row["hypotheses"]) > 0
        assert all(math.isfinite(ell) for ell in row["exact_ctc_logprobs"])
        _, probs = collapse_candidates(row, temperature=0.5, normalize_fn=normalize_text)
        for text, p in probs.items():
            merged[text] += 0.5 * p
    assert abs(math.fsum(merged.values())-1) < 1e-12
    return sorted(merged.items(), key=lambda item: (-item[1], item[0]))

def align(strings, workdir):
    """SCTK returns the originating file on every non-null word in putat mode."""
    vocab = [""] + sorted({w for s in strings for w in s.split()})
    token_ids = {w: i for i, w in enumerate(vocab)}
    inputs = [tuple(token_ids[w] for w in s.split()) for s in strings]
    nonempty = [i for i, words in enumerate(inputs) if words]
    if len(nonempty) < 2:
        length = max((len(words) for words in inputs), default=0)
        return vocab, [words or (0,) * length for words in inputs]
    args = [str(ROVER)]
    for i in nonempty:
        name = f"q{i}.ctm"
        (workdir / name).write_text("".join(f"u 1 {j*0.15:.2f} 0.15 w{t} 1.0\n" for j, t in enumerate(inputs[i])))
        args += ["-h", name, "ctm"]
    args += ["-s", "-f", "0", "-m", "putat", "-o", "aligned.txt"]
    proc = subprocess.run(args, cwd=workdir, capture_output=True, check=True, timeout=30)
    if proc.stderr:
        raise RuntimeError(proc.stderr.decode())
    slots = []
    current = None
    for line in (workdir / "aligned.txt").read_text().splitlines():
        if line.startswith(START):
            assert current is None
            current = [0] * len(inputs)
        elif line.startswith(END):
            assert current is not None and any(current)
            slots.append(current)
            current = None
        elif line.lstrip().startswith("<attrib "):
            match = ATTR.search(line)
            assert match is not None and current is not None
            code, origin = match.groups()
            if code == "@":
                continue
            i = int(origin)
            assert not current[i]
            current[i] = int(code[1:])
    assert current is None
    aligned = list(zip(*slots))
    assert len(aligned) == len(inputs)
    assert all(tuple(t for t in row if t) == words for row, words in zip(aligned, inputs))
    return vocab, aligned

def partition(columns):
    # Positive mathematical mass on every retained string makes tau=1 exact unanimity.
    ranges, start = [], 0
    for k, col in enumerate(columns):
        if len(set(col)) == 1:
            if start != k:
                ranges.append((start, k, False))
            ranges.append((k, k+1, True))
            start = k+1
    if start < len(columns):
        ranges.append((start, len(columns), False))
    return ranges

def packed(rows):
    lengths = np.fromiter((len(v) for v in rows), dtype=np.int32)
    offsets = np.zeros(len(rows)+1,dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    values = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.int32)
    return offsets, values

def risk(candidate, evidence):
    return math.fsum(p * Levenshtein.distance(candidate, x) for x,p in evidence)

def solve_block(aligned, probs, validate=False, budget=LIMIT):
    post = collections.defaultdict(float)
    for row, w in zip(aligned, probs):
        post[tuple(t for t in row if t)] += w
    evidence = sorted(post.items(), key=lambda x: (-x[1],x[0]))
    options = []
    for column in zip(*aligned):
        mass = collections.defaultdict(float)
        for token,p in zip(column,probs):
            mass[token] += p
        options.append(tuple(sorted(mass,key=lambda t: (-mass[t],t))))
    plurality = tuple(col[0] for col in options if col[0])
    product = math.prod(map(len,options))
    observed = {q for q,p in evidence}
    mode = "majority"
    visited = 0
    leaves = 0
    if evidence[0][1] > 0.5:
        best = evidence[0][0]
        cost = low = risk(best,evidence)
    else:
        candidates = [q for q,p in evidence] + [plurality]
        best = candidates[0]
        cost = risk(best,evidence)
        for q in candidates[1:]:
            qcost = risk(q,evidence)
            if qcost < cost - TOL:
                best, cost = q, qcost
        oo,ov = packed(options)
        ro,rv = packed([q for q,p in evidence])
        prior = np.array([p for q,p in evidence], dtype=np.float64)
        seed = np.array(best, dtype=np.int32)
        selected = np.empty(len(options),dtype=np.int32)
        stats = np.empty(4,dtype=np.float64)
        length = solver(len(options),oo,ov,len(prior),ro,rv,prior,len(seed),seed,
                        cost,budget,selected,stats)
        best = tuple(selected[:length].tolist())
        cost,low,visited,leaves = stats.tolist()
        visited,leaves = int(visited),int(leaves)
        mode = "certified" if cost-low <= TOL else "capped"
        assert abs(cost-risk(best,evidence)) < 1e-10
    brute = bool(validate and product <= 256)
    if brute:
        optimum = min(risk(tuple(w for w in seq if w),evidence) for seq in itertools.product(*options))
        assert low <= optimum+1e-10 and optimum <= cost+1e-10
        if mode != "capped":
            assert abs(cost-optimum) < 1e-10, (cost,optimum)
    if validate:
        assert cost <= min(risk(q,evidence) for q in observed)+1e-10
        assert cost <= risk(plurality,evidence)+1e-10
    return best, dict(mode=mode,visited=visited,leaves=leaves,product=product,
                      novel=best not in observed,gap=max(0.,cost-low),brute=brute,
                      improved_over_vote=cost < risk(plurality,evidence)-TOL,
                      differs_from_vote=best!=plurality)

def decode(row_1, row_2, workdir, validate=False):
    dist=distribution(row_1,row_2)
    texts,probs=zip(*dist)
    vocab,aligned=align(texts,workdir)
    cols=list(zip(*aligned))
    ranges=partition(cols)
    counts = dict(n_hyp=len(probs), slots=len(cols), pinched=0, joined=0,
        majority=0,certified=0,capped=0,max_gap=0.,sum_gap=0.,max_paths=0,
        states=0,novel_blocks=0,brute=0,improved_over_vote=0,differs_from_vote=0)
    solution=[]
    for lo,hi,pinched in ranges:
        if pinched:
            counts["pinched"]+=1
            token=cols[lo][0]
            if token: solution.append(token)
            continue
        counts["joined"]+=1
        best,diag=solve_block([r[lo:hi] for r in aligned],probs,validate)
        solution.extend(best)
        counts[diag["mode"]]+=1
        counts["states"] += diag["visited"]
        counts["novel_blocks"] += diag["novel"]
        counts["brute"] += diag["brute"]
        counts["improved_over_vote"] += diag["improved_over_vote"]
        counts["differs_from_vote"] += diag["differs_from_vote"]
        counts["max_gap"] = max(counts["max_gap"],diag["gap"])
        counts["sum_gap"] += diag["gap"]
        counts["max_paths"] = max(counts["max_paths"],diag["product"])
    prediction=" ".join(vocab[t] for t in solution)
    assert prediction == normalize_text(prediction)
    counts["outside_union"]=prediction not in texts
    return prediction, counts
