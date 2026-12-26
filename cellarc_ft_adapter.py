"""
Blinky-CA External Validation v2: Interior-Only 1D Induction, Half-Window
Boundary Backoff & Interior-vs-Boundary F/T Certification
(benchmarks/cellarc_ft_adapter.py).

Evaluates Blinky's 1D symmetry/algebraic hierarchy on official
`mireklzicar/cellarc_100k_meta` splits (`test_interpolation`,
`test_extrapolation`) with ZERO `meta` leakage during inference.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_JSON = BENCH_DIR / "results_cellarc_ft_v2_1.json"
REPO_ID = "mireklzicar/cellarc_100k_meta"


# ============================================================
# 1. Stats & Official CellARC Parquet Loader
# ============================================================
def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def load_cellarc_split(split: str, subset_100: bool = True, limit: int | None = None) -> list[dict[str, Any]]:
    fname = f"data/{split}_100.parquet" if subset_100 else f"data/{split}.parquet"
    try:
        local_path = hf_hub_download(repo_id=REPO_ID, filename=fname, repo_type="dataset")
        rows = pq.read_table(local_path).to_pylist()
    except Exception:
        from datasets import load_dataset
        ds = load_dataset(REPO_ID, split=split)
        rows = [dict(ds[i]) for i in range(min(len(ds), limit or (100 if subset_100 else len(ds))))]
    if limit is not None:
        rows = rows[:limit]
    return rows


# ============================================================
# 2. Interior & Padded Window Extractors + Symmetry Keys
# ============================================================
def _extract_interior_samples(
    train_pairs: list[dict[str, list[int]]],
    r: int,
) -> tuple[list[tuple[int, ...]], list[int], int]:
    """Extracts strictly interior windows (r <= i < n - r) plus flank-invariance witnesses."""
    wins: list[tuple[int, ...]] = []
    ys: list[int] = []
    flanks_by_win: dict[tuple[int, ...], set[tuple[int, int]]] = defaultdict(set)

    for pair in train_pairs:
        seq = pair["input"]
        out = pair["output"]
        n = len(seq)
        if n <= 2 * r:
            continue
        for i in range(r, n - r):
            w = tuple(seq[i - r : i + r + 1])
            wins.append(w)
            ys.append(out[i])
            if i >= r + 1 and i < n - r - 1:
                flanks_by_win[w].add((seq[i - r - 1], seq[i + r + 1]))

    flank_witnesses = sum(max(0, len(fs) - 1) for fs in flanks_by_win.values())
    return wins, ys, flank_witnesses


def _padded_window(seq: list[int], i: int, r: int, boundary: str) -> tuple[int, ...]:
    n = len(seq)
    if boundary == "wrap":
        return tuple(seq[(i + d) % n] for d in range(-r, r + 1))
    if boundary == "zero":
        return tuple(seq[i + d] if 0 <= i + d < n else 0 for d in range(-r, r + 1))
    return tuple(seq[min(max(i + d, 0), n - 1)] for d in range(-r, r + 1))


def _feature_key(win: tuple[int, ...], family: str, r: int) -> Any:
    if family == "const":
        return 0
    if family == "exact_table":
        return win
    if family == "mirror_sym":
        rev = win[::-1]
        return win if win <= rev else rev
    if family == "totalistic_sum":
        return sum(win)
    if family == "totalistic_mset":
        return tuple(sorted(win))
    if family == "outer_totalistic_sum":
        c = win[r]
        return (c, sum(win) - c)
    if family == "outer_totalistic_mset":
        c = win[r]
        return (c, tuple(sorted(win[:r] + win[r + 1 :])))
    if family == "ring_totalistic_sum":
        c = win[r]
        return (c,) + tuple(win[r - d] + win[r + d] for d in range(1, r + 1))
    if family == "ring_totalistic_mset":
        c = win[r]
        return (c,) + tuple(
            (win[r - d], win[r + d]) if win[r - d] <= win[r + d] else (win[r + d], win[r - d])
            for d in range(1, r + 1)
        )
    raise ValueError(family)


# ============================================================
# 3. Exact Modular Linear Solver (GF(p), CRT mod 6, Z_4)
# ============================================================
def _rref_mod_p(rows: list[list[int]], rhs: list[int], p: int) -> tuple[bool, list[int], list[list[int]]]:
    if not rows:
        return False, [], []
    m = len(rows)
    ncols = len(rows[0])
    aug = [[v % p for v in r] + [y % p] for r, y in zip(rows, rhs)]

    piv_cols: list[int] = []
    row_idx = 0
    for col in range(ncols):
        piv = -1
        for r in range(row_idx, m):
            if aug[r][col] % p != 0:
                piv = r
                break
        if piv < 0:
            continue
        aug[row_idx], aug[piv] = aug[piv], aug[row_idx]
        inv = pow(aug[row_idx][col], p - 2, p)
        aug[row_idx] = [(v * inv) % p for v in aug[row_idx]]
        for r in range(m):
            if r != row_idx and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [(aug[r][c] - fac * aug[row_idx][c]) % p for c in range(ncols + 1)]
        piv_cols.append(col)
        row_idx += 1
        if row_idx == m:
            break

    for r in range(row_idx, m):
        if aug[r][ncols] != 0:
            return False, [], []

    sol = [0] * ncols
    for r, col in enumerate(piv_cols):
        sol[col] = aug[r][ncols]
    basis = [aug[r][:ncols] for r in range(row_idx)]
    return True, sol, basis


def _in_rowspace_mod_p(vec: list[int], basis: list[list[int]], p: int) -> bool:
    v = [x % p for x in vec]
    for b in basis:
        piv = next((i for i, val in enumerate(b) if val != 0), -1)
        if piv >= 0 and v[piv] != 0:
            fac = v[piv]
            v = [(v[c] - fac * b[c]) % p for c in range(len(v))]
    return all(x == 0 for x in v)


def _fit_linear_mod_k(
    train_wins: list[tuple[int, ...]],
    train_ys: list[int],
    k: int,
) -> dict[str, Any] | None:
    if k < 2 or k > 6 or not train_wins:
        return None
    X = [[1] + list(w) for w in train_wins]
    ncols = len(X[0])

    if k in (2, 3, 5):
        ok, w, basis = _rref_mod_p(X, train_ys, k)
        if not ok:
            return None
        rank = len(basis)
        bases = [(basis, k)]
    elif k == 6:
        ok2, w2, b2 = _rref_mod_p(X, [y % 2 for y in train_ys], 2)
        ok3, w3, b3 = _rref_mod_p(X, [y % 3 for y in train_ys], 3)
        if not (ok2 and ok3):
            return None
        w = [(3 * a + 4 * b) % 6 for a, b in zip(w2, w3)]
        rank = min(len(b2), len(b3))
        bases = [(b2, 2), (b3, 3)]
    elif k == 4:
        ok0, w0, b2 = _rref_mod_p(X, [y % 2 for y in train_ys], 2)
        if not ok0:
            return None
        rem = [((y - sum(a * b for a, b in zip(v, w0))) // 2) % 2 for v, y in zip(X, train_ys)]
        ok1, w1, _ = _rref_mod_p(X, rem, 2)
        if not ok1:
            return None
        w = [(a + 2 * b) % 4 for a, b in zip(w0, w1)]
        if any(sum(a * b for a, b in zip(v, w)) % 4 != y for v, y in zip(X, train_ys)):
            return None
        rank = len(b2)
        bases = [(b2, 2)]
    else:
        return None

    return {"weights": w, "bases": bases, "rank": rank, "n_params": ncols, "k": k}


def _eval_model_window(model: dict[str, Any], win: tuple[int, ...]) -> tuple[int | None, bool]:
    fam = model["family"]
    if fam == "const":
        return model["const_val"], True
    if fam == "shift":
        return win[model["r"] + model["shift_d"]], True
    if fam == "linear_mod_k":
        v = [1] + list(win)
        pred = sum(a * b for a, b in zip(v, model["weights"])) % model["k"]
        forced = all(_in_rowspace_mod_p(v, basis, p) for basis, p in model["bases"])
        return pred, forced
    key = _feature_key(win, fam, model["r"])
    tbl = model["table"]
    if key in tbl:
        return tbl[key], True
    return None, False


# ============================================================
# 4. Boundary Consistency Test & Half-Window Marginalization
# ============================================================
def _detect_consistent_boundary(
    model: dict[str, Any],
    train_pairs: list[dict[str, list[int]]],
) -> list[str]:
    """Returns boundary modes ('wrap', 'zero', 'edge') consistent with all training edge cells."""
    r = model["r"]
    consistent_modes: list[str] = []
    for bnd in ("wrap", "zero", "edge"):
        matches = 0
        mismatches = 0
        for pair in train_pairs:
            seq, out = pair["input"], pair["output"]
            n = len(seq)
            for i in range(n):
                if r <= i < n - r:
                    continue
                w = _padded_window(seq, i, r, bnd)
                pred, forced = _eval_model_window(model, w)
                if forced:
                    if pred == out[i]:
                        matches += 1
                    else:
                        mismatches += 1
                        break
            if mismatches > 0:
                break
        if mismatches == 0 and matches >= 4:
            consistent_modes.append(bnd)
    return consistent_modes


def _build_empirical_partial_tables(
    train_pairs: list[dict[str, list[int]]],
    r: int,
) -> dict[tuple[tuple[int, int], ...], Counter[int]]:
    """Maps visible relative slices ((offset, val), ...) to observed output symbol counts."""
    ptbl: dict[tuple[tuple[int, int], ...], Counter[int]] = defaultdict(Counter)
    for pair in train_pairs:
        seq, out = pair["input"], pair["output"]
        n = len(seq)
        for i in range(n):
            if r <= i < n - r:
                continue
            vis = tuple((d, seq[i + d]) for d in range(-r, r + 1) if 0 <= i + d < n)
            ptbl[vis][out[i]] += 1
    return ptbl


def _predict_query_with_ft(
    model: dict[str, Any],
    query: list[int],
    train_pairs: list[dict[str, list[int]]],
    k: int,
    emp_probs: list[float],
    default_sym: int,
    partial_tbl: dict[tuple[tuple[int, int], ...], Counter[int]],
) -> dict[str, Any]:
    r = model["r"]
    n = len(query)
    fam = model["family"]
    consistent_bnds = _detect_consistent_boundary(model, train_pairs)

    preds: list[int] = []
    forced_flags: list[bool] = []
    is_interior: list[bool] = []
    bnd_forced_invariant = 0

    for i in range(n):
        interior = r <= i < n - r
        is_interior.append(interior)

        if interior:
            w = tuple(query[i - r : i + r + 1])
            p_val, forced = _eval_model_window(model, w)
            preds.append(p_val if forced and p_val is not None else default_sym)
            forced_flags.append(forced)
            continue

        # --- Boundary Position (i < r or i >= n - r) ---
        if fam == "const":
            preds.append(model["const_val"])
            forced_flags.append(True)
            bnd_forced_invariant += 1
            continue

        if fam == "shift":
            src = i + model["shift_d"]
            if 0 <= src < n:
                preds.append(query[src])
                forced_flags.append(True)
                bnd_forced_invariant += 1
                continue

        # 1) Check exact off-tape invariance via completion enumeration (if k^m <= 216)
        missing_pos = [idx for idx, d in enumerate(range(-r, r + 1)) if not (0 <= i + d < n)]
        base_win = [query[i + d] if 0 <= i + d < n else 0 for d in range(-r, r + 1)]
        n_miss = len(missing_pos)

        marg_weights: dict[int, float] = defaultdict(float)
        all_forced = True
        uniq_outs: set[int] = set()

        if n_miss > 0 and (k**n_miss) <= 216:
            for fill in itertools.product(range(k), repeat=n_miss):
                prob = 1.0
                for pos, val in zip(missing_pos, fill):
                    base_win[pos] = val
                    prob *= emp_probs[val]
                p_val, forced = _eval_model_window(model, tuple(base_win))
                if forced and p_val is not None:
                    uniq_outs.add(p_val)
                    marg_weights[p_val] += prob
                else:
                    all_forced = False

            if all_forced and len(uniq_outs) == 1:
                preds.append(next(iter(uniq_outs)))
                forced_flags.append(True)
                bnd_forced_invariant += 1
                continue

        # Boundary depends on off-tape state -> Turnable (T)
        forced_flags.append(False)

        # 2) If one or more boundary paddings fit training edges consistently, use them if they agree
        if consistent_bnds:
            bnd_votes: Counter[int] = Counter()
            for bnd in consistent_bnds:
                w = _padded_window(query, i, r, bnd)
                p_val, forced = _eval_model_window(model, w)
                if forced and p_val is not None:
                    bnd_votes[p_val] += 1
            if bnd_votes:
                preds.append(bnd_votes.most_common(1)[0][0])
                continue

        # 3) Half-window marginalization over induced interior rule
        if marg_weights:
            preds.append(max(marg_weights.items(), key=lambda kv: kv[1])[0])
            continue

        # 4) Empirical visible-slice backoff from training boundaries
        vis = tuple((d, query[i + d]) for d in range(-r, r + 1) if 0 <= i + d < n)
        if vis in partial_tbl:
            preds.append(partial_tbl[vis].most_common(1)[0][0])
            continue

        preds.append(default_sym)

    n_int = sum(is_interior)
    n_int_forced = sum(1 for f, intr in zip(forced_flags, is_interior) if intr and f)
    n_bnd_forced = sum(1 for f, intr in zip(forced_flags, is_interior) if (not intr) and f)

    return {
        "preds": preds,
        "forced_flags": forced_flags,
        "is_interior": is_interior,
        "n_interior": n_int,
        "n_int_forced": n_int_forced,
        "n_int_turnable": n_int - n_int_forced,
        "n_bnd_forced": n_bnd_forced,
        "n_turnable": len(query) - (n_int_forced + n_bnd_forced),
        "consistent_bnds": consistent_bnds,
    }


# ============================================================
# 5. Blinky 1D Interior-Only Symmetry + F/T Episode Solver v2
# ============================================================
TABLE_FAMILIES = (
    ("const", 0, 1),
    ("totalistic_sum", 2, 1),
    ("totalistic_mset", 3, 1),
    ("outer_totalistic_sum", 4, 1),
    ("outer_totalistic_mset", 5, 1),
    ("ring_totalistic_sum", 6, 2),
    ("ring_totalistic_mset", 7, 2),
    ("mirror_sym", 8, 1),
    ("exact_table", 9, 1),
)


def solve_cellarc_episode_v2(
    train_pairs: list[dict[str, list[int]]],
    query: list[int],
    max_radius: int = 3,
) -> dict[str, Any]:
    arena: dict[str, Any] = {}
    in_counts: Counter[int] = Counter(query)
    out_counts: Counter[int] = Counter()
    all_vals = set(query)
    for pair in train_pairs:
        all_vals.update(pair["input"])
        all_vals.update(pair["output"])
        in_counts.update(pair["input"])
        out_counts.update(pair["output"])

    k = max(all_vals) + 1 if all_vals else 2
    default_sym = out_counts.most_common(1)[0][0] if out_counts else 0
    tot_in = sum(in_counts.values()) + k
    emp_probs = [(in_counts[v] + 1.0) / tot_in for v in range(k)]

    fitting_models: list[dict[str, Any]] = []
    arena["models"] = fitting_models

    for r in range(1, max_radius + 1):
        train_wins, train_ys, flank_wit = _extract_interior_samples(train_pairs, r)
        if not train_wins:
            continue
        n_samples = len(train_wins)
        uniq_raw = len(set(train_wins))
        n_repeats = n_samples - uniq_raw
        seen_in_syms = {v for w in train_wins for v in w}
        seen_out_syms = set(train_ys)
        partial_tbl = _build_empirical_partial_tables(train_pairs, r)

        # 1) Exact spatial shift (y[i] = x[i + d]) -> F_SYM only (not verbatim exact_table)
        for d in range(-r, r + 1):
            idx = r + d
            if all(w[idx] == y for w, y in zip(train_wins, train_ys)):
                m: dict[str, Any] = {
                    "family": "shift",
                    "mdl_rank": 0,
                    "r": r,
                    "shift_d": d,
                    "uniq_raw": uniq_raw,
                    "n_samples": n_samples,
                    "n_repeats": n_repeats,
                    "flank_wit": flank_wit,
                    "evidence_score": uniq_raw + n_repeats,
                    "overdet_strict": False,
                    "overdet_sym": uniq_raw >= 6,
                    "cert_sym_ok": uniq_raw >= 6 and n_samples >= 10 and flank_wit >= 4 and n_repeats >= 4,
                    "is_strict_family": False,
                    "seen_in_syms": seen_in_syms,
                    "seen_out_syms": seen_out_syms,
                }
                m.update(_predict_query_with_ft(m, query, train_pairs, k, emp_probs, default_sym, partial_tbl))
                fitting_models.append(m)
                break

        # 2) Exact linear mod k -> F_SYM only (requires flank_wit & repeats for certification)
        lin = _fit_linear_mod_k(train_wins, train_ys, k)
        if lin is not None:
            overdet = (
                lin["rank"] == lin["n_params"]
                and uniq_raw >= max(lin["n_params"] + 4, int(1.8 * lin["n_params"]))
            )
            m = {
                "family": "linear_mod_k",
                "mdl_rank": 1,
                "r": r,
                **lin,
                "uniq_raw": uniq_raw,
                "n_samples": n_samples,
                "n_repeats": n_repeats,
                "flank_wit": flank_wit,
                "evidence_score": max(0, uniq_raw - lin["n_params"]) + n_repeats,
                "overdet_strict": False,
                "overdet_sym": overdet,
                "cert_sym_ok": overdet and flank_wit >= 4 and n_repeats >= 4,
                "is_strict_family": False,
                "seen_in_syms": seen_in_syms,
                "seen_out_syms": seen_out_syms,
            }
            m.update(_predict_query_with_ft(m, query, train_pairs, k, emp_probs, default_sym, partial_tbl))
            fitting_models.append(m)

        # 3) Symmetry & exact lookup tables
        for fam, mdl_rank, min_r_req in TABLE_FAMILIES:
            if r < min_r_req:
                continue
            table: dict[Any, int] = {}
            consistent = True
            for w, y in zip(train_wins, train_ys):
                key = _feature_key(w, fam, r)
                prev = table.get(key)
                if prev is None:
                    table[key] = y
                elif prev != y:
                    consistent = False
                    break
            if not consistent:
                continue

            uniq_keys = len(table)
            collisions = uniq_raw - uniq_keys
            if fam == "const":
                overdet_strict = False
                overdet_sym = uniq_raw >= 6 and n_samples >= 10
                cert_sym_ok = overdet_sym and flank_wit >= 4 and n_repeats >= 4
                is_strict_fam = False
                ev_score = uniq_raw + n_repeats
            elif fam == "exact_table":
                # F_STRICT reserved strictly for verbatim exact_table with repeat + flank evidence
                overdet_strict = (
                    n_repeats >= 4 and (flank_wit >= 4 or r == max_radius)
                )
                overdet_sym = overdet_strict
                cert_sym_ok = overdet_strict
                is_strict_fam = True
                ev_score = n_repeats + flank_wit
            else:
                overdet_strict = False
                overdet_sym = collisions >= max(4, uniq_keys // 2) and uniq_raw >= 8
                cert_sym_ok = overdet_sym
                is_strict_fam = False
                ev_score = collisions + n_repeats

            m = {
                "family": fam,
                "mdl_rank": mdl_rank,
                "r": r,
                "table": table,
                "const_val": table[0] if fam == "const" else None,
                "uniq_raw": uniq_raw,
                "uniq_keys": uniq_keys,
                "collisions": collisions,
                "n_samples": n_samples,
                "n_repeats": n_repeats,
                "flank_wit": flank_wit,
                "evidence_score": ev_score,
                "overdet_strict": overdet_strict,
                "overdet_sym": overdet_sym,
                "cert_sym_ok": cert_sym_ok,
                "is_strict_family": is_strict_fam,
                "seen_in_syms": seen_in_syms,
                "seen_out_syms": seen_out_syms,
            }
            m.update(_predict_query_with_ft(m, query, train_pairs, k, emp_probs, default_sym, partial_tbl))
            fitting_models.append(m)

    if not fitting_models:
        arena.clear()
        return {
            "pred": [default_sym] * len(query),
            "family": "fallback_majority",
            "r": None,
            "is_interior": [False] * len(query),
            "cell_f_strict": [False] * len(query),
            "cell_f_sym": [False] * len(query),
            "ep_int_f_strict": False,
            "ep_full_f_strict": False,
            "ep_int_f_sym": False,
            "consistent_bnds": [],
            "arena_bytes_after": len(arena),
        }

    # Rank models: prioritize genuine overdetermination, max forced interior cells, min radius, lowest MDL
    def _rank_key(m: dict[str, Any]) -> tuple[int, int, int, int, int]:
        has_ev = 0 if (m["overdet_strict"] or m["overdet_sym"]) else 1
        all_int_f = 0 if (m["n_interior"] > 0 and m["n_int_turnable"] == 0) else 1
        return (has_ev, all_int_f, m["n_int_turnable"], m["r"], m["mdl_rank"])

    fitting_models.sort(key=_rank_key)
    best = fitting_models[0]

    # Ensemble backoff for any Turnable (T) cells in `best`
    pred = list(best["preds"])
    for i, forced in enumerate(best["forced_flags"]):
        if not forced:
            for alt in fitting_models[1:]:
                if alt["forced_flags"][i] and (alt["overdet_sym"] or alt["overdet_strict"]):
                    pred[i] = alt["preds"][i]
                    break
            else:
                for alt in fitting_models[1:]:
                    if alt["forced_flags"][i]:
                        pred[i] = alt["preds"][i]
                        break

    # Cell-level F_STRICT & F_SYM certification with cross-model rival veto
    evidenced_rivals = [
        m for m in fitting_models
        if (m["overdet_strict"] or m["overdet_sym"]) and m["r"] <= best["r"] + 1
    ]
    cell_f_strict: list[bool] = []
    cell_f_sym: list[bool] = []

    r_best = best["r"]
    n_q = len(query)
    seen_in = best["seen_in_syms"]
    seen_out = best["seen_out_syms"]
    for i in range(n_q):
        if not best["forced_flags"][i]:
            cell_f_strict.append(False)
            cell_f_sym.append(False)
            continue
        rival_disagree = any(
            m["forced_flags"][i] and m["preds"][i] != best["preds"][i]
            for m in evidenced_rivals
        )
        if rival_disagree:
            cell_f_strict.append(False)
            cell_f_sym.append(False)
        else:
            win_syms = (
                query[i - r_best : i + r_best + 1]
                if best["is_interior"][i]
                else [query[i + d] for d in range(-r_best, r_best + 1) if 0 <= i + d < n_q]
            )
            syms_ok = all(v in seen_in for v in win_syms)
            if best["family"] == "shift":
                syms_ok = syms_ok and (best["preds"][i] in seen_out)
            cell_f_strict.append(bool(best["is_strict_family"] and best["overdet_strict"]))
            cell_f_sym.append(bool(best["cert_sym_ok"] and syms_ok))

    n_int = best["n_interior"]
    ep_int_f_strict = n_int > 0 and all(
        f for f, intr in zip(cell_f_strict, best["is_interior"]) if intr
    )
    ep_int_f_sym = n_int > 0 and all(
        f for f, intr in zip(cell_f_sym, best["is_interior"]) if intr
    )
    ep_full_f_strict = len(query) > 0 and all(cell_f_strict)

    arena.clear()
    gc.collect()
    assert len(arena) == 0, "Goldfish arena wipe failed!"

    return {
        "pred": pred,
        "family": best["family"],
        "r": best["r"],
        "is_interior": best["is_interior"],
        "cell_f_strict": cell_f_strict,
        "cell_f_sym": cell_f_sym,
        "ep_int_f_strict": ep_int_f_strict,
        "ep_full_f_strict": ep_full_f_strict,
        "ep_int_f_sym": ep_int_f_sym,
        "consistent_bnds": best["consistent_bnds"],
        "arena_bytes_after": len(arena),
    }


# ============================================================
# 6. Full Benchmark Runner (Micro/Macro Cell Acc + Interior/Boundary F/T)
# ============================================================
def eval_split(
    split: str,
    subset_100: bool,
    limit: int | None,
    export_dir: Path | None = None,
    pred_key: str = "prediction",
) -> dict[str, Any]:
    t_load = time.perf_counter()
    rows = load_cellarc_split(split, subset_100=subset_100, limit=limit)
    load_s = round(time.perf_counter() - t_load, 2)

    t0 = time.perf_counter()
    n = len(rows)

    ep_exact = 0
    ep_int_exact = 0
    ep_with_int = 0

    cell_ok = 0
    cell_tot = 0
    macro_accs: list[float] = []

    int_ok = 0
    int_tot = 0
    bnd_ok = 0
    bnd_tot = 0

    # Cell-level F/T calibration
    cf_strict_tot = 0
    cf_strict_ok = 0
    cf_strict_int_tot = 0
    cf_strict_int_ok = 0
    cf_sym_tot = 0
    cf_sym_ok = 0
    ct_tot = 0
    ct_ok = 0

    # Episode-level F/T certification
    ep_int_strict_c = 0
    ep_int_strict_fp = 0
    ep_full_strict_c = 0
    ep_full_strict_fp = 0
    ep_int_sym_c = 0
    ep_int_sym_fp = 0

    max_wipe = 0
    by_pred_family: Counter[str] = Counter()
    int_fp_samples: list[dict[str, Any]] = []
    sub_records: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []

    for ep in rows:
        res = solve_cellarc_episode_v2(ep["train"], ep["query"], max_radius=3)
        max_wipe = max(max_wipe, res["arena_bytes_after"])
        by_pred_family[res["family"]] += 1

        pred = res["pred"]
        sol = ep["solution"]
        if export_dir is not None:
            sub_records.append({"id": ep["id"], pred_key: pred})
            audit_records.append({
                "id": ep["id"],
                pred_key: pred,
                "family": res["family"],
                "r": res["r"],
                "cell_f_strict": res["cell_f_strict"],
                "cell_f_sym": res["cell_f_sym"],
            })
        is_int = res["is_interior"]
        cf_s = res["cell_f_strict"]
        cf_y = res["cell_f_sym"]

        ep_c_ok = sum(1 for a, b in zip(pred, sol) if a == b)
        cell_ok += ep_c_ok
        cell_tot += len(sol)
        macro_accs.append(ep_c_ok / max(1, len(sol)))
        if pred == sol:
            ep_exact += 1

        has_int = any(is_int)
        int_all_match = True
        for a, b, intr, fs, fy in zip(pred, sol, is_int, cf_s, cf_y):
            ok = a == b
            if intr:
                int_tot += 1
                if ok:
                    int_ok += 1
                else:
                    int_all_match = False
            else:
                bnd_tot += 1
                if ok:
                    bnd_ok += 1

            if fs:
                cf_strict_tot += 1
                if ok:
                    cf_strict_ok += 1
                if intr:
                    cf_strict_int_tot += 1
                    if ok:
                        cf_strict_int_ok += 1
            if fy:
                cf_sym_tot += 1
                if ok:
                    cf_sym_ok += 1
            else:
                ct_tot += 1
                if ok:
                    ct_ok += 1

        if has_int:
            ep_with_int += 1
            if int_all_match:
                ep_int_exact += 1

        if res["ep_int_f_strict"]:
            ep_int_strict_c += 1
            if not int_all_match:
                ep_int_strict_fp += 1
                if len(int_fp_samples) < 5:
                    int_fp_samples.append({
                        "id": str(ep.get("id", ""))[:12],
                        "fam": res["family"],
                        "r": res["r"],
                        "len": len(sol),
                        "int_diffs": [i for i, (a, b, intr) in enumerate(zip(pred, sol, is_int)) if intr and a != b],
                    })

        if res["ep_full_f_strict"]:
            ep_full_strict_c += 1
            if pred != sol:
                ep_full_strict_fp += 1

        if res["ep_int_f_sym"]:
            ep_int_sym_c += 1
            if not int_all_match:
                ep_int_sym_fp += 1

    wall_s = round(time.perf_counter() - t0, 2)
    macro_acc = sum(macro_accs) / max(1, len(macro_accs))
    micro_acc = cell_ok / max(1, cell_tot)
    int_acc = int_ok / max(1, int_tot)
    bnd_acc = bnd_ok / max(1, bnd_tot)

    cf_s_fp = cf_strict_tot - cf_strict_ok
    cf_si_fp = cf_strict_int_tot - cf_strict_int_ok
    cf_y_fp = cf_sym_tot - cf_sym_ok

    print(f"\n=== CELLARC v2 `{split}` ({'100-sub' if subset_100 else 'FULL'} | N={n} | load={load_s}s | solve={wall_s}s | wipe={max_wipe} B) ===")
    print(f"  Overall Token Acc   : Micro={micro_acc:.1%} | Macro={macro_acc:.1%} | Full Exact={ep_exact}/{n} ({ep_exact/max(1,n):.1%})")
    print(f"  Interior vs Boundary: Interior={int_acc:.1%} ({int_ok}/{int_tot}) | Boundary={bnd_acc:.1%} ({bnd_ok}/{bnd_tot}) | Interior Exact={ep_int_exact}/{ep_with_int} ({ep_int_exact/max(1,ep_with_int):.1%})")
    print(
        f"  CELL F_STRICT (All) : {cf_strict_ok}/{cf_strict_tot} ({cf_strict_ok/max(1,cf_strict_tot):.1%}) | "
        f"FP={cf_s_fp}/{cf_strict_tot} ({cf_s_fp/max(1,cf_strict_tot):.1%}, CI95={_wilson_ci(cf_s_fp, cf_strict_tot)}) | cov={cf_strict_tot/max(1,cell_tot):.1%}"
    )
    print(
        f"  CELL F_STRICT (Int) : {cf_strict_int_ok}/{cf_strict_int_tot} ({cf_strict_int_ok/max(1,cf_strict_int_tot):.1%}) | "
        f"FP={cf_si_fp}/{cf_strict_int_tot} ({cf_si_fp/max(1,cf_strict_int_tot):.1%}, CI95={_wilson_ci(cf_si_fp, cf_strict_int_tot)})"
    )
    print(
        f"  CELL F_SYM vs T     : F_SYM={cf_sym_ok}/{cf_sym_tot} ({cf_sym_ok/max(1,cf_sym_tot):.1%}, cov={cf_sym_tot/max(1,cell_tot):.1%}) | "
        f"T_cells={ct_ok}/{ct_tot} ({ct_ok/max(1,ct_tot):.1%})"
    )
    print(
        f"  EPISODE F_STRICT    : Interior Cert={ep_int_strict_c}/{n} (FP={ep_int_strict_fp}/{max(1,ep_int_strict_c)} = {ep_int_strict_fp/max(1,ep_int_strict_c):.1%}) | "
        f"Full Cert={ep_full_strict_c}/{n} (FP={ep_full_strict_fp}/{max(1,ep_full_strict_c)} = {ep_full_strict_fp/max(1,ep_full_strict_c):.1%})"
    )
    print(
        f"  EPISODE F_SYM (Int) : Interior Cert={ep_int_sym_c}/{n} (FP={ep_int_sym_fp}/{max(1,ep_int_sym_c)} = {ep_int_sym_fp/max(1,ep_int_sym_c):.1%})"
    )
    print(f"  Induced Families    : {dict(by_pred_family.most_common())}")
    if int_fp_samples:
        print(f"  Sample Interior F_STRICT FPs: {int_fp_samples}")

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        suffix = "_100" if subset_100 else ""
        sub_path = export_dir / f"{split}{suffix}.jsonl"
        aud_path = export_dir / f"{split}{suffix}_ft_audit.jsonl"
        sub_path.write_text("\n".join(json.dumps(r) for r in sub_records) + "\n", encoding="utf-8")
        aud_path.write_text("\n".join(json.dumps(r) for r in audit_records) + "\n", encoding="utf-8")
        print(f"  Exported JSONL      : {sub_path} ({len(sub_records)} rows)")

    return {
        "split": split,
        "subset_100": subset_100,
        "n": n,
        "wall_s": wall_s,
        "micro_cell_acc": round(micro_acc, 4),
        "macro_cell_acc": round(macro_acc, 4),
        "full_exact": ep_exact,
        "interior_cell_acc": round(int_acc, 4),
        "boundary_cell_acc": round(bnd_acc, 4),
        "cell_f_strict_all": {"ok": cf_strict_ok, "tot": cf_strict_tot, "fp_rate": round(cf_s_fp / max(1, cf_strict_tot), 4)},
        "cell_f_strict_int": {"ok": cf_strict_int_ok, "tot": cf_strict_int_tot, "fp_rate": round(cf_si_fp / max(1, cf_strict_int_tot), 4)},
        "cell_f_sym": {"ok": cf_sym_ok, "tot": cf_sym_tot, "fp_rate": round(cf_y_fp / max(1, cf_sym_tot), 4)},
        "cell_t": {"ok": ct_ok, "tot": ct_tot, "acc": round(ct_ok / max(1, ct_tot), 4)},
        "ep_int_f_strict": {"cert": ep_int_strict_c, "fp": ep_int_strict_fp, "fp_rate": round(ep_int_strict_fp / max(1, ep_int_strict_c), 4)},
        "ep_full_f_strict": {"cert": ep_full_strict_c, "fp": ep_full_strict_fp, "fp_rate": round(ep_full_strict_fp / max(1, ep_full_strict_c), 4)},
        "ep_int_f_sym": {"cert": ep_int_sym_c, "fp": ep_int_sym_fp, "fp_rate": round(ep_int_sym_fp / max(1, ep_int_sym_c), 4)},
        "induced_families": dict(by_pred_family),
        "int_fp_samples": int_fp_samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Blinky-CA 1D F/T v2 Adapter on External CellARC")
    ap.add_argument("--full", action="store_true", help="Run full 1,000-episode splits.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", nargs="+", default=["test_interpolation", "test_extrapolation"])
    ap.add_argument("--export-jsonl", type=Path, default=None, help="Directory for submission JSONL export.")
    ap.add_argument("--pred-key", type=str, default="prediction", help="JSONL key for predicted sequence.")
    args = ap.parse_args()

    results = {}
    for sp in args.splits:
        results[sp] = eval_split(
            sp,
            subset_100=not args.full,
            limit=args.limit,
            export_dir=args.export_jsonl,
            pred_key=args.pred_key,
        )

    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nExported: {RESULTS_JSON}")


if __name__ == "__main__":
    main()
