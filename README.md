# Blinky 1D F/T v2.1 — CellARC Symbolic Submission

Zero-parameter, `0 B` persistent-state symbolic rule-induction solver with **Forced vs. Turnable (`F/T`)** identifiability certification for 1D cellular automata.

## Scope & Honest Framing
- **Regime:** `Symbolic` (`Params (M) ≈ 0`, zero `meta` field access, CPU-only ~9 s/split).
- **Domain-specific inductive bias:** Encodes explicit 1D CA priors (local radius $r \le 3$, `shift`, `const`, `linear_mod_k`, `totalistic`, `outer_totalistic`, `ring_totalistic`, `mirror_sym`, `exact_table`, interior-only fitting). Direct apples-to-apples comparison is against CellARC's **Symbolic (De Bruijn)** baseline (`52.5% / 29.8%`); LLM/Transformer rows are reference context only.

## Verified Results (`N=1,000` per split, Micro Token Accuracy)

| Split | Micro Acc | Full Exact | Interior / Boundary Acc | `CELL F_STRICT` (0.0% FP) | `CELL F_SYM` | Solve (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val` *(untouched)*** | **85.4%** | 23.6% | 92.3% / 67.2% | 1,387 / 1,387 | 99.9% | 8.89 |
| **`test_interpolation`** | **84.6%** | 22.1% | 91.3% / 67.2% | 1,308 / 1,308 | 99.9% | 8.50 |
| **`test_extrapolation`** | **84.5%** | 11.4% | 94.8% / 39.3% | 33 / 33 | 100.0% | 9.52 |

- **100-subset comparison:** `83.6%` (`test_interpolation`) / `83.8%` (`test_extrapolation`), drop `Δ = -0.2`.

## Contents
- `cellarc_ft_adapter.py` — standalone 1D F/T v2.1 solver
- `submission/{val,test_interpolation,test_extrapolation}.jsonl` — LF-normalized predictions (`1,000` rows each, keys `["id", "prediction"]`)
- `blinky_ca_ft_lock.json` — SHA-256 manifest of the original locked repo artifacts

## Reproduction
```bash
PYTHONPATH=. python cellarc_ft_adapter.py --full \
  --splits val test_interpolation test_extrapolation \
  --export-jsonl submission
