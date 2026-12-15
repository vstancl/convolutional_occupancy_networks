# F2-2l report: the selected decoding settings on val 0-199, and the rule

Step after F2-2l tuning (`docs/f2-2l-tune.md`). Evaluates the settings of `h5/results/p2l/selected.json` on the
evaluation shapes, val positions 0 to 199, and applies the rule of this phase. Nothing is selected or changed here,
and no test data is read. Evaluation only, no training.

- Script: `h5/scripts/p2l_thin.py report` (`--limit n` prints and writes nothing).
- Networks (read only, iteration 120000): head A seeds 0 and 1 (`head_a_p128_wpair003`, `head_a_p128_wpair003_s1`),
  occfrac_128 seeds 0 and 1 (`K1_128_occfrac_128_p128`, `occfrac_128_p128_s1`), hits_8 seed 0
  (`K1_128_hits_8_p128`).
- Rows (10): head A current {sign 0.5, pair 0.3}, head A selected {kappa 0.25, thr_pair 0.25}, head A selected kappa with
  the pair bit off (thr_pair 2.0), per seed; occfrac binarize, per seed; hits_8 thr 0.5 and the selected thr 0.8.
- Rays: all 3 x 128^2 rays of each shape. Thin features as in `docs/f2-2l.md` (`h5/thin_prf.py`), tolerances 0.002,
  h/2 and h, bins [0,1) and [1,2), pooled [0,2) as the sum of the two bins.

## Built-in check C0

Before the main pass, on the first 200 val shapes with the 4096 fixed rays (the F5 setting), the s0 rows head A
current, occfrac binarize and hits_8 thr 0.5 must reproduce `results/f5/report.json`: gt_hits, dec_hits and n_ordinary
exactly, M mir at 0.002 and ordinary recall at 0.002 to 4 decimals. A mismatch stops the run with status 2 and writes
nothing. The same 4096-ray pass gives every row's M mir and ordinary recall, as a descriptive table.

## The rule

With F = F-score at h/2 in [0,1), for both seeds:

- D1: F(head A selected) >= 1.3 F(head A current); ordinary recall at 0.002 of head A selected >= that of occfrac
  of the same seed - 0.02; decoded/GT of head A selected in [0.8, 1.25].
- T3: F(head A) >= 2 F(occfrac, same seed), with the selected decoding if D1 holds, else the current one. The ratio
  for both decodings is printed.

Every number entering the rule is in `report.md` and `report.json`.

## Descriptive outputs (no rule)

- 5a: paired bootstrap over the 200 shapes, 10000 resamples, seed 0, the same resamples for every row; 2.5 and 97.5
  percentiles. Differences and ratios of F at h/2.
- 5b: concentration of the recalled GT features in [0,1) at h/2 over the shapes (top 1, 2, 5, 10 per row); F in
  [0,1) without the 5 and without the 10 shapes with the most GT features in [0,1); per-shape F median and mean over
  the shapes with at least 100 GT features in [0,1).
- 5c: recall at h/2 of thin walls and gaps whose two hits lie in one cell, against those whose hits lie in different
  cells (`csgbox.ceilings.cell_index`, N = 128), in the L/h bins [0,0.5), [0.5,1) and [1,2).

## Decisions the task did not fix

- Ordinary recall in the rule is at 0.002 (the same as the F2-2h / F5 tables).
- The bootstrap and 5b work at h/2 (the tolerance of the rule). The tables at 0.002 and at h are in `report.md`.
- The M mir of the main pass is in `report.json` only (`M_mir_all_rays`), not in the tables.
- Recalled GT features for 5b are counted at h/2 (`gt_thin_recall`, the same rule as `thin_prf_counts`); the test
  `test_p2l_report.py` checks that both agree.
- `per_shape.npz`: `thin` (shape, row, tolerance, bin, the five thin counts in `COUNT_KEYS` order), `gt_hits`,
  `dec_hits`, `n_ord`, `ord_rec`, `m_small`, `m_rec` (shape, row), and `cross` (shape, row, L/h bin, one cell or
  across, n_gt and n_recalled at h/2).
- With `--limit n` the C0 values are computed on those shapes and are not compared with F5.
- A bootstrap resample with an undefined ratio (F of the denominator = 0) is left out of its percentiles; the count of
  such resamples is reported.
