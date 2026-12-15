# F2-2l tuning: the decoding setting of each network on val 200-249

Step after F2-2l (`docs/f2-2l.md`). Selects the decoding setting of head A, occfrac_128 and hits_8 at 120k (seed 0)
on the tuning shapes, val positions 200 to 249. Evaluation only, no training. Shapes 0 to 199 and the test split are
not read.

- Script: `h5/scripts/p2l_thin.py tune` (`--limit n` prints and writes nothing).
- Rays: all 3 x 128^2 rays of each shape. One network pass per shape and network, candidates scored from it in a
  fork pool.
- Grids: head A current {sign 0.5, pair 0.3} and kappa {0, .25, .5, .75, 1} x thr_pair {.1, .15, .2, .25, .3};
  occfrac_128 current binarize and binarize with kappa {0, .25, .5, .75, 1}; hits_8 thr {.1, ..., .7}.
- Selection and extension: `select_setting`, `extension_candidates`, `tune_network` in the script.
  Decisions the task did not fix:
  - the current setting is the first candidate of head A and occfrac (it is also the grid point kappa 0, thr_pair
    0.3 of head A, and the grid point kappa 0 of occfrac; the built-in checks compare them);
  - a selection on several edges (a corner) extends each of those directions once, and the extended grid is the
    product of the extended axes (so the corner point 1.5 x 0.4 is a candidate);
  - ties go to the first in order: the original candidates before the extension ones, the current first;
  - the edge test uses the parameters of the candidate, so the current head A setting sits at (kappa 0, thr_pair 0.3).
- Built-in checks (before any selection): head A kappa 0, thr_pair 0.3 and occfrac kappa 0 have exactly the counts of
  their current settings.
- Tests: `h5/tests/test_p2l_thin_script.py` (selection rule, extension once, script on 2 shapes with `--limit`).
- Outputs: `h5/results/p2l/tune.md`, `tune.json`, `selected.json`.
- Workers fork after the CUDA start-up of the network pass; the workers run numpy only. Python prints a
  DeprecationWarning about fork in a multi-threaded process; the run's checks and counts are unaffected.
