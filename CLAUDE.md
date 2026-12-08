# Rules for this fork

## Port work (branch main, phd_work/)

- Upstream baseline: tag `upstream-838bea5`. `master` mirrors upstream, work happens on `main`.
- A parity test (phd_work/parity.py, once it exists) is required for any change that can alter numerical outputs. Not required for provably identical changes (removed aliases, explicit defaults); justify these in port-log.
- Edits to upstream files: minimal, one logical change per commit, prefix [port]/[fix]/[cfg].
- All new code goes into `phd_work/` (prefix [phd]). Do not refactor upstream code.
- Log every encountered error and its fix in phd_work/port-log.md.
- Reference numbers come only from phd_work/paper_reference.md.
- Claude Code commits but never pushes; Wik reviews and pushes.
- Python env: uv, Python 3.12, versions pinned in uv.lock.

## H5 work (branch h5, h5/)

- Work on branch h5. New code goes in h5/ (modules in h5/, scripts in h5/scripts/, tests in h5/tests/, notes of each step in h5/docs/, reports in h5/results/). Commit prefix "h5:".
- Upstream files stay untouched; the parity-test rule for upstream changes still applies.
- csgbox and dexio are imported through h5/_paths.py, never added as dependencies.
- ~/PhD/data and ~/PhD/runs are read-only, except an output root that the task names.
- A port-log entry (phd_work/port-log.md) is needed for an error found and fixed in existing code; not for a test expectation corrected before the commit, and not for a provably identical change.
- Claude Code commits but never pushes; Wik reviews and pushes.
- The task prompt is the specification of each step; where it and this file disagree, ask.
