# Commit hash map (history rewrite, 2026-12-16)

On 2026-12-16 the git history was rewritten with `git filter-branch --msg-filter`
to remove a `Co-Authored-By` trailer from commit messages. **Only commit messages
changed**: every commit's file tree, author and date are identical to before
(checked with `git diff` between the old and new tips, which was empty). Because a
commit hash covers its message and its parent, every commit after the first two
received a new hash.

Records written before the rewrite still contain the old hashes. These records are
left as written: run manifests (`outputs/**/manifest.json`), `outputs/results.csv`,
`outputs/supplement_80k/results.csv`, `outputs/report_numbers.json`,
`outputs/env_info.json`, and the logs in `docs/`. Use the table below to find the
matching commit in the current history.

| Old hash | New hash | Commit |
|---|---|---|
| dfe6552 | dfe6552 | initial plan |
| 4a5121b | 4a5121b | initial code |
| 1db404b | 82fd5db | Fix Windows eval and make runs reproducible (smoke test) |
| 8555a80 | 9516628 | Add offline held-out evaluation; use 40k training steps |
| df0052f | 609f519 | Record environment at the experiment commit |
| b4de2a4 | 4008482 | Keep configs and compact logs in git; record episode lengths |
| a760ca5 | 1d4e109 | Random per-seed subsets, 200-episode test set, checkpoint evals, parallel eval (**pre-registration**) |
| b9fdd50 | 671fb87 | Record environment at the experiment commit |
| 069451f | 9d980a6 | Opt every launcher out of Windows power throttling (`env_info.json`) |
| 3caa468 | b68d450 | Record environment at the experiment commit (**main runs**) |
| 2df056d | bf5e815 | Add pre-registered analysis and figures; record post-run checks |
| 92d25bc | aefaf0b | Main experiment results: 15 runs, aggregate tables, analysis, figures |
| 89786d7 | e61cb9b | Add post-hoc 80k supplement for N=196 (**supplement runs**) |
| f6e12c0 | 9b622d8 | Supplement results: N=196 trained to 80k steps |
| de4d188 | 9ed504b | Add first draft of the report (NeurIPS format, LaTeX) |
| e41b98a | b394180 | Address report review: seed-aware comparisons, softened claims, AI statement |

The report (`report/main.tex`, Appendix A) cites the new hashes.
