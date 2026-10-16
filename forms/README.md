# Form sets

The two multi-field decision sets used in the paper, in the same task format that
`pyes_search.evaluate` reads:

    python -m pyes_search.evaluate --model qwen3.8-27b --tasks forms/heldout_forms.jsonl \
        --method bp --rounds 1 --out results/27b-forms-bp1

| file | tasks | blanks | what it is |
|---|---|---|---|
| `dev_forms.jsonl` | 68 | 198 | "dev forms": tasks earlier experiments had already used |
| `heldout_forms.jsonl` | 68 | 221 | "held-out forms": tasks no earlier experiment had used |
| `*.provenance.jsonl` | | | per task: category, source suite and id, split, prior exposure, label provenance |

Each task is a short form with 2–4 blanks. Every blank is a typed decision with a fixed list
of options: a multiple-choice question (`choice`) or a yes/no question (`noul`). A task counts
as correct only when every blank matches the gold answer.

## Where the tasks come from

Both sets are drawn from claim-eval-v2, a pool of 5,657 typed-decision tasks
(9,791 answer fields) that was frozen before any model was evaluated on it.
Each task in that pool carries a split (development, validation, holdout) and a
`prior_exposure` flag. The flag is true when an earlier local experiment had already selected
the task or another task in its scenario cluster.

The two sets use the same rule, with opposite exposure flags: take the development and
validation tasks with two to four blanks, in pool order.

- **Held-out forms** take every such task with `prior_exposure = false`: 68 tasks, all written
  for this project. There are 40 agent-trace quality judgments, 23 code-compression tasks
  (which candidate rewrite is the shortest semantics-preserving replacement, and is a given
  candidate equivalent to the original) and 5 computer-use action decisions. Blanks per task:
  4 (40 tasks), 2 (23), 3 (5). Option lists have 2–10 entries, and every task has at most 700
  complete assignments.
- **Dev forms** take the first 68 such tasks with `prior_exposure = true`. 41 are spreadsheet
  fills derived from SpreadsheetBench, where each blank is a cell value chosen from a finite
  candidate list. The other 27 were written for this project: 10 code-compression, 10
  computer-use, 6 safety and 1 trace-quality task. Blanks per task: 2 (26 tasks), 3 (22),
  4 (20). Option lists have 2–10 entries, and 64 of the 68 tasks have at most 2,048 complete
  assignments.

## Why the dev set is not a clean test

Every dev task had been selected by earlier experiments in this project, and those
experiments reported results on this set, so choices made during development may reflect it.
Its numbers are therefore development evidence. The held-out set was untouched until 2026-09-23. It has since been used
repeatedly as a confirmation set, so it is the fairer test but not a pristine holdout.

## Labels

Gold answers are the pool's `expected` values. For the 41 spreadsheet tasks they come from
SpreadsheetBench's expert-reviewed golden workbooks. All other labels were written for this
project and have not been independently validated. `label_provenance` in the provenance files
records the source and a short rationale for each task.

## License

The 41 tasks whose source is `claim/spreadsheetbench` in `dev_forms.jsonl` are derived from
[SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench/tree/49b73a94775fb489063f60ca1865e3a650079a79)
(verified archive on [Hugging Face](https://huggingface.co/datasets/KAKA22/SpreadsheetBench/tree/ab0b742b0fc95b946f212d80ac7771b5531272e4))
and are distributed under its license, CC BY-SA 4.0. Everything else in this directory is
covered by the repository's Apache 2.0 license.
