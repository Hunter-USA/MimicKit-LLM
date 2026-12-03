# LLM loop design (`mimickit/llm/loop.py`)

This is the design for the reward-writing loop. The spec in sections 1–5 is the one given when `runs.py` was
extracted, with the decisions made while building `loop.py` written into each section. The notes in section 6
came later and take precedence where they differ. `tests/test_loop.py` covers the behavior described here.

## 1. Inputs

task (location | steering), model, rounds R, candidates per round K, screen_samples, final_samples, rand_seed,
final_seed, num_envs, max_cost (USD), run_name, feedback_mode (designer | oracle).

- **Defaults:** 3 rounds × 4 candidates, `screen_samples` 100M (the length of the `location_v1` runs),
  `final_samples` 1B, `max_cost` $5. At these defaults a loop takes about 6.6 h of screening and 5.5 h for the
  final run.
- **Seeds:** screening runs use `rand_seed`, and the final run uses `final_seed` (default: `rand_seed`).
  - **Convention:** for experiment seed s, run `--rand_seed 1000+s --final_seed s`. Final runs then share seeds
    with the reference runs and the zero-shot runs, and screening uses seeds that no final run uses.
  - If the loop screens and `final_seed == rand_seed`, it prints a warning at startup that the final run repeats
    the screening seed.
- **Example:** `python mimickit/llm/loop.py --task location --model claude-haiku-5-5 --run_name loc_designer_1
  --rand_seed 1001 --final_seed 1`.

## 2. Step 0 (before round 1, in both modes)

1. Generate `check_success` alone from the task text with `generate.generate_success_until_pass`. It retries until
   the check passes `exec_check`'s success-only mode (`run_success_check`):
   - `success_load`;
   - `success`, a `torch.bool [N]`;
   - `success_not_always`;
   - `batch_size`.
2. Print the check, its sha256 hash, and the exec check's `success_frac` with `success_frac_by_group`, so the
   designer can see whether the check is ever true where the task is done (for example on `target_at_root`).
3. **The designer approves it before round 1.** The prompt is `[a]pprove / [r]egenerate / [q]uit`.
   - If the designer rejects it, step 0 runs again, up to `--max_step0_tries` (default 3) tries in all. Each try is
     one `generate_success_until_pass` call in `success/try_<n>/`.
   - Quit saves the state, and the next run shows the same check again.
   - When the loop runs unattended (`--auto_approve`, or stdin isn't a terminal), approval is automatic. The log
     and `state.json` record that the check was accepted without review (`auto_accepted`), and so does the CSV
     row's `success_approval`.
   - If no try passes or every try is rejected, the loop stops with an error. No round starts without a fixed
     check.
4. Save it as `output/loop/<task>/<run_name>/success/success.py`, and record its path and hash in `state.json`.
5. Every candidate gets this check, round 1 included:
   - **In the prompt:** `generate_until_pass(..., success_file=...)` shows the check's source and asks for
     `compute_reward` only.
   - **In the exec check:** the paired mode checks the candidate's reward with this check.
   - **In training:** each env config's `success_code_file` points to it, through
     `runs.train_module(..., success_code_file=...)`.
   - A candidate's own `check_success` is ignored, and a note is logged.
   - The env prints the success file's hash at startup, and `run_info.json` records it as `success_hash` and
     `saved_success_hashes`.
   - A run whose hashes don't match `state.json` is treated as a failed run.

Running step 0 in oracle mode too means the two modes differ only in scoring and feedback, and their
`Llm_Succ_Frac` values stay comparable.

## 3. Each round r = 1..R

1. Generate K candidates with `generate_until_pass`, in parallel.
   - The round 1 prompt is the template, plus the fixed success check, plus the task text.
   - Later rounds also include the best-so-far module's code and its training summary (`summarize.py`), plus one
     line comparing the previous round's candidates with the best so far on the round's score (step 3): final
     `Llm_Succ_Frac` in designer mode, and the yardstick (`Loc_Succ_Rate` or `Steer_Both_Ok_Rate`) in oracle
     mode. That line is built in `loop.py`, not `summarize.py`.
2. For each passing candidate, write an env config: a copy of the task's LLM env YAML, with `task_code_file`
   pointing to the candidate and `success_code_file` to the fixed check. Then train it with `run.py` for
   `screen_samples`. One run at a time (one GPU).
3. Score each run from the final row of its `log.txt`, which is a deterministic test row.
   - **Designer mode:** `Llm_Succ_Frac`, the fixed check from step 0.
   - **Oracle mode:** the hand-written yardstick, `Loc_Succ_Rate` for Location and `Steer_Both_Ok_Rate` for
     Steering.

   A run whose hashes don't match, or whose score is missing or NaN, gets no score.
4. Replace the best so far only if the round's best beats it.
   - The round's best is the highest score, with ties going to the lower candidate number.
   - It replaces the best so far only if it scores strictly higher, so a tie keeps the earlier module.
5. Summarize the best so far's `log.txt` as text feedback for the next round, using `summarize.summarize_run` with
   the loop's mode:
   - the `Rew_*` terms;
   - `Llm_Succ_Frac`;
   - the task and style reward means;
   - the episode length;
   - the fall rate.

   In designer mode the summary names no yardstick column; the fall rate appears under a task-neutral label.
   The comparison line goes through the same allowlist check. The feedback is saved as `round_<r>/feedback.txt`,
   so a resumed round sends the same prompt. If no module has a score yet, the feedback is the comparison line
   and a note that no module has trained successfully yet.

**Cost cap.** `max_cost` covers all generation, step 0 included.
- Once the total reaches it, no new generation starts. Candidates already generated in that round are still
  trained.
- The loop then skips the remaining rounds, records `stopped: "cost_cap"` in `state.json` and the CSV, and goes on
  to the final run with the best so far.

**Zero-shot shortcut (`--rounds 1 --candidates 1`).** There is nothing to compare, so screening would only train
the same module twice.
- The loop skips screening, and the candidate that passes generation becomes the best so far directly.
- `state.json` records `screened: false`, and the CSV's `best_screen_score` and `screen_samples` are empty.
- No seed warning is printed, since there is no screening run.

## 4. After the last round

Do one full run of the best so far for `final_samples` on `final_seed`, saving intermediate models, and append
one row to `output/loop/<task>/results.csv`. There is one file per task, so the yardstick columns stay fixed.

The columns, in order:
- `date, task, run_name, model, feedback_mode, rounds_run, candidates, screen_samples, final_samples, rand_seed,
  final_seed`;
- `template_hash, bank_hash`, so rows can be compared across template and bank versions;
- `success_hash, success_approval`;
- `best_round, best_k, best_hash, best_screen_score`;
- **the final run's `Llm_Succ_Frac` (`final_Llm_Succ_Frac`), side by side with the task's yardstick columns:**
  - location: `Loc_Succ_Rate`, `Loc_Final_Dist`, `Loc_Fall_Rate`;
  - steering: `Steer_Vel_Err`, `Steer_Face_Err_Deg`, `Steer_Both_Ok_Rate`, `Steer_Fall_Rate`;
- `final_status, gen_cost, hours, stopped`.

Rules for the file:
- If an existing file's header differs, the loop stops instead of writing misaligned rows.
- If no candidate ever passed, the row is still written, with `final_status = no_best` and the metric columns
  empty.
- `state.json`'s `csv_written` keeps a rerun from adding a second row.

## 5. State, folders and failures

- **State:** the loop keeps a `state.json`, updated after every step, so it can resume after a crash or reboot.
  It also holds the step-0 success file's path, its hash, and whether it was approved or auto-accepted.
  - Rerunning the same command resumes. A generation is reused if its `record.json` exists, and a training run if
    its `run_info.json` exists (finished or failed). A run that crashed mid-training left no `run_info.json`, so it
    starts over.
  - Rerunning a finished loop changes nothing.
- **`config.json`** records the inputs and the hashes of the template, the task text and the bank. On resume they
  must all match, or the loop stops with "use a new --run_name". Two exceptions:
  - `--rounds` may go up, but only before the final run starts. After that, use a new `--run_name`, so a finished
    loop's final run and CSV row stay as they are. A zero-shot loop can't be extended.
  - `--max_cost` may change at any time. Raising it lets a loop that stopped at the cap go on, if its final run
    hasn't started.
- **Folders:** `output/loop/<task>/<run_name>/` holds:
  - `success/`, with the step-0 generation files and `success.py`;
  - `round_<r>/cand_<k>/`, with the generation files, env config, training output and training stdout log;
  - `final/`;
  - `config.json`, `state.json` and `loop_log.txt`, the console log with timestamps.
- **Failures:** a generation failure, a training failure (a nonzero exit code or a crash) or a hash mismatch is
  recorded in `state.json`, with the tail of the log for training. It never stops the whole loop, and such a
  candidate is never chosen as the best.

## 6. Notes and decisions

- **Template versions:** `output/model_compare/location_v1` was generated with the old template, from before the
  fixed-success text. New comparisons use new run names, such as `location_v2`, and are never added to
  `location_v1`. `compare_models`' `config.json` guard already refuses to mix templates in one run.
- **Summary flags:** revisit the `summarize.py` flag thresholds once runs use a frozen check. In `location_v1`,
  every run's `Llm_Succ_Frac` came from its own `check_success`, so the thresholds weren't tuned on those runs.
- **Deferred:** until these exist, the designer's approval in step 0 is the safeguard against a check that is
  never true where the task is done.
  - A `success_not_never` check against success-example groups that the bank's metadata marks. It would fail only
    when such a group exists, and warn otherwise.
  - **Location:** stationary target-at-root rows in the bank. Only 1 of the 32 `target_at_root` rows is below
    0.1 m/s, so a "within 0.5 m and nearly stopped" check could be false on all of them.
  - **Steering (deferred; designer approval covers it):** set `face_dir` to the character's heading in the
    `on_command` rows, and mark them as a success group. Until then, the designer's approval in step 0 is what
    catches a check that is never true, which would otherwise make designer-mode selection meaningless.
