"""
Training summary for the LLM loop: reads one run's log.txt and writes about 20 lines of plain text
that the LLM reads between rounds.

    python mimickit/llm/summarize.py output/model_compare/location_v1/train/claude-haiku-5-5_s00

Modes:
- designer (the default): the summary shows only the reward terms (Rew_*), the LLM's own success
  check (Llm_Succ_Frac), the task and style reward means, the test episode length and the fall rate.
  The yardstick is kept for final evaluation. The fall rate is the one yardstick column allowed,
  because it says nothing about the target, and it is shown under a task-neutral label.
  check_designer_text enforces this on the finished text.
- oracle: the same summary plus a section with the task's yardstick columns.

What the logged values are (util/logger.py writes a row every iters_per_output iterations):
- Rew_* and Llm_Succ_Frac are per-step means over the test episodes run at that iteration. The
  trackers reset when test mode starts, and base_agent records them right after test_model.
- Task_Reward_Mean and Style_Reward_Mean are means per control step over the training batch.
- Test_Episode_Length is in control steps.

The summary never names the model or the run, so the LLM can't tell whose reward it is reading.
"""

import argparse
import math
import os
import re
import sys

MIMICKIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if (MIMICKIT_DIR not in sys.path):
    sys.path.insert(0, MIMICKIT_DIR)

import llm.runs as run_lib

MODE_DESIGNER = "designer"
MODE_ORACLE = "oracle"
MODES = (MODE_DESIGNER, MODE_ORACLE)

TERM_PREFIX = "Rew_"
SUCC_COL = run_lib.LLM_SUCC_COL
ITER_COL = "Iteration"
SAMPLES_COL = "Samples"
TASK_REW_COL = "Task_Reward_Mean"
STYLE_REW_COL = "Style_Reward_Mean"
EP_LEN_COL = "Test_Episode_Length"

# the only names the LLM sees for these columns
TASK_REW_LABEL = "task reward"
STYLE_REW_LABEL = "style reward"
EP_LEN_LABEL = "episode length"
FALL_LABEL = "fall rate"
FALL_LABEL_LONG = "fall rate (fraction of test episodes ending in a fall)"

# trends, for values on a 0-1 scale (the style reward scales these by max(1, |start|))
FLAT_DELTA = 0.02    # a start-to-end change smaller than this is flat
PEAK_DELTA = 0.05    # a peak this far above both the start and the end is reported as a peak

# flags
HIGH_START = 0.9         # a term this high at the start gives little learning signal
LOW_TERM = 0.05          # a term below this in every row gives almost no signal
SUCC_NEVER = 0.01        # success never above this: check_success may be too strict
SUCC_LOOSE = 0.5         # success this high at the start: check_success may be too loose
TASK_REW_RISE = 0.05     # the task reward rose this much ...
SUCC_STILL = 0.02        # ... while success changed by less than this
SUCC_DROP = 0.05         # success fell this far from its peak
FALL_HIGH = 0.1          # final fall rate at or above this
EP_LEN_SHORT = 0.9       # final episode length under this fraction of the limit
STYLE_DROP = 0.1         # style reward fell by more than this fraction

MAX_SUCC_POINTS = 6      # Llm_Succ_Frac series: at most this many points, first and last included
MAX_LISTED_ITERS = 8     # list every logged iteration only up to this many rows

# MimicKit's header style: capitalized words joined by underscores, like Loc_Succ_Rate
_COL_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")


#####################################################################
###=============================public============================###
#####################################################################

def summarize_run(run_dir, task=None, mode=MODE_DESIGNER):
    """
    Summarizes the log.txt in run_dir. The task is the argument, else run_info.json's "task", else
    the task whose fall column is in the log header.
    """
    rows = run_lib.read_log(run_dir)
    if (task is None):
        task = _find_task(run_dir, rows)
    max_ep_steps, control_freq = read_episode_limit(run_dir)
    return summarize_rows(rows, task, mode=mode, max_ep_steps=max_ep_steps, control_freq=control_freq)

def summarize_rows(rows, task, mode=MODE_DESIGNER, max_ep_steps=None, control_freq=None):
    """
    rows are run_lib.read_log rows. max_ep_steps is the episode limit in control steps and
    control_freq the control steps per second; either can be None.
    """
    if (mode not in MODES):
        raise ValueError("unknown mode {!r}, expected one of {}".format(mode, ", ".join(MODES)))
    t = run_lib.get_task(task)

    allowed = _allowed_rows(rows, t["fall_col"])
    term_cols = _term_cols(rows)

    if (len(allowed) == 0):
        text = "Training summary for the current reward: log.txt has no logged rows yet, so there is nothing to summarize."
    else:
        lines = _summary_lines(allowed, term_cols, t["fall_col"], max_ep_steps, control_freq)
        if (mode == MODE_ORACLE):
            lines += [""] + _oracle_lines(rows, t["yardstick"])
        text = "\n".join(lines)

    if (mode == MODE_DESIGNER):
        check_designer_text(text, term_cols)
    return text

def check_designer_text(text, term_cols=None):
    """
    Raises ValueError if the text names a log column the designer-mode LLM may not see. The only
    column names allowed are Llm_Succ_Frac and the reward terms: the given term_cols, or any Rew_*
    name if term_cols is None. Everything else in the header style is refused, so a yardstick
    column added later can't slip into the prompt.
    """
    bad = []
    for tok in _COL_TOKEN_RE.findall(text):
        if (tok == SUCC_COL):
            continue
        if (term_cols is None and tok.startswith(TERM_PREFIX)):
            continue
        if (term_cols is not None and tok in term_cols):
            continue
        if (tok not in bad):
            bad.append(tok)
    if (len(bad) > 0):
        raise ValueError("designer-mode summary names columns outside the allowlist: {}".format(", ".join(bad)))
    return

def read_episode_limit(run_dir):
    # (episode limit in control steps, control steps per second) from the run's saved configs,
    # or (None, None) if they can't be read
    run_dir = run_lib.abs_path(run_dir)
    if (os.path.isfile(run_dir)):
        run_dir = os.path.dirname(run_dir)
    ep_len = _read_yaml_number(os.path.join(run_dir, "env_config.yaml"), "episode_length")
    freq = _read_yaml_number(os.path.join(run_dir, "engine_config.yaml"), "control_freq")
    if (ep_len is None or freq is None or freq <= 0):
        return None, None
    return int(round(ep_len * freq)), freq


#####################################################################
###============================summary============================###
#####################################################################

def _summary_lines(rows, term_cols, fall_col, max_ep_steps, control_freq):
    its = [_iter_of(r, i) for i, r in enumerate(rows)]
    i_start, i_mid, i_end = _pick_rows(its)
    n = len(rows)

    lines = []
    head = "Training summary for the current reward: {} iterations".format(its[-1])
    samples = rows[-1].get(SAMPLES_COL, math.nan)
    if (_ok(samples)):
        head += ", {:.1f}M samples".format(samples / 1e6)
    lines.append(head + ".")

    if (n <= MAX_LISTED_ITERS):
        where = "log.txt rows at iteration{} {}.".format("" if n == 1 else "s", ", ".join(str(i) for i in its))
    else:
        where = "log.txt has {} rows, from iteration {} to {}.".format(n, its[0], its[-1])
    if (n >= 3):
        where += " Start = {}, middle = {}, end = {}.".format(its[i_start], its[i_mid], its[i_end])
    elif (n == 2):
        where += " Start = {}, end = {}.".format(its[i_start], its[i_end])
    lines.append(where)

    # reward terms
    lines.append("")
    if (len(term_cols) > 0):
        lines.append("Reward terms (mean per step over the test episodes, each in [0, 1]):")
        w = max(len("term"), max(len(c) for c in term_cols)) + 2
        lines.append("  " + "term".ljust(w) + "{:>7}{:>8}{:>8}  trend".format("start", "middle", "end"))
        for c in term_cols:
            vals = _col(rows, c)
            lines.append("  " + c.ljust(w) + "{:>7}{:>8}{:>8}  {}".format(
                _fmt(vals[i_start]), _fmt(vals[i_mid]) if i_mid is not None else "-", _fmt(vals[i_end]),
                _trend(its, vals)))
    else:
        lines.append("Reward terms: none logged.")

    # success
    lines.append("")
    succ = _col(rows, SUCC_COL)
    lines.append("{} (fraction of test steps where your check_success is true):".format(SUCC_COL))
    if (any(_ok(v) for v in succ)):
        pts = ", ".join("{} @{}".format(_fmt(succ[i]), its[i]) for i in _spaced(n, MAX_SUCC_POINTS))
        lines.append("  " + pts + ": " + _trend(its, succ))
    else:
        lines.append("  not logged")

    # training batch and test episodes
    lines.append("")
    lines.append("Training batch (mean per control step):")
    task_rew = _col(rows, TASK_REW_COL)
    style_rew = _col(rows, STYLE_REW_COL)
    style_scale = max(1.0, abs(style_rew[i_start])) if _ok(style_rew[i_start]) else 1.0
    lines.append("  {:<15}{}  {}".format(TASK_REW_LABEL, _arrow(task_rew, i_start, i_mid, i_end, 3),
                                          _trend(its, task_rew)))
    lines.append("  {:<15}{}  {}".format(STYLE_REW_LABEL, _arrow(style_rew, i_start, i_mid, i_end, 3),
                                          _trend(its, style_rew, scale=style_scale)))

    lines.append("Test episodes:")
    ep_len = _col(rows, EP_LEN_COL)
    limit = ""
    if (max_ep_steps is not None):
        limit = " of {} steps".format(max_ep_steps)
        if (control_freq):
            limit += " ({:g} s)".format(max_ep_steps / control_freq)
    lines.append("  {:<15}{}{}".format(EP_LEN_LABEL, _arrow(ep_len, i_start, i_mid, i_end, 1), limit))
    fall = _col(rows, fall_col)
    lines.append("  {}: {}".format(FALL_LABEL_LONG, _arrow(fall, i_start, i_mid, i_end, 3)))

    # flags
    lines.append("")
    flags = _flags(rows, its, term_cols, fall_col, max_ep_steps)
    if (len(flags) == 0):
        lines.append("Flags: none")
    else:
        lines.append("Flags:")
        lines += ["- " + f for f in flags]
    return lines

def _flags(rows, its, term_cols, fall_col, max_ep_steps):
    flags = []
    n = len(rows)

    for c in term_cols:
        vals = _col(rows, c)
        fin = [v for v in vals if _ok(v)]
        if (len(fin) == 0):
            continue
        if (fin[0] >= HIGH_START):
            flags.append("{} is already >= {:g} at the start, so it gives little learning signal.".format(c, HIGH_START))
        if (max(fin) < LOW_TERM):
            flags.append("{} stays below {:g} in every logged row (max {}), so it gives almost no signal to learn from.".format(
                c, LOW_TERM, _fmt(max(fin))))

    succ = _finite_pts(its, _col(rows, SUCC_COL))
    if (len(succ) > 0):
        s_start, s_end = succ[0][1], succ[-1][1]
        peak_it, s_peak = max(succ, key=lambda p: p[1])
        if (s_peak <= SUCC_NEVER):
            flags.append("{} never rises above {:g} (max {}): check_success may be too strict, or the policy never gets there.".format(
                SUCC_COL, SUCC_NEVER, _fmt(s_peak)))
        if (s_start >= SUCC_LOOSE):
            flags.append("{} is already {} at the start: check_success may be too loose to tell good behavior from bad.".format(
                SUCC_COL, _fmt(s_start)))
        task = _finite_pts(its, _col(rows, TASK_REW_COL))
        if (len(task) >= 2 and len(succ) >= 2):
            t_start, t_end = task[0][1], task[-1][1]
            if (t_end - t_start >= TASK_REW_RISE and abs(s_end - s_start) < SUCC_STILL):
                flags.append("The {} rose ({} -> {}) but {} stayed flat ({} -> {}): the reward may favor something other than success.".format(
                    TASK_REW_LABEL, _fmt(t_start), _fmt(t_end), SUCC_COL, _fmt(s_start), _fmt(s_end)))
        if (len(succ) >= 2 and s_peak - s_end >= SUCC_DROP and peak_it != succ[-1][0]):
            flags.append("{} peaked at {} at iteration {}, then fell to {}.".format(
                SUCC_COL, _fmt(s_peak), peak_it, _fmt(s_end)))

    fall = _finite_pts(its, _col(rows, fall_col))
    if (len(fall) > 0 and fall[-1][1] >= FALL_HIGH):
        flags.append("The {} ends at {}: the character falls in many test episodes.".format(FALL_LABEL, _fmt(fall[-1][1])))
    ep_len = _finite_pts(its, _col(rows, EP_LEN_COL))
    if (max_ep_steps is not None and len(ep_len) > 0 and ep_len[-1][1] < EP_LEN_SHORT * max_ep_steps):
        flags.append("Test episodes end early (mean {:.1f} of {} steps): the character is falling before the time limit.".format(
            ep_len[-1][1], max_ep_steps))

    style = _finite_pts(its, _col(rows, STYLE_REW_COL))
    if (len(style) >= 2 and style[0][1] > 0 and style[-1][1] < (1.0 - STYLE_DROP) * style[0][1]):
        flags.append("The {} fell from {} to {}: the motion may be getting less natural.".format(
            STYLE_REW_LABEL, _fmt(style[0][1]), _fmt(style[-1][1])))

    # data problems, named only by allowed column names or plain labels
    labels = [(SUCC_COL, SUCC_COL), (TASK_REW_COL, TASK_REW_LABEL), (STYLE_REW_COL, STYLE_REW_LABEL),
              (EP_LEN_COL, EP_LEN_LABEL), (fall_col, FALL_LABEL)]
    missing = [label for col, label in labels if all(col not in r for r in rows)]
    if (len(missing) > 0):
        flags.append("Not in log.txt: {}.".format(", ".join(missing)))
    if (len(term_cols) == 0):
        flags.append("log.txt has no reward-term columns, so the terms can't be shown.")
    bad = [label for col, label in [(c, c) for c in term_cols] + labels
           if any(col in r and not _ok(r[col]) for r in rows)]
    if (len(bad) > 0):
        flags.append("Some logged values are missing or not numbers: {}.".format(", ".join(bad)))
    if (n < 2):
        flags.append("Only one logged row, so there are no trends yet.")
    return flags

def _oracle_lines(rows, yardstick):
    its = [_iter_of(r, i) for i, r in enumerate(rows)]
    i_start, i_mid, i_end = _pick_rows(its)
    lines = ["Yardstick (oracle mode):"]
    w = max(len(c) for c in yardstick) + 2
    for c in yardstick:
        lines.append("  " + c.ljust(w) + _arrow(_col(rows, c), i_start, i_mid, i_end, 3))
    return lines


#####################################################################
###============================helpers============================###
#####################################################################

def _allowed_rows(rows, fall_col):
    # every row cut down to the designer allowlist, before anything else reads it
    keep = {ITER_COL, SAMPLES_COL, SUCC_COL, TASK_REW_COL, STYLE_REW_COL, EP_LEN_COL, fall_col}
    return [{k: v for k, v in r.items() if (k in keep or k.startswith(TERM_PREFIX))} for r in rows]

def _term_cols(rows):
    cols = []
    for r in rows:
        for k in r:
            if (k.startswith(TERM_PREFIX) and k not in cols):
                cols.append(k)
    return cols

def _find_task(run_dir, rows):
    info = run_lib.read_run_info(run_dir) if os.path.isdir(run_lib.abs_path(run_dir)) else None
    if (info is not None and info.get("task") in run_lib.TASKS):
        return info["task"]
    header = set(rows[0].keys()) if (len(rows) > 0) else set()
    found = [name for name, t in run_lib.TASKS.items() if t["fall_col"] in header]
    if (len(found) == 1):
        return found[0]
    raise ValueError("can't tell the task of {}; pass task= (one of {})".format(run_dir, ", ".join(sorted(run_lib.TASKS))))

def _read_yaml_number(path, key):
    if (not os.path.isfile(path)):
        return None
    with open(path, "r", encoding="utf-8") as f:
        m = re.search(r"^{}:\s*([-+0-9.eE]+)".format(re.escape(key)), f.read(), re.MULTILINE)
    if (m is None):
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None

def _iter_of(row, i):
    v = row.get(ITER_COL, math.nan)
    return int(v) if _ok(v) else i

def _pick_rows(its):
    # indices of the start, middle and end rows; middle is None with fewer than 3 rows
    n = len(its)
    if (n < 3):
        return 0, None, n - 1
    target = 0.5 * (its[0] + its[-1])
    inner = range(1, n - 1)
    mid = min(inner, key=lambda i: (abs(its[i] - target), -i))  # ties go to the later row
    return 0, mid, n - 1

def _spaced(n, k):
    # at most k evenly spaced indices into n rows, first and last included
    if (n <= k):
        return list(range(n))
    return sorted(set(int(round(j * (n - 1) / (k - 1))) for j in range(k)))

def _col(rows, c):
    return [r.get(c, math.nan) for r in rows]

def _finite_pts(its, vals):
    return [(i, v) for i, v in zip(its, vals) if _ok(v)]

def _trend(its, vals, scale=1.0):
    pts = _finite_pts(its, vals)
    if (len(pts) < 2):
        return "n/a"
    start, end = pts[0][1], pts[-1][1]
    peak_it, peak = max(pts, key=lambda p: p[1])
    if (peak - start >= PEAK_DELTA * scale and peak - end >= PEAK_DELTA * scale):
        return "peaked at iteration {}, then fell".format(peak_it)
    d = end - start
    if (abs(d) < FLAT_DELTA * scale):
        return "flat"
    return "rose" if (d > 0) else "fell"

def _arrow(vals, i_start, i_mid, i_end, digits):
    idx = [i_start] + ([i_mid] if i_mid is not None else []) + ([i_end] if i_end != i_start else [])
    return " -> ".join(_fmt(vals[i], digits) for i in idx)

def _fmt(v, digits=3):
    return "{:.{}f}".format(v, digits) if _ok(v) else "n/a"

def _ok(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


#####################################################################
###==============================cli==============================###
#####################################################################

def main(argv):
    parser = argparse.ArgumentParser(description="Summarize a training run's log.txt for the LLM loop.")
    parser.add_argument("run_dir", help="a run folder (or its log.txt)")
    parser.add_argument("--task", choices=sorted(run_lib.TASKS), default=None,
                        help="default: run_info.json's task, else inferred from the log header")
    parser.add_argument("--mode", choices=MODES, default=MODE_DESIGNER)
    parser.add_argument("--out", default=None, help="write the summary here instead of printing it")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    if (os.path.isfile(run_lib.abs_path(run_dir))):
        run_dir = os.path.dirname(run_lib.abs_path(run_dir))
    text = summarize_run(run_dir, task=args.task, mode=args.mode)

    if (args.out is None):
        print(text)
    else:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
