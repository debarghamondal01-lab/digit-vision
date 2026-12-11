MIN_CONFIDENCE_PCT = 75.0
MIN_MARGIN_PCT = 25.0

def _has_non_digit_shape(tensor_4d) -> bool:
    # Inspect the 28x28 normalized grayscale tensor (1, 28, 28, 1)
    try:
        arr = tensor_4d[0, :, :, 0]
    except Exception:
        return False

    active = arr > 0.20
    rows_idx, cols_idx = active.nonzero()
    if rows_idx.size == 0 or cols_idx.size == 0:
        return False

    r_min, r_max = int(rows_idx.min()), int(rows_idx.max())
    c_min, c_max = int(cols_idx.min()), int(cols_idx.max())
    bbox_h = r_max - r_min + 1
    bbox_w = c_max - c_min + 1
    if bbox_h < 6 or bbox_w < 4:
        return False

    # 1. Detect >= 3 disconnected horizontal ink segments across >= 2 rows (e.g., A/E/H/M/W)
    multi_run_rows = 0
    for r in range(r_min + 1, r_max):
        row_active = active[r]
        runs = 0
        in_run = False
        for val in row_active:
            if val and not in_run:
                runs += 1
                in_run = True
            elif not val and in_run:
                in_run = False
        if runs >= 3:
            multi_run_rows += 1

    if multi_run_rows >= 2:
        return True

    # 2. Detect A-like triangular two-leg + crossbar shape:
    # Narrow peak near top, wide base near bottom, and wide horizontal span in middle band
    top_end = min(r_max + 1, r_min + max(2, bbox_h // 5))
    bot_start = max(r_min, r_max - max(2, bbox_h // 5) + 1)
    mid_start = min(r_max, r_min + max(2, bbox_h // 4))
    mid_end = max(mid_start + 1, r_max - max(2, bbox_h // 5) + 1)

    top_cols = active[r_min:top_end].any(axis=0).nonzero()[0]
    bot_cols = active[bot_start:r_max + 1].any(axis=0).nonzero()[0]
    mid_cols = active[mid_start:mid_end].any(axis=0).nonzero()[0]

    top_span = int(top_cols.max() - top_cols.min() + 1) if top_cols.size > 0 else 0
    bot_span = int(bot_cols.max() - bot_cols.min() + 1) if bot_cols.size > 0 else 0
    mid_span = int(mid_cols.max() - mid_cols.min() + 1) if mid_cols.size > 0 else 0

    if bbox_w >= 10 and top_span <= max(4, int(bbox_w * 0.25)) and bot_span >= max(8, int(bbox_w * 0.70)) and mid_span >= max(7, int(bbox_w * 0.65)):
        return True

# 3. Enclosed upper triangle + two splayed lower legs (catches wide-apex A)
    # Check if middle band has a continuous crossbar while lower band splits into 2 separate legs
    mid_r = r_min + int(bbox_h * 0.55)
    low_r = r_min + int(bbox_h * 0.80)
    if r_min < mid_r < low_r <= r_max:
        def count_runs(row_bool):
            runs, in_run = 0, False
            for v in row_bool:
                if v and not in_run:
                    runs += 1
                    in_run = True
                elif not v and in_run:
                    in_run = False
            return runs

        mid_runs = count_runs(active[mid_r])
        low_runs = count_runs(active[low_r])
        upper_gap_rows = sum(1 for r in range(r_min + 2, mid_r) if count_runs(active[r]) == 2)
        if mid_runs == 1 and low_runs == 2 and upper_gap_rows >= 2 and bot_span >= max(8, int(bbox_w * 0.65)):
            return True

    return False

def check_digit_input(top_conf_pct: float, top_3: list[dict], tensor_4d=None) -> tuple[bool, str]:
    if tensor_4d is not None and _has_non_digit_shape(tensor_4d):
        return False, "Invalid input: please draw digits 0 to 9."
    second_conf_pct = float(top_3[1]["confidence"]) if len(top_3) > 1 else 0.0
    margin_pct = float(top_conf_pct) - second_conf_pct
    if float(top_conf_pct) < MIN_CONFIDENCE_PCT or margin_pct < MIN_MARGIN_PCT:
        return False, "Invalid input: please draw digits 0 to 9."
    return True, ""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import app  # noqa: E402,F401