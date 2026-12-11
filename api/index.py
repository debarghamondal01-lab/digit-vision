MIN_CONFIDENCE_PCT = 65.0
MIN_MARGIN_PCT = 20.0

def check_digit_input(top_conf_pct: float, top_3: list[dict]) -> tuple[bool, str]:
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
