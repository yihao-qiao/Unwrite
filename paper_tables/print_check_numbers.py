r"""Print the numbers of the appendix mechanism checks that no table carries, and check them against the text.

The paragraph "Hybrid state." of Appendix "Mechanism Checks" quotes the agreement of the record-present and replay
rows with runs from scratch, which ``unwrite/run_hybrid_retraction.py`` stores as ``fresh_check`` at the last probe of
every TOFU context. The paragraph "Recurrent models." quotes the largest logit difference between advancing GLA 340M
token by token and one call, which the first stage of ``unwrite/evaluate_linear_attention_step0.py`` stores in
``probe.json``. Reads (never writes), under `--results` (``paths.py``),

* ``hybrid_tofu_{test,cal}/results.json`` (Qwen3.5-4B-Base, 40 contexts each);
* ``linear_attention_step0_gla340m/probe.json`` (GLA 340M).

The text gives the largest relative difference over the test contexts, rounded to two significant digits; the
calibration contexts are printed as well and must not exceed it. The logit difference of GLA 340M is rounded the same
way.

Usage: ``python paper_tables/print_check_numbers.py --results results``
"""
import json
import logging
from typing import Dict

from paths import RESULTS

logger = logging.getLogger(__name__)

RUNS = RESULTS
QUOTED = {"logits": "7.6e-06", "recurrent": "1.0e-05"}  # Appendix "Hybrid state.", last sentence
QUOTED_STEP = "8.6e-06"  # Appendix "Recurrent models.", first sentence
CONTEXTS = 40


def fresh_maxima(run: str) -> Dict[str, float]:
    """Largest relative difference of the logits and of the recurrent states over both rows and all contexts."""
    payload = json.loads((RUNS / run / "results.json").read_text())
    assert not payload["failures"], run
    checks = [row["fresh_check"] for row in payload["rows"] if row.get("fresh_check")]
    assert len(checks) == CONTEXTS, f"{run}: {len(checks)} fresh checks, expected one per context"
    return {part: max(check[f"{row}_{part}"] for check in checks for row in ("factual", "replay"))
            for part in QUOTED}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test, cal = fresh_maxima("hybrid_tofu_test"), fresh_maxima("hybrid_tofu_cal")
    for part, quoted in QUOTED.items():
        logger.info("Qwen3.5 fresh check, %s: test %.3e, calibration %.3e (text: %s)", part, test[part], cal[part],
                    quoted)
        if f"{test[part]:.1e}" != quoted:
            raise ValueError(f"{part}: the files give {test[part]:.1e}, the text {quoted}")
        assert cal[part] <= test[part], part
    step = json.loads((RUNS / "linear_attention_step0_gla340m" / "probe.json").read_text())
    step = step["full_vs_stepwise_max_logit_diff"]
    logger.info("GLA 340M, stepping against one call: %.3e (text: %s)", step, QUOTED_STEP)
    if f"{step:.1e}" != QUOTED_STEP:
        raise ValueError(f"step probe: the file gives {step:.1e}, the text {QUOTED_STEP}")


if __name__ == "__main__":
    main()
