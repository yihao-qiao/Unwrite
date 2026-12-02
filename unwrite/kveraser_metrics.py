"""Answer parsing and scoring of KVEraser's needle data, reimplemented from its published code (read, not run).

Source: `parse_answer_numbers` / `score_erased_prediction` of `kveraser/data.py` and the needle branch of
`kveraser/metrics.py`, github.com/Graph-COM/KVEraser at f6209d4d7a34a05c738d2ed9d005ee08808ddfdc (Apache-2.0, licence
text in `third_party/KVEraser-LICENSE`). The functions keep the original logic line by line; `score_prediction` takes
the generated text and the item instead of the dataset path.
"""
import re
from typing import Any, Dict, List


def _list_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in list(value)]


def parse_answer_numbers(response_text: str) -> List[str]:
    return re.findall(r"\d+", response_text or "")


def score_erased_prediction(prediction: List[str], sample: Dict[str, Any]) -> bool:
    return list(prediction) == _list_value(sample["targets"]["erased_answers"])


def score_prediction(text: str, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Exact match of the digit runs of a generation with the answers kept after erasing (no F1 on this data)."""
    prediction = parse_answer_numbers(text)
    return {"parsed_prediction": prediction, "em": bool(score_erased_prediction(prediction, sample)), "f1": None}
