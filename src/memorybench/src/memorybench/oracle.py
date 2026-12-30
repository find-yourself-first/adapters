"""Reference answers from the pinned benchmark, where one exists."""

import json


def uses_judge(subset: str, *, judge_lexeval: bool = False) -> bool:
    if subset.startswith("LexEval-"):
        return judge_lexeval
    return not subset.startswith("Locomo-")


def oracle(info: dict, subset: str | None = None) -> str | None:
    """Never turn a rubric, input paper or checklist into an answer."""
    if subset and subset.startswith(
        ("HelloBench-", "WritingBench-", "NFCats", "IdeaBench")
    ):
        return None
    if subset == "JRE-L":
        return info["pr-abstract"]
    if subset == "LimitGen-Syn":
        return json.dumps({"limitations": [info["ground_truth"]]}, ensure_ascii=False)
    gold = info["golden_answer"]
    if info.get("category") == 5:
        return next(
            key
            for key, value in json.loads(gold).items()
            if "not mentioned" in value.lower()
            or "no information available" in value.lower()
        )
    return gold.split(";")[0].strip() if info.get("category") == 3 else gold
