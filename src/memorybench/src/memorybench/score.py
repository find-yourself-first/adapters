"""Native metrics adapted from THUIR/MemoryBench 0b34dc1 (LICENSE-THUIR)."""

import importlib
import json
import os
import re
import stat
import string
import sys
from collections import Counter
from pathlib import Path

import jieba
import numpy as np
import regex
from nltk.stem import PorterStemmer
from rouge import Rouge

ps = PorterStemmer()


def normalize_zh_answer(s):
    """Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))


def eval_rougel(response: str, golden: str) -> float:
    pred = " ".join(list(jieba.cut(normalize_zh_answer(response), cut_all=False)))
    ans = " ".join(list(jieba.cut(normalize_zh_answer(golden), cut_all=False)))
    rouge = Rouge()
    # rouge 1.0.1 reconstructs LCS recursively. Use the same limit in native runs.
    sys.setrecursionlimit(max(20000, sys.getrecursionlimit()))
    try:
        return rouge.get_scores([pred], [ans], avg=True)["rouge-l"]["f"]
    except ValueError:
        return 0.0


def f1(prediction, ground_truth):
    predictions = [p.strip() for p in prediction.split(",")]
    ground_truths = [g.strip() for g in ground_truth.split(",")]
    return np.mean(
        [
            max([f1_score(prediction, gt) for prediction in predictions])
            for gt in ground_truths
        ]
    )


def normalize_answer(s):

    s = s.replace(",", "")

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the|and)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = [ps.stem(w) for w in normalize_answer(prediction).split()]
    ground_truth_tokens = [ps.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def get_cat_5_answer(model_prediction, answer_key):
    answer_key = json.loads(answer_key)

    model_prediction = model_prediction.strip().lower()
    if len(model_prediction) == 1:
        if "a" in model_prediction:
            return answer_key["a"]
        else:
            return answer_key["b"]
    elif len(model_prediction) == 3:
        if "(a)" in model_prediction:
            return answer_key["a"]
        else:
            return answer_key["b"]
    else:
        return model_prediction


def evaluate(info: dict, response: str) -> float:
    answer = info["golden_answer"]
    if "category" not in info:
        return eval_rougel(response, answer)
    category = info["category"]
    if category == 5:
        result = get_cat_5_answer(response, answer).lower()
        return float("no information available" in result or "not mentioned" in result)
    if category == 1:
        return float(f1(response.strip(), answer))
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category in (2, 3, 4):
        return f1_score(response.strip(), answer)
    raise ValueError(category)


# THUIR/MemoryBench llm-as-judge @ 29e1012, installed by Dockerfile.judge.
# Import only a fixed set of upstream classes. Do not import a dataset module
# selected by the agent's output.
JUDGES = {
    "DialSim": "DialSim",
    "HelloBench": "HelloBench",
    "IdeaBench": "IdeaBench",
    "JRE-L": "JRE_L",
    "JuDGE": "JuDGE",
    "LexEval": "LexEval",
    "LimitGen": "LimitGen",
    "NFCats": "NFCats",
    "WritingBench": "WritingBench",
    "WritingPrompts": "WritingPrompts",
}


def _build_judge(subset):
    family = "JRE-L" if subset == "JRE-L" else subset.split("-")[0]
    class_name = JUDGES[family] + "_Dataset"
    module = importlib.import_module("src.dataset." + family)
    dataset = getattr(module, class_name)

    class SingleCase(dataset):
        # This verifier already has the full question and reference. Do not
        # re-download a dataset or expose unrelated test cases in the image.
        def _load_data(self):
            return {"train": [], "test": []}

    evaluator = (
        SingleCase() if family == "IdeaBench" else SingleCase(dataset_name=subset)
    )
    return module, evaluator


def _short_judge(module, evaluator, query, info, response):
    # DialSim and NFCats quietly convert exhausted parses to a numeric score.
    # Preserve the prompts, but only accept a complete NFCats rating.
    if evaluator.dataset_name.startswith("DialSim-"):
        gold = info["golden_answer"]
        if response.strip().lower() in (
            gold.lower().strip(),
            gold.lower().strip() + ".",
        ):
            return 1.0
        system = module.SYS_PROMPT
        prompt = (
            module.USER_PROMPT.replace("<<<QUESTION>>>", query)
            .replace("<<<TRUEANSWER>>>", gold)
            .replace("<<<PREDICTION>>>", response)
        )
    else:
        system = "You are a helpful assistant."
        prompt = module.prompt_template.format(query, response)
    for _ in range(3):
        result = evaluator.openai_model.generate_response(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if not isinstance(result, str):
            continue
        if evaluator.dataset_name == "NFCats":
            match = re.fullmatch(
                r"(?:###Score of the answer:\s*)?([1-5])", result.strip()
            )
            if match:
                return int(match[1]) / 5.0
        else:
            value = result.strip().lower()
            if value in {"correct", "wrong", "correct.", "wrong."}:
                return float(value.startswith("correct"))
    raise ValueError("Judge produced no valid rating")


class _ChecklistJudge:
    """Validate each raw HelloBench reply inside upstream's three attempts.

    Upstream retains the last parsed list even if the ID checks failed, then
    converts booleans and strings to numbers. Reject before either can happen.
    """

    def __init__(self, model, checklist):
        self.model = model
        self.ids = {item["checklist_id"] for item in checklist}
        if (
            not self.ids
            or len(self.ids) != len(checklist)
            or any(type(key) is not int for key in self.ids)
        ):
            raise ValueError("Invalid reference checklist")

    def generate_response(self, *args, **kwargs):
        raw = self.model.generate_response(*args, **kwargs)
        items = json.loads(raw)
        if not isinstance(items, list) or len(items) != len(self.ids):
            raise ValueError("Invalid checklist size")
        remaining = self.ids.copy()
        for item in items:
            if not isinstance(item, dict):
                raise TypeError("Expected a checklist item")
            index = item.get("checklist_id")
            score = item.get("evaluation_score")
            if type(index) is not int or index not in remaining:
                raise ValueError("Unexpected or duplicate checklist ID")
            remaining.remove(index)
            if type(score) not in (int, float) or score not in (0, 0.25, 0.5, 0.75, 1):
                raise ValueError("Invalid checklist score")
            if "reason" not in item:
                raise ValueError("Missing checklist reason")
            if not isinstance(item["reason"], str):
                raise TypeError("Expected a string checklist reason")
        return raw


def judge(reference: dict, response: str) -> float:
    for name in ("EVALUATE_MODEL", "EVALUATE_BASE_URL", "EVALUATE_API_KEY"):
        if not os.environ.get(name, "").strip():
            raise RuntimeError(f"Missing verifier setting: {name}")
    subset = reference["judge_subset"]
    module, evaluator = _build_judge(subset)
    query, info = reference["input_prompt"], reference["info"]
    if subset == "NFCats" or subset.startswith("DialSim-"):
        return _short_judge(module, evaluator, query, info, response)
    if subset.startswith("HelloBench-"):
        evaluator.openai_model = _ChecklistJudge(
            evaluator.openai_model, info["checklist"]
        )
    metrics = evaluator.evaluate_single(query, info, response)
    if evaluator._contains_judge_error(metrics) or metrics.get(
        "semantic_alignment_error"
    ):
        raise RuntimeError("Upstream judge failed")
    value = metrics["llm_judge_score"]
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Invalid judge reward")
    return float(value)


def _valid_limitations(response: str) -> bool:
    """Check LimitGen's input format before upstream starts judge calls."""
    block = re.search(r"```json\n(.*?)\n```", response, re.DOTALL)
    try:
        parsed = json.loads(block[1] if block else response)
    except (ValueError, RecursionError):
        return False
    if not isinstance(parsed, dict):
        return False
    limits = parsed.get("limitations")
    if isinstance(limits, str):
        limits = [limits]
    # Only the first three entries are consumed by the upstream evaluator.
    return (
        isinstance(limits, list)
        and bool(limits)
        and all(isinstance(text, str) and text.strip() for text in limits[:3])
    )


def _read_answer(answer: Path) -> tuple[str, str]:
    try:
        if not stat.S_ISREG(answer.lstat().st_mode):
            return "invalid", ""
        response = answer.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "nop", ""
    except (UnicodeDecodeError, PermissionError, NotADirectoryError):
        return "invalid", ""
    return ("ok" if response.strip() else "nop"), response


def verify(info: dict, answer: Path, logs: Path):
    # Delete previous results before any operation that could fail. Genuine
    # reference, judge and filesystem failures must not look like valid zeros.
    reward = logs / "reward.txt"
    details = logs / "score.json"
    reward.unlink(missing_ok=True)
    details.unlink(missing_ok=True)
    status, response = _read_answer(answer)
    if (
        status == "ok"
        and info.get("judge_subset") == "LimitGen-Syn"
        and not _valid_limitations(response)
    ):
        status = "invalid"
    score = 0.0
    if status == "ok":
        if "judge_subset" in info:
            score = judge(info, response)
        else:
            score = evaluate(info, response)
    details.write_text(json.dumps({"status": status, "score": score}, allow_nan=False))
    reward.write_text(str(score))


if __name__ == "__main__":
    sys.path.insert(0, "/opt/memorybench")
    verify(
        json.loads(Path("/tests/reference.json").read_text()),
        Path("/logs/artifacts/answer.txt"),
        Path("/logs/verifier"),
    )
