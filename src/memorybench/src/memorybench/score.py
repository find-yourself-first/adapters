"""Native metrics adapted from THUIR/MemoryBench 0b34dc1 (LICENSE-THUIR)."""

import json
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


def verify(info: dict, answer: Path, logs: Path):
    if answer.is_symlink():
        raise ValueError("Expected a regular answer file")
    try:
        response = answer.read_text(encoding="utf-8")
    except FileNotFoundError:
        response = ""
    status = "ok" if response.strip() else "nop"
    score = evaluate(info, response) if status == "ok" else 0.0
    (logs / "score.json").write_text(
        json.dumps({"status": status, "score": score}, allow_nan=False)
    )
    (logs / "reward.txt").write_text(str(score))


if __name__ == "__main__":
    verify(
        json.loads(Path("/tests/reference.json").read_text()),
        Path("/logs/artifacts/answer.txt"),
        Path("/logs/verifier"),
    )
