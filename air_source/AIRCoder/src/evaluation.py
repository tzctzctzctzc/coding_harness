import json
import keyword
import re
from dataclasses import asdict, dataclass, field
from typing import FrozenSet

import editdistance
from nltk.tokenize import RegexpTokenizer

import utils
import os

logger = utils.get_logger()

string_pattern = r'"([^"\\]*(\\.[^"\\]*)*)"|\'([^\'\\]*(\\.[^\'\\]*)*)\''
code_tokenizer = RegexpTokenizer(r"\w+")
IDENTIFIER_REGEX = re.compile("[_a-zA-Z][_a-zA-Z0-9]*")


def compute_EM(target, prediction, language="python"):
    comment_prefix = ""
    if language == "python":
        comment_prefix = "#"
    elif language == "java":
        comment_prefix = "//"

    target_lines = [line.strip() for line in target.splitlines() if line.strip()]
    target_lines = [line for line in target_lines if not line.startswith(comment_prefix)]
    prediction_lines = [line.strip() for line in prediction.splitlines() if line.strip()]
    prediction_lines = [line for line in prediction_lines if not line.startswith(comment_prefix)][: len(target_lines)]
    target_lines_str = "".join(target_lines)
    prediction_lines_str = "".join(prediction_lines)
    prediction_lines_str = prediction_lines_str[: len(target_lines_str)]

    if target_lines_str == prediction_lines_str:
        return 1
    else:
        return 0


def compute_ES(target, prediction, language="python"):
    comment_prefix = ""
    if language == "python":
        comment_prefix = "#"
    elif language == "java":
        comment_prefix = "//"

    target_lines = [line.strip() for line in target.splitlines() if line.strip()]
    target_lines = [line for line in target_lines if not line.startswith(comment_prefix)]
    prediction_lines = [line.strip() for line in prediction.splitlines() if line.strip()]
    prediction_lines = [line for line in prediction_lines if not line.startswith(comment_prefix)][: len(target_lines)]

    target_str = "".join(target_lines)
    prediction_str = "".join(prediction_lines)[: len(target_str)]

    if target_str.strip() == prediction_str.strip():
        return 1

    ES_score = 1 - (editdistance.eval(target_str, prediction_str) / max(len(target_str), len(prediction_str)))

    return ES_score


def get_language_keywords() -> FrozenSet[str]:
    return frozenset(k for k in keyword.kwlist if k != "True" and k != "False")


def is_identifier(token, language="python"):
    return True if IDENTIFIER_REGEX.match(token) and (language is None or token not in get_language_keywords()) else False


def extract_identifiers(source_code, language="python"):
    # the main idea is to remove String from a source code
    # then, tokenize the code to get all words and match with identifier regular expression
    # check if it is a language specific keyword, it not, then it is an identifier
    source_code_without_strings = re.sub(string_pattern, "", source_code)
    _ids = [t for t in code_tokenizer.tokenize(source_code_without_strings) if is_identifier(t, language=language)]
    return _ids


def compute_id_match(pred_ids, target_ids):
    pred_ids = list(set(pred_ids))
    target_ids = list(set(target_ids))
    tp = 0
    fp = 0
    fn = 0
    for pid in pred_ids:
        if pid in target_ids:
            tp += 1
        else:
            fp += 1
    for tid in target_ids:
        if tid not in pred_ids:
            fn += 1
    return tp, fp, fn


def compute_identifier_match(prediction, target, language="python") -> tuple[int, float]:
    comment_prefix = ""
    if language == "python":
        comment_prefix = "#"
    elif language == "java":
        comment_prefix = "//"

    target_lines = [line.strip() for line in target.splitlines() if line.strip()]
    target_lines = [line for line in target_lines if not line.startswith(comment_prefix)]
    prediction_lines = [line.strip() for line in prediction.splitlines() if line.strip()]
    prediction_lines = [line for line in prediction_lines if not line.startswith(comment_prefix)][: len(target_lines)]
    target_lines_str = "".join(target_lines)
    prediction_lines_str = "".join(prediction_lines)
    prediction_lines_str = prediction_lines_str[: len(target_lines_str)]

    pred_ids = extract_identifiers(prediction_lines_str, language=language)
    gt_ids = extract_identifiers(target_lines_str, language=language)
    identifier_em = int(pred_ids == gt_ids)
    id_tp, id_fp, id_fn = compute_id_match(pred_ids, gt_ids)
    id_f1 = 2 * id_tp / (2 * id_tp + id_fp + id_fn) if (2 * id_tp + id_fp + id_fn) != 0 else 0
    return identifier_em, id_f1


@dataclass
class EvaluationItem:
    task_name: str
    EM: float
    ES: float
    identifier_EM: int
    identifier_F1: float


@dataclass
class EvaluationResult:
    count: int
    EM: float = 0
    ES: float = 0
    identifier_EM: float = 0
    identifier_F1: float = 0
    details: list[EvaluationItem] = field(default_factory=list)


def eval_item(item):
    gt = item["groundtruth"]
    pred = item["pred"]
    task_name = item["metadata"]["task_id"]
    EM = compute_EM(target=gt, prediction=pred)
    ES = compute_ES(target=gt, prediction=pred)
    identifier_EM, identifier_F1 = compute_identifier_match(prediction=pred, target=gt)
    result = EvaluationItem(task_name=task_name, ES=ES, EM=EM, identifier_EM=identifier_EM, identifier_F1=identifier_F1)
    return result


def eval(fpath, target_repo=None, task_ids=None):
    logger.info(f"evaluting {fpath}")
    data = utils.load_data(fpath)
    if target_repo is not None:
        data = [item for item in data if item["metadata"]["repository"] == target_repo]
    if task_ids is not None:
        data = [item for item in data if item["metadata"]["task_id"] in task_ids]
    total = len(data)
    result = EvaluationResult(count=total, EM=0.0, ES=0.0, identifier_F1=0.0, identifier_EM=0.0, details=[])

    for item in data:
        gt = item["groundtruth"]
        pred = item["pred"]
        task_name = item["metadata"]["task_id"]
        EM = compute_EM(target=gt, prediction=pred)
        ES = compute_ES(target=gt, prediction=pred)
        identifier_EM, identifier_F1 = compute_identifier_match(prediction=pred, target=gt)
        result.EM += EM
        result.ES += ES
        result.identifier_EM += identifier_EM
        result.identifier_F1 += identifier_F1
        result.details.append(EvaluationItem(task_name=task_name, ES=ES, EM=EM, identifier_EM=identifier_EM, identifier_F1=identifier_F1))

    result.EM /= total
    result.ES /= total
    result.identifier_F1 /= total
    result.identifier_EM /= total
    logger.info("Evaluation completed.")

    logger.info(f"Batch count: {result.count}")
    print(f"\nEM: {result.EM * 100:.2f}; ES: {result.ES * 100:.2f}\nID-EM: {result.identifier_EM * 100:.2f}; ID-F1: {result.identifier_F1 * 100:.2f}")
    result_dict = asdict(result)
    output_path = fpath.replace(".jsonl", "-eval.json").replace(".pkl", "-eval.json")
    output_path = output_path.replace("outputs/", "eval_results/")
    if task_ids is not None:
        output_path = output_path.replace(".json", f"-num_task_{len(task_ids)}.json")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result_dict, f, indent=2)

    return result.EM


if __name__ == "__main__":
    from fire import Fire

    Fire(eval)

    # splits = utils.load_json("datasets/cceval/splits-6_2_2.json")
    # eval('outputs/starcoder2-3b/cceval-DraCo-max_input_length4048.jsonl', target_ids=splits['train'])
    # eval('outputs/starcoder2-3b/cceval-DraCo-max_input_length4048.jsonl', target_ids=splits['val'])
    # eval("outputs/starcoder2-3b/cceval-DraCo-max_input_length8144.jsonl", task_ids=splits["test"])
