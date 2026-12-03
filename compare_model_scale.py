"""Compare generator scale and the frozen harness on the same item IDs."""
import argparse
import json

from full_prepare import paths
from full_score import aggregate, eval_metric, get_parser, score_one
from prepare import RESULTS, load_jsonl


def compare(split):
    meta = {r["metadata"]["task_id"]: r for r in load_jsonl(paths("cceval")[0])}
    wanted = list(meta) if split == "full" else json.loads((RESULTS / "larger_panel_ids.json").read_text())["cceval"][split]
    small = {
        "dev": "panel_cceval_dev_chosen_wide.jsonl",
        "confirm": "panel_cceval_confirm_baseline_budget_only_anchor.jsonl",
        "full": "panel_cceval_full_baseline_anchor.jsonl",
    }[split]
    large = f"qwen32_q4km/panel_cceval_{split}_baseline_anchor.jsonl"
    sources = {"7B_F16": small, "32B_Q4_K_M": large}
    by_model = {}
    for model, file in sources.items():
        rows = load_jsonl(RESULTS / file)
        if len(rows) != len(wanted) or {r["id"] for r in rows} != set(wanted):
            raise ValueError(file)
        by_model[model] = {r["id"]: r["predictions"] for r in rows}
    eval_metric.parser = get_parser("python")
    records = []
    for tid in wanted:
        ref = meta[tid]
        metrics = {}
        for model, methods in by_model.items():
            for method in ("baseline", "anchor"):
                em, es = score_one("cceval", tid, methods[tid][method], ref)
                key = "baseline" if model == "32B_Q4_K_M" and method == "baseline" else model + "_" + method
                metrics[key] = dict(em=em, es=es)
        records.append(dict(id=tid, repo=ref["metadata"]["repository"], scores=metrics))
    result = aggregate(records,"cceval")
    result.update(split=split, sources=sources, comparison_reference="32B_Q4_K_M with RLCoder context")
    (RESULTS / f"cc_scale_comparison_{split}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["paired_vs_baseline"]["7B_F16_anchor"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "confirm", "full"])
    compare(p.parse_args().split)

