"""Collect the prespecified comparisons, extension, and gated follow-up in a single result file."""
import json
from prepare import RESULTS
from line_eval import summarize
from member_gate import main as make_gate
from export_pairs import export

def main():
    make_gate("hold","7B")
    base="left_newline"; treatment="left_newline_uses"
    output={
        "primary_1p5B":summarize("hold","1.5B",[base,treatment,"left_newline_api","left_newline_flat"]),
        "contextual_vs_simple_examples_1p5B":summarize("hold","1.5B",["left_newline_flat",treatment]),
        "examples_vs_signatures_1p5B":summarize("hold","1.5B",["left_newline_api",treatment]),
        "real_right_context_1p5B":summarize("hold","1.5B",["fim","fim_uses"]),
        "preregistered_7B_first128":summarize("hold","7B",[base,treatment],limit=128),
        "new_7B_remaining272":summarize("hold","7B",[base,treatment,"left_member_gate"],start=128),
        "gate_vs_evidence_remaining272":summarize("hold","7B",[treatment,"left_member_gate"],start=128),
        "extended_7B_all400":summarize("hold","7B",[base,treatment]),
        "development_1p5B_prefix":summarize("dev","1.5B",[base,treatment,"left","left_native"]),
        "development_1p5B_fim":summarize("dev","1.5B",["fim","fim_uses","fim_native"]),
        "cpu_time":json.loads((RESULTS/"dev_cpu_timing.json").read_text())}
    (RESULTS/"benchmark_result.json").write_text(json.dumps(output,indent=2))
    export()
    for heading,comp in output.items():
        if "metrics" in comp:print(heading,comp["n"],{m:s["correct"] for m,s in comp["metrics"].items()},comp["paired"])
if __name__=="__main__":main()

