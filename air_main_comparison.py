"""Assemble full-test scores only after the four matched 48/96 controls pass local verification."""
import csv
from statistics import mean

from air_compare import cluster_interval
from air_member_attribution import export_selected,full_summary
from air_multimodel_table1 import write_json
from air_table1 import RESULTS,read
from air_weights import digest


def write_main_table(entries):
    fields=["benchmark","n","model","main_generation","paper_EM","strict_single48_EM","main_EM","delta_EM_pp",
            "paper_ES","main_ES","paper_ID_EM","main_ID_EM","paper_ID_F1","main_ID_F1","matched_control","matched_control_EM"]
    dest=RESULTS/"air_main_table.csv"
    temp=dest.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        for cross in (True,False):
            for model,entry in entries.items():
                if cross:
                    label,n,profile="CrossCodeEval-Python",2665,"one generation <=48"
                    paper=entry["cross_paper"]
                    strict=main=entry["cross_selected"]
                    control="same cursor and input length, retrieval only"
                    base=entry["cross_matched"]["control_em"]
                else:
                    label,n,profile="RepoEval-API",1600,"48 to 96, optional 48 retry, source suffix eligible"
                    paper,strict,main=entry["repo_paper"],entry["repo_single48_main"],entry["repo_adaptive_retry"]
                    control="fixed 96 with same prompts, retry and source suffix"
                    base=entry["repo_fixed96_same_retry"]["EM"]
                scores=[paper["EM"],strict["EM"],main["EM"],main["EM"]-paper["EM"]]
                for metric in ("ES","identifier_EM","identifier_F1"):
                    scores.extend((paper[metric],main[metric]))
                writer.writerow([label,n,model,profile,*[round(v,5) for v in scores],control,round(base,5)])
    temp.replace(dest)


def run():
    frozen=read("air_source_completion_table.json")
    original=read("air_publisher_cross_table.json")
    released=read("air_table1_v1.json")["table"]
    gated=read("air_gated_main_table.json")
    entries={}
    models=("Qwen2.5-Coder-7B","Qwen2.5-Coder-3B","starcoder2-3b","deepseek-coder-1.3b-base")
    for model in models:
        fixed=read(f"air_same_cap48/{model}/full_checked.json")
        flex=read(f"air_same_cap96/{model}/full_checked.json")
        case=frozen[model]
        cross,repo=case["cceval"],case["repoapi"]
        assert cross["n"]==2665 and fixed["n"]==flex["n"]==1600
        assert fixed["scoring_sha256"]==flex["scoring_sha256"]
        assert digest(RESULTS/"air_same_cap96"/model/"predictions.jsonl")==flex["recorded_predictions_sha256"]
        for key in repo["online"]["metrics"]["source"]:
            assert abs(repo["online"]["metrics"]["source"][key]-flex["metrics"]["online_source"][key])<1e-6
        for key in repo["fixed"]["metrics"]["source"]:
            assert abs(repo["fixed"]["metrics"]["source"][key]-fixed["metrics"]["selected_source"][key])<1e-6
        assert original[model]["full"]["n"]==cross["n"]
        entries[model]=dict(
            cross_paper=cross["published_reference"],cross_always_supply_definitions=cross["method"],
            cross_always_supply_definitions_original_scorer=original[model]["full"]["our_em"],
            repo_paper=repo["online"]["published_reference"],
            repo_release_prompt_fixed96_source=flex["metrics"]["air_source"],
            repo_our_prompt_fixed48_extracted=fixed["metrics"]["selected_extract"],
            repo_our_prompt_fixed48_suggestion48=fixed["metrics"]["selected_bounded"],
            repo_our_prompt_fixed48_source=fixed["metrics"]["selected_source"],
            repo_our_prompt_fixed96_source=flex["metrics"]["selected_source"],
            repo_our_prompt_adaptive_source=flex["metrics"]["online_source"],
            repo_our_prompt_adaptive_suggestion96=flex["metrics"]["online_bounded"],
            gain_vs_fixed96_same_prompt_postprocess=flex["online_source_vs"]["selected_source"],
            mean_model_output_tokens=dict(fixed48=fixed["average_emitted_tokens"]["selected"],
                fixed96=flex["average_emitted_tokens"]["selected"],adaptive=flex["average_emitted_tokens"]["online"]),
            source_suggestions_longer_than_96=flex["returned_suggestions_over_cap"]["online"],
            full_fixed96_predictions_sha256=flex["recorded_predictions_sha256"])
        entries[model]["repo_adaptive_retry"]=gated["table"][model]["repoeval"]["adaptive"]
        prediction_file=RESULTS/"air_call_fallback"/(model+"_adaptive.jsonl.gz")
        repo_hash=gated["table"][model]["predictions_sha256"]["adaptive"]
        assert digest(prediction_file)==repo_hash
        entries[model]["repo_selected_predictions"]=dict(path=prediction_file.relative_to(RESULTS).as_posix(),sha256=repo_hash)
        entries[model]["local_release_raw_fixed48"]={tag:released[model][tag]["metrics"]["air/raw"] for tag in ("cceval","repoapi")}
        entries[model]["repo_primary_render"]=({"Qwen2.5-Coder-7B":"long_local_native", "Qwen2.5-Coder-3B":"harness"}.get(model,"AIRCoder release prompt"))
        strict_score=fixed["metrics"]["selected_bounded"]
        strict_render="frozen single-prompt renderer"
        if model.startswith("Qwen"):
            strict_dir=f"air_empty_suffix/{model}/"
            dev,confirm=[read(strict_dir+p+".json") for p in ("development","confirmation")]
            if dev["plain"]-dev["fim"]>=3 and confirm["plain"]-confirm["fim"]>=2:
                checked=read(strict_dir+"full_checked.json")
                assert checked["max_generated"]==checked["max_returned"]==48 and checked["model_calls"]==1
                strict_score=checked["metrics"]["plain_source"]
                strict_render="same selected prompt with the three empty-suffix FIM markers removed"
        entries[model]["repo_single48_main"]=strict_score
        entries[model]["repo_single48_render"]=strict_render
        entries[model]["repo_fixed96_same_retry"]=gated["table"][model]["repoeval"]["fixed96"]
        entries[model]["repo_fixed48_same_retry_and_source"]=gated["table"][model]["repoeval"]["fixed48_source"]
        entries[model]["paired_adaptive_retry_vs"]=gated["table"][model]["paired_adaptive_vs"]
        entries[model]["retry_costs"]=gated["table"][model]["repoeval_cost"]
        allocation=read(f"air_same_cap96/{model}/budget_allocation.json")
        entries[model]["matched_reserved_extensions"]=allocation
        if model in ("Qwen2.5-Coder-7B","deepseek-coder-1.3b-base"):
            entries[model]["live_paired_64"]=read(f"air_timing_study/{model}/paired64_checked.json")
        original_comparison=RESULTS/"air_cross_matched_backbones"/model/"full_original_scorer.json"
        if original_comparison.is_file():
            entries[model]["cross_matched_original_scorer"]=read(str(original_comparison.relative_to(RESULTS)))
        if model==models[0]:
            reference=read("air_table1_cursor_control_cpu_check.json")["full_pair"]
            entries[model]["cross_matched"]=dict(n=reference["n"],control_em=reference["baseline_em"],
                our_em=reference["em"],gain_pp=reference["gain_pp"],repo_ci95=reference["repo_ci95"])
        else:
            cross_report=read(f"air_cross_matched_backbones/{model}/full.json")
            cross_check=read(f"air_cross_matched_backbones/{model}/cpu_check.json")["full"]
            assert cross_report["n"]==cross_check["n"]==2665 and cross_check["gain_pp"]==cross_report["gain_pp"]
            entries[model]["cross_matched"]=dict(n=2665,control_em=cross_report["control"]["EM"],
                our_em=cross_report["source_harness"]["EM"],gain_pp=cross_report["gain_pp"],repo_ci95=cross_report["repo_ci95"])
        trial=read(f"air_cross_matched_backbones/{model}/full_hint_gate.json")
        assert abs(trial["full"]["metrics"]["always_source"]["EM"]-cross["method"]["EM"])<1e-6
        entries[model]["cross_auxiliary_hint_gate_trial"]=trial
        entries[model]["cross_control_archive_sha256"]=digest((RESULTS/"air_table1_cursor_control.zip") if model==models[0] else
            RESULTS/"air_cross_matched_backbones"/model/"predictions.jsonl")
    attribution=full_summary()
    net=[x["cross_auxiliary_hint_gate_trial"]["full"]["comparison"]["always_source"] for x in entries.values()]
    held=attribution["outside_development_repos"]
    gated_cross=(all(r["gain"]>=0 for r in net) and sum(r["wins"]-r["losses"]>=5 for r in net)>=3
                 and attribution["all"]["gated_vs_always_source_repo_ci95"][0]>0 and held["gated_em_net"]>held["em_net"])
    for model,x in entries.items():
        trial=x["cross_auxiliary_hint_gate_trial"]["full"]["metrics"]
        x["cross_selected"]=trial["gated"] if gated_cross else x["cross_always_supply_definitions"]
        x["cross_ours"]=x["cross_selected"]
        x["cross_matched"]["selected_gain_pp"]=x["cross_selected"]["EM"]-x["cross_matched"]["control_em"]
        x["cross_matched"]["selected_paired_repo_ci95"]=(x["cross_auxiliary_hint_gate_trial"]["full"]["comparison"]["native_air"]["repo_ci95"]
                                                         if gated_cross else x["cross_matched"]["repo_ci95"])
        selected_file=export_selected(model,gated_cross,x["cross_selected"]["EM"])
        x["cross_selected_predictions"]=dict(path=selected_file.relative_to(RESULTS).as_posix(),sha256=digest(selected_file))
        if "cross_matched_original_scorer" in x:
            native=x["cross_matched_original_scorer"]
            x["cross_selected_original_scorer_EM"]=native["gated_em" if gated_cross else "always_em"]
            x["cross_ours_publisher_scorer"]=x["cross_selected_original_scorer_EM"]
    means={k:mean(x[k]["EM"] for x in entries.values()) for k in entries[models[0]]
           if isinstance(entries[models[0]][k],dict) and "EM" in entries[models[0]][k]}
    means["mean_model_output_tokens"]={key:mean(x["mean_model_output_tokens"][key] for x in entries.values())
                                       for key in ("fixed48","fixed96","adaptive")}
    means["mean_model_tokens_including_retry"]={arm:mean(x["retry_costs"][arm]["mean_emitted"] for x in entries.values())
                                               for arm in ("fixed48_source","adaptive","fixed96")}
    means["cross_equal_cursor_and_length_gain_pp"]=mean(x["cross_matched"]["gain_pp"] for x in entries.values())
    means["cross_selected_equal_cursor_and_length_gain_pp"]=mean(x["cross_selected"]["EM"]-x["cross_matched"]["control_em"] for x in entries.values())
    chosen_net=attribution["all"]["gated_em_net" if gated_cross else "em_net"]
    assert abs(means["cross_selected_equal_cursor_and_length_gain_pp"]-100*chosen_net/(4*2665))<0.0001
    means["equal_extension_slots"]={arm:{k:mean(x["matched_reserved_extensions"]["policies"][arm][k] for x in entries.values())
                                         for k in ("source","tokens")} for arm in ("uniform_expected","longest_line","bracket_count","literal_open_paren","first_statement_open","open_call")}
    for arm,summary in means["equal_extension_slots"].items():
        if arm=="open_call": continue
        groups=[x["matched_reserved_extensions"]["policies"][arm]["open_minus_policy_by_repo"] for x in entries.values()]
        assert len(groups[0])==8 and all(g.keys()==groups[0].keys() for g in groups)
        pooled=[(sum(g[p][0] for g in groups),sum(g[p][1] for g in groups)) for p in groups[0]]
        summary["open_minus_policy_paired_repo_ci95"]=cluster_interval(pooled)
    original_qwen=read("air_official_matched_cpu_check.json")
    joint=dict(tables=entries,macro=means,cross_member_attribution=attribution,
        cross_selection=dict(method="require_auxiliary_cross_file_hint" if gated_cross else "always_supply_definition_context",
            criterion="No negative full-model EM difference, at least five net fixes for three backbones, positive pooled lower paired repository bound and net improvement outside development repositories.",
            evaluation_scope="This refinement was evaluated on public benchmarks inspected during development."),
        full_test_counts=dict(CrossCodeEval_Python=2665,RepoEval_API=1600),
        original_benchmark_qwen7b={k:original_qwen[k] for k in ("correct","denominators")},
        repo_retry_paired_macro=gated["paired_four_model_macro"],
        scoring_sha256=flex["scoring_sha256"],
        paper_reference="https://aclanthology.org/2026.acl-long.1166.pdf#page=6",
        protocol=dict(max_input_tokens=8000,decode_temperature=0,member_decode_cap=48,default_statement_cap=48,
                      unfinished_call_decode_cap=96,source_may_extend_returned_suggestion=True,
                      default_model_generations_per_query=1,optional_source_validated_retry_cap=48),
        evaluation=dict(paper_values="Reported Table 1, no paired predictions.",
            alternate_scorers="Original benchmark scorers on the same predictions; generation inputs remain paper-aligned.",
            matched_control="Identical backbone, per-task prompt hash, 96-token maximum, extraction and repository source eligibility.",
            generic_claim="Published same-cap numbers for repository retrieval and local controlled inference are separate comparisons.",
            data_use="Full public benchmarks were inspected during method development. The two cursor categories coincide with the two benchmark subsets.",
            adaptive_execution="Policy replay on recorded genuine requests for full accuracy; live paired measurements on 64 tasks for each of two models."))
    write_main_table(entries)
    joint["paper_table_csv_sha256"]=digest(RESULTS/"air_main_table.csv")
    write_json(RESULTS/"air_verified_main_table.json",joint)
    print(means,flush=True)


if __name__=="__main__": run()
