"""Record the executed protocol and file fingerprints needed to reproduce the paired comparison."""
from importlib.metadata import version
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from air_chunks import ROOT,STAGE

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    source=STAGE/"AIRCoder/src"
    data={"crosscodeeval_python":{"n":2665,"sha256":digest(ROOT/"assets/test.jsonl"),
        "canonical_member":"python/line_completion.jsonl","canonical_archive_sha256":"d65c0316f63df3434deac3b67ae95478cbe00c706c14ff1a91e1173619962b88"},
        "repoeval_api":{"n":1600,"prompted_inputs_sha256":digest(ROOT/"air_repoeval_inputs.jsonl"),"source_zip_sha256":digest(ROOT/"air_repoeval.zip")}}
    assert data["crosscodeeval_python"]["sha256"]=="83bf1c627fa8b91d78425aa679417ed9ec02f9731ec1db54f585c65f61fa509c"
    assert data["repoeval_api"]["source_zip_sha256"]=="a8ecbf4a7414024f7f2e2f9def3c3a7a36cf713548bb9e606dcf710b3f3e59c6"
    report=dict(paper="https://aclanthology.org/2026.acl-long.1166/",upstream="https://github.com/chuanky/AIRCoder",
        upstream_checkout="c3c344d674ba4c913c173c1c63c49309a49b1bba",data=data,
        paired_candidate_protocol={"generation_model":"Qwen/Qwen2.5-Coder-7B","dependency_model":"Qwen/Qwen3-8B",
            "retrieval_encoder":"microsoft/unixcoder-base","dtype":"bfloat16","temperature":0,
            "maximum_input_tokens":8000,"maximum_generated_tokens":48,"num_outputs_per_query":1,
            "target_file_suffix_tokens":0,"max_model_len":10000,"enforce_eager":True,"max_num_seqs":64,
            "analysis_unit":"paired benchmark task","scorer":"evaluation.compute_EM"},
        packages={p:version(p) for p in ["vllm","torch","transformers","sentence-transformers","tokenizers","xgrammar"]},
        python=platform.python_version(),gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip(),
        author_sources={p:digest(source/p) for p in ("database.py","retriever.py","prompts.py","generator.py","llm_dep_ext.py","evaluation.py")},
        model_manifests={p.name:digest(p) for p in sorted((ROOT/"results").glob("*_air_files.json"))},
        experiment_sources={p.name:digest(p) for p in sorted(ROOT.glob("air_*.py"))},
        development_and_confirmation_ids_sha256=digest(ROOT/"results/larger_panel_ids.json"))
    stages={}
    for path in sorted((ROOT/"results/air_predictions").glob("*.jsonl")):
        with path.open() as f:
            stages[path.stem]=sorted({r.get("execution","eager") for r in map(json.loads,f)})
    report["execution_by_panel"]=stages
    report["execution_settings"]={
        "eager":{"enforce_eager":True,"dtype":"bfloat16","max_model_len":10000},
        "upstream":{"constructor":"generator.Generator(local_model_path)","gpu_memory_utilization":.5,"dtype":"bfloat16","max_model_len":10000},
        "expanded_development_and_official":{"enforce_eager":True,"gpu_memory_utilization":.39,"max_num_seqs":20,"max_model_len":10000},
        "official_short_query_dependencies":{"model":"Qwen/Qwen3-8B","enforce_eager":True,"gpu_memory_utilization":.39,
            "max_num_seqs":20,"max_model_len":4300,"max_generated_tokens":100}}
    report["official_2k_protocol"]={
        "budget_source":"original benchmark CodeGen setting transferred to Qwen2.5-Coder-7B",
        "total_tokens_including_output":2048,"temperature":0,"outputs_per_query":1,"target_file_suffix_tokens":0,
        "cceval":{"crossfile_tokens":512,"generation_tokens":50,"publisher_truncation_buffer":100,
            "archive_member":"python/line_completion_rg1_unixcoder_cosine_sim.jsonl"},
        "repoapi":{"released_retrieval_query":"api_level_completion_1k_context_codegen.test.jsonl",
            "retrieval_tokens_codegen":1000,"generation_tokens":100,"publisher_window_lines":20,"publisher_stride_lines":10}}
    report["paired_candidate_protocol"].pop("enforce_eager")
    report["paired_candidate_protocol"].pop("max_num_seqs")
    (ROOT/"results/air_run_manifest.json").write_text(json.dumps(report,indent=2))
    print(report["gpu"],report["packages"])
if __name__=="__main__":main()
