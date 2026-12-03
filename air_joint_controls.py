"""Run paired experiments under a single resident checkpoint and vLLM engine."""
import argparse
from air_repo_layout_iteration import weights
from air_same_cap import run
from air_table1 import RESULTS


def main():
    from vllm import LLM
    from air_analogue_suffix import study
    from air_binding_consensus import trial
    from air_block_cursor import study as block_cursor
    from air_callee_full_context import study as full_context
    from air_empty_suffix import study as empty_suffix
    from air_revisit_binding import study as revisit
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--pilot",type=int)
    p.add_argument("--until",choices=("development","confirmation","full"),default="full")
    p.add_argument("--fraction",type=float,default=.88)
    a=p.parse_args()
    engine=LLM(str(weights(a.model)),dtype="bfloat16",gpu_memory_utilization=a.fraction,
               max_model_len=10000,max_num_seqs=64,disable_log_stats=True,enable_prefix_caching=True)
    if a.pilot:
        if a.model=="Qwen2.5-Coder-3B" and not (RESULTS/"air_empty_suffix"/a.model/"confirmation.json").is_file():
            empty_suffix(a.model,a.fraction,engine=engine)
        if not (RESULTS/"air_block_cursor"/a.model/"dev_repoapi_256.json").is_file():
            block_cursor(a.model,"dev",256,a.fraction,engine=engine)
        if not (RESULTS/"air_callee_full_context"/a.model/"dev_cceval_128.json").is_file():
            full_context(a.model,"dev",128,a.fraction,engine=engine)
        for name,experiment in (("air_revisit_binding",revisit),("air_analogue_suffix",study),("air_binding_consensus",trial)):
            result=RESULTS/name/a.model/f"dev_repoapi_{a.pilot}.json"
            if not result.is_file():
                experiment(a.model,"dev",a.pilot,a.fraction,engine=engine)
    run(a.model,a.fraction,a.until,engine=engine)


if __name__=="__main__": main()
