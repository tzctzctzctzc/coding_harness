"""Use the first released GPU slot to check two cursor changes on the fixed development panels."""
import json
from pathlib import Path
import sys
import time

from air_chunks import ROOT
from air_cursor_heal import D, R


def main(official_pid,paper_pid):
    from air_cursor_heal import generate,score
    import air_native_repo_cursor as native
    from vllm import LLM
    def finished(pid,artifact):
        return artifact.is_file() and not Path(f"/proc/{pid}/cmdline").exists()
    while not (finished(official_pid,R/"air_official_rival_evidence.zip") or finished(paper_pid,R/"air_evidence.zip")):
        time.sleep(15)
    engine=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,
               enforce_eager=True,gpu_memory_utilization=.39,max_num_seqs=20)
    protocols=["paper","official"]
    generate("pilot",protocols,engine)
    native.generate(engine,"pilot")
    healed=score("pilot",protocols)
    repo=native.score_dev("pilot")
    promoted=[p for p,r in healed.items() if r["wins"]-r["losses"]>=3]
    repo_promoted=repo["paper"]["wins"]-repo["paper"]["losses"]>=3
    decision={"first_128_minimum_net_wins":3,"healing":promoted,"repo_native":repo_promoted}
    print("Expanded development decisions",decision,flush=True)
    if promoted:
        generate("dev",promoted,engine)
        decision["expanded_healing"]=score("dev",promoted)
    if repo_promoted:
        native.generate(engine,"dev")
        decision["expanded_repo_native"]=native.score_dev("dev")
    tmp=D/"screen.tmp";tmp.write_text(json.dumps(decision,indent=2));tmp.replace(D/"screen.json")
    print("Finished development screening",flush=True)

if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))
