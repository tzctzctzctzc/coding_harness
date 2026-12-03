"""Build dependency-extractor inputs from only file prefixes and task IDs."""
import json
from air_chunks import ROOT, dataset

def main():
    panels=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    for tag in ("cceval","repoapi"):
        earlier=set(panels[tag]["dev"])|set(panels[tag]["confirm"])
        raw=sorted(dataset(tag),key=lambda r:r["metadata"]["repository"])
        rows=[{"metadata":{"task_id":r["metadata"]["task_id"]},"prompt":r["prompt"]}
              for r in raw if r["metadata"]["task_id"] not in earlier]
        path=ROOT/f"air_all_{tag}_blind.jsonl"
        with path.open("w",encoding="utf8") as output:
            for row in rows:output.write(json.dumps(row)+"\n")
        print(tag,len(rows))
if __name__=="__main__":main()
