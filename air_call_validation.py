"""Check whether a proposed statement contains an API use visible elsewhere in the project."""
import ast
from collections import defaultdict
import warnings

from air_output_policy import DECL,clean
from air_repo_open_call_budget import complete_call


def call_names(tree):
    if tree is None:
        return set()
    names=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            callee=node.func
            if isinstance(callee,ast.Name): names.add(callee.id)
            elif isinstance(callee,ast.Attribute): names.add(callee.attr)
    return names


def parse_local(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: return ast.parse(text)
        except (SyntaxError,ValueError,RecursionError): return None


def candidate_calls(text):
    stripped=clean(text).strip()
    first=complete_call(stripped).strip() or stripped.split("\n",1)[0]
    tree=parse_local(first)
    return tree is not None and any(isinstance(n,ast.Call) for n in ast.walk(tree)),call_names(tree)


class UseSites:
    def __init__(self,records):
        self.paths=defaultdict(set)
        for record in records:
            for name in call_names(parse_local(record["text"])):
                self.paths[name].add(record["path"])

    def supported(self,names,path,left,declarations):
        local=set(DECL.findall(left)) | call_names(parse_local(left))
        return any(n in local or self.paths.get(n,set())-{path} or declarations.get(n,set())-{path} for n in names)


def alternate_prompts(model):
    from air_multimodel_table1 import OUTPUT,rows
    from air_same_cap import prompts
    if model in ("starcoder2-3b","deepseek-coder-1.3b-base"):
        return {r["id"]:r["prompts"]["harness"] for r in rows(OUTPUT/model/"repoapi_inputs.jsonl.gz")}
    return {i:p for i,arm,p in prompts(model) if arm=="air"}
