import os
import random
from collections import defaultdict

import const
import utils
from draco.generator import Generator as DFExtractor
from utils_transformer import count_tokens


def get_dataset(data_name):
    dataset = defaultdict(list)

    if data_name == "cceval":
        data = utils.load_jsonl(const.CCEVAL_DATA)
        splits = utils.load_json(const.CCEVAL_SPLIT_FILE)
        for item in utils.tqdm(data):
            if item["metadata"]["task_id"] in splits["train"]:
                dataset["train"].append(item)
            if item["metadata"]["task_id"] in splits["val"]:
                dataset["val"].append(item)
            if item["metadata"]["task_id"] in splits["test"]:
                dataset["test"].append(item)

        dataset["test"] = dataset["test"] + dataset["val"]
    if data_name == "repoeval":
        data = utils.load_jsonl(const.REPOEVAL_DATA)
        splits = utils.load_json("datasets/repoeval/splits-50_0_150.json")
        dataset["train"] = [item for item in data if item["metadata"]["task_id"] in splits["train"]]
        dataset["val"] = []
        dataset["test"] = [item for item in data if item["metadata"]["task_id"] in splits["test"]]
    if data_name == "recceval":
        data = utils.load_jsonl(const.RECCEVAL_DATA)
        dataset["train"] = []
        dataset["val"] = []
        dataset["test"] = data

    return dataset


def get_full_data(data_name):
    if data_name == "cceval":
        return utils.load_data(const.CCEVAL_DATA)

    if data_name == "repoeval":
        return utils.load_data(const.REPOEVAL_DATA)

    if data_name == "recceval":
        return utils.load_data(const.RECCEVAL_DATA)

    if data_name == "cceval-java":
        return utils.load_data(const.CCEVAL_DATA_JAVA)[:1500]

    if data_name == "cceval-csharp":
        return utils.load_data(const.CCEVAL_DATA_CSHARP)[:1500]

    if data_name == "cceval-ts":
        return utils.load_data(const.CCEVAL_DATA_TS)[:1500]


def group_data_by_repo(data) -> dict:
    data_repo_map = defaultdict(list)

    for item in data:
        repo = item["metadata"]["repository"]
        data_repo_map[repo].append(item)

    return data_repo_map


def get_data_map(data):
    return {item["metadata"]["task_id"]: item for item in data}


def get_data_by_ids(data, task_ids):
    data_map = get_data_map(data)
    return [data_map[i] for i in task_ids]


def get_data_by_split(data_fpath, split_fpath):
    data = utils.load_jsonl(data_fpath)
    splits_ids = utils.load_json(split_fpath)

    result = {}
    for name, ids in splits_ids.items():
        result[name] = get_data_by_ids(data, ids)

    return result


def get_subset_by_repo(data, repo_names):
    datamap = group_data_by_repo(data)

    result = []
    for repo_name in repo_names:
        result += datamap[repo_name]
    return result


def check_rag_prompt_len(fpath, tokenizer, num_rags, max_prompt_length):
    from prompts import build_rag_prompt

    data = utils.load_jsonl(fpath, None)

    counts = []
    for sample in utils.tqdm(data):
        rag_prompt = build_rag_prompt(sample["rags"][:num_rags], sample["prompt_input_ids"], sample["metadata"]["file"], tokenizer, max_prompt_length)
        counts.append(count_tokens(tokenizer, rag_prompt))

    return sorted(counts)


class Commands:
    def split_data_cceval(data, split_ratios=[6, 2, 2]):
        assert sum(split_ratios) == 10
        random.seed(101)

        num_train, num_val, num_test = (int(len(data) * ratio / 10) for ratio in split_ratios)
        fout = f"datasets/cceval/splits-{split_ratios[0]}_{split_ratios[1]}_{split_ratios[2]}.json"

        data_by_repo = group_data_by_repo(data)
        repo_names = [k for k in data_by_repo.keys()]
        random.shuffle(repo_names)

        train_ids, val_ids, test_ids = [], [], []
        for repo_name in repo_names:
            samples = data_by_repo[repo_name]
            if len(train_ids) < num_train:
                train_ids += [item["metadata"]["task_id"] for item in samples]
            elif len(test_ids) < num_test:
                test_ids += [item["metadata"]["task_id"] for item in samples]
            else:
                val_ids += [item["metadata"]["task_id"] for item in samples]

        print(len(train_ids), len(val_ids), len(test_ids))

        utils.save_json({"train": train_ids, "val": val_ids, "test": test_ids}, fout)

    def split_data_repoeval(self):
        import random

        data = utils.load_jsonl(const.REPOEVAL_DATA)
        data_repo_map = group_data_by_repo(data)
        fout = "datasets/repoeval/splits-50_0_150.json"

        train_ids, test_ids = [], []
        for repo, samples in data_repo_map.items():
            train_samples = random.sample(samples, 50)
            train_ids += [item["metadata"]["task_id"] for item in train_samples]
            test_ids += [item["metadata"]["task_id"] for item in samples if item["metadata"]["task_id"] not in train_ids]

        utils.save_json({"train": train_ids, "test": test_ids}, fout)

    def get_data_by_split(self):
        split_fpath = "datasets/cceval/splits-6_2_2.json"
        dataset = get_data_by_split(const.CCEVAL_DATA, split_fpath)
        print(dataset.keys())
        print(dataset["train"][0]["prompt"])
        print(dataset["train"][0]["metadata"])

    def format_repoeval(self):
        data = utils.load_jsonl("/sda/datasets/repoeval/api_level_completion_1k_context_codegen.test.jsonl")

        for sample in data:
            sample["metadata"].update({"repository": sample["metadata"]["fpath_tuple"][0]})
            line_no = sample["metadata"]["line_no"]
            file = os.path.join(*sample["metadata"]["fpath_tuple"])
            code = utils.read_file(f"{const.REPOS_ROOT}/{file}")
            code_lines = code.split("\n")
            prompt = "\n".join(code_lines[:line_no])
            sample.update({"prompt": prompt})
            sample.update({"groundtruth": sample["metadata"]["ground_truth"]})
            sample["metadata"].update({"file": os.path.join(*sample["metadata"]["fpath_tuple"][1:])})

        utils.save_jsonl(data, const.REPOEVAL_DATA_RAW)

    def format_recceval(self):
        data = utils.load_jsonl(const.RECCEVAL_DATA_RAW)

        for i, sample in utils.tqdm(enumerate(data)):
            repo_name = sample.pop("pkg")
            file = os.path.join("/".join(sample["fpath"].split("/")[1:]))
            sample.pop("fpath")
            sample["prompt"] = sample.pop("input")
            sample["groundtruth"] = sample.pop("gt")

            sample["metadata"] = {}
            sample["metadata"].update({"repository": repo_name})
            sample["metadata"].update({"file": file})
            sample["metadata"].update({"task_id": f"{repo_name}/{i}"})

        utils.save_jsonl(data, const.RECCEVAL_DATA)

    def format_coderag(self):
        fpath = "datasets/coderag/cceval-df-d-s-context4000-starcoder2-3b.json"
        fout = fpath.replace(".json", "-formatted.jsonl")
        coderag_data = utils.load_json(fpath)
        data = utils.load_data(const.CCEVAL_DATA)
        assert len(coderag_data) == len(data)

        result = []
        for sample, coderag_prompt in zip(data, coderag_data):
            item = {
                "prompt": sample["prompt"],
                "prompt_input_ids": [],
                "rag_prompt": coderag_prompt,
                "metadata": sample["metadata"],
                "groundtruth": sample["groundtruth"],
            }
            result.append(item)

        utils.save_jsonl(result, fout)

    def add_df_context(self):
        from main_draco import Commands as draco_commands

        df_extractor = DFExtractor(const.REPOS_ROOT, const.DRACO_GRAPH_DIR, "starcoder2-3b")

        file_map = {
            "cceval": (const.CCEVAL_DATA_RAW, const.CCEVAL_DATA),
            "repoeval": (const.REPOEVAL_DATA_RAW, const.REPOEVAL_DATA),
            "recceval": (const.RECCEVAL_DATA, const.RECCEVAL_DATA),
        }

        for data_name, (src, tgt) in file_map.items():
            command = draco_commands(data_name)
            command.preprocess()
            data = utils.load_jsonl(src)
            for sample in utils.tqdm(data):
                file = sample["metadata"]["file"]
                repo_name = sample["metadata"]["repository"]
                df_context = df_extractor.extract_df_context(repo_name, file, sample["prompt"])
                sample["metadata"].update({"df_context": df_context})
            utils.save_jsonl(data, tgt)


if __name__ == "__main__":
    from fire import Fire

    Fire(Commands)
