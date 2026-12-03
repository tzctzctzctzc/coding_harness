import os

import const
import utils
import data_utils
from draco.preprocess import ProjectParser
from draco.generator import Generator as PromptBuilder


class Commands:
    def __init__(self, data_name, model_name):
        self.data_name = data_name
        self.model_name = model_name
        self.data = data_utils.get_full_data(data_name)

        self.prompt_builder = PromptBuilder(const.REPOS_ROOT, const.DRACO_GRAPH_DIR, self.model_name)
        self.max_input_length = self.prompt_builder.tokenizer.max_input_length

        self.prompt_fpath = f"datasets/{self.model_name}/{self.data_name}-DraCo-max_input_length{self.max_input_length}.jsonl"
        fname = os.path.basename(self.prompt_fpath)
        self.pred_fpath = f"outputs/{self.model_name}/{fname}"

    def preprocess(self):
        # parse the repos used in the dataset and save the repo graph into const.DRACO_GRAPH_DIR
        project_parser = ProjectParser()

        repos = [sample["metadata"]["repository"] for sample in self.data]
        repos = set(repos)
        for repo in utils.tqdm(repos):
            repo_path = os.path.join(const.REPOS_ROOT, repo)
            content = list(os.listdir(repo_path))
            if len(content) > 1:
                info = project_parser.parse_dir(repo_path)
            else:
                dist_path = os.path.join(repo_path, content[0])
                info = project_parser.parse_dir(dist_path)
            utils.save_json(info, os.path.join(const.DRACO_GRAPH_DIR, f"{repo}.json"))

    def build_prompt(self):
        results = []
        for sample in utils.tqdm(self.data):
            repo_name = sample["metadata"]["repository"]
            file = os.path.join(const.REPOS_ROOT, repo_name, sample["metadata"]["file"])
            code = sample["prompt"]
            rag_prompt = self.prompt_builder.retrieve_prompt(repo_name, file, code)
            results.append({"metadata": sample["metadata"], "groundtruth": sample["groundtruth"], "prompt": rag_prompt})

        utils.save_jsonl(results, self.prompt_fpath)

    def pred(self, fpath: str):
        from rct_coder.generator import Generator

        fout = fpath.replace("datasets/", "outputs/")
        generator = Generator(const.MODEL_DICT[self.model_name])

        data = utils.load_jsonl(fpath)
        data = utils.filter_data(data, fout)

        bs = len(data) if generator.backend == "vllm" else 10

        batches = utils.batch_list(data, bs)
        for batch in utils.tqdm(batches):
            prompts = [item["prompt"] for item in batch]
            preds = generator.generate(prompts, max_new_tokens=const.MAX_GEN_TOKENS)
            for sample, pred in zip(batch, preds):
                item = {"metadata": sample["metadata"], "groundtruth": sample["groundtruth"], "pred": pred, 'rag_prompt': sample['prompt']}
                utils.save_jsonl([item], fout, "a")

        import evaluation

        evaluation.eval(fout)


if __name__ == "__main__":
    from fire import Fire

    Fire(Commands)
