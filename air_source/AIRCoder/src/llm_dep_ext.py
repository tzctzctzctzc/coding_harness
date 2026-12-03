import os

from openai import OpenAI
from utils_transformer import get_tokenizer
import const
import utils
import re


os.environ.pop("ALL_PROXY", None)
os.environ.pop("all_proxy", None)

logger = utils.get_logger()


class VClient:
    def __init__(self, model_name="Qwen3-8B"):
        self.base_url = "http://localhost:8000/v1"
        self.model_name = model_name
        self.model_path = const.MODEL_DICT[model_name]
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="EMPTY",
        )
        self.tokenizer = get_tokenizer(self.model_path)
        self.think = False

        self.system_prompt = "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. \
The assistant provides the user with the answer enclosed within <answer> </answer> tags, i.e., <answer> answer here </answer>. Do not show thinking steps, answer directly"

        logger.info(f"vLLM should be running on {self.base_url} with model {self.model_path}")

    def completion(self, prompt):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        if "Qwen3" in self.model_path:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.think,
                truncation=True,
                max_length=4000,
            )
        prompt = self.tokenizer.decode(prompt)

        completion = self.client.completions.create(
            model=self.model_path,
            prompt=prompt,
            temperature=0,
            max_tokens=100,
        )

        return completion.choices[0].text


def run(data_path: str, lang: str):
    data = utils.load_data(data_path)[:]
    fout = data_path.replace(".jsonl", "-pred_df.jsonl")
    client = VClient()

    for sample in utils.tqdm(data):
        prompt = f"""
```{lang}
{sample["prompt"]}
```
Infer the classes or funcitons most likely needed to complete the code above. \
Provide at most two and select the most important ones. \
Ensure that the selected content appear somewhere in the provided code.
""".strip()
        res = client.completion(prompt)
        ans = re.search("<answer>(.*?)</answer>", res, re.DOTALL)
        if ans is None:
            pred_df = []
        else:
            dfs = []
            # extract identifiers
            preds = ans.groups()[0].split(",")
            if len(preds) < 2:
                preds = ans.groups()[0].split("and")
            for pred in preds:
                ps = pred.split(".")
                for p in ps:
                    dfs.append(p)

            dfs = [item.strip() for item in dfs]
            pred_df = []
            for d in dfs:
                pred_df.append([client.model_path.split("/")[-1], d])

        sample["metadata"].update({"pred_df": pred_df})
        utils.save_jsonl([sample], fout, "a")
