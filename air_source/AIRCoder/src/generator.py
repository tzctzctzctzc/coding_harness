import os

from vllm import LLM, SamplingParams

import const
import utils
from utils_transformer import get_model, get_tokenizer
import data_utils
from openai import OpenAI
from transformers import AutoTokenizer

logger = utils.get_logger()


class GeneratorAPI:
    def __init__(self, model_name="deepseek"):
        if model_name == "deepseek":
            api_key = os.environ["DEEPSEEK_API"]
            self.client = OpenAI(base_url="https://api.deepseek.com/beta", api_key=api_key)
            self.model_path = "deepseek-chat"
            self.model_name = "deepseek-chat"
            tokenizer_path = "/sda/models/deepseek-ai/DeepSeek-V3.2"
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        elif model_name == "gemini3-flash":
            # response = client.models.generate_content(
            #     model="gemini-3-flash-preview",
            #     contents="Explain how AI works in a few words",
            # )
            pass
        else:
            raise NotImplementedError()

    def generate(self, prompt, max_tokens=48):
        response = self.client.completions.create(
            model=self.model_name,
            prompt=prompt,
            suffix="",
            max_tokens=max_tokens,
        )

        generated_text = response.choices[0].text
        return generated_text


class Generator:
    def __init__(self, model_path, backend="vllm", batch_size=10):
        self.model_path = model_path
        self.model_name = self.model_path.split("/")[-1]
        self.backend = backend
        self.tokenizer = get_tokenizer(model_path)
        self.batch_size = batch_size

        if backend == "vllm":
            try:
                self.llm = LLM(model_path, gpu_memory_utilization=0.5, dtype="bfloat16", max_model_len=10000)
            except Exception as e:
                logger.info(f"vllm loading error: {str(e)[:100]}..., fallback to hf")
                self.backend = "hf"
                self.llm = get_model(model_path)
        elif backend == "hf":
            self.llm = get_model(model_path)
        else:
            raise NotImplementedError()

    def generate(self, prompts, max_new_tokens, use_tqdm=True):
        if self.backend == "hf":
            inputs = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt", truncation=True).to(self.llm.device)
            response = self.llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            response = response[:, inputs["input_ids"].shape[-1] :]
            preds = self.tokenizer.batch_decode(response)
            return preds

        if self.backend == "vllm":
            sampling_params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
            outputs = self.llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)
            preds = []
            for output in outputs:
                generated_text = output.outputs[0].text
                preds.append(generated_text)
            return preds

    def left_context_rag(self, data_path, task_ids=None):
        fout = data_path.replace("datasets/", "outputs/")
        data = utils.load_data(data_path)
        # data = utils.filter_data(data, fout)

        if len(data) == 0:
            return fout

        if task_ids is not None:
            data = [item for item in data if item["metadata"]["task_id"] in task_ids]
            assert ".pkl" in fout
            fout = fout.replace(".pkl", f"-num_task_{len(task_ids)}.pkl")

        if self.backend == "vllm":
            self.batch_size = len(data)

        batches = utils.batch_list(data, self.batch_size)
        result = []
        for batch in utils.tqdm(batches):
            prompts = [item["rag_prompt"] for item in batch]
            preds = self.generate(prompts, max_new_tokens=48)
            for sample, pred in zip(batch, preds):
                item = {
                    "metadata": sample["metadata"],
                    "groundtruth": sample["groundtruth"],
                    "pred": pred,
                    "prompt": sample["prompt"],
                    "prompt_input_ids": sample["prompt_input_ids"],
                    "rag_prompt": sample["rag_prompt"],
                }
                result.append(item)

        utils.save_data(result, fout)

        return fout

    def left_context_infile(self, data_name, slice_size=1000):
        data = data_utils.get_full_data(data_name)
        fout = f"outputs/{self.model_name}/infile_context/{data_name}.jsonl"

        for sample in utils.tqdm(data):
            prompt_input_ids = self.tokenizer(sample["prompt"], max_length=slice_size, truncation=True)["input_ids"]
            sample.update({"prompt": self.tokenizer.decode(prompt_input_ids)})

        if self.backend == "vllm":
            self.batch_size = len(data)

        batches = utils.batch_list(data, self.batch_size)
        for batch in utils.tqdm(batches):
            prompts = [item["prompt"] for item in batch]
            preds = self.generate(prompts, max_new_tokens=48)
            for sample, pred in zip(batch, preds):
                item = {"metadata": sample["metadata"], "groundtruth": sample["groundtruth"], "pred": pred, "prompt": sample["prompt"]}
                utils.save_jsonl([item], fout, "a")

        return fout
