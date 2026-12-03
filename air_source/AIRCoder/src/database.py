import os

import torch
from loguru import logger
from sentence_transformers import SentenceTransformer

import utils
import utils_repo
import utils_transformer
from astchunk.astchunk_builder import ASTChunkBuilder
import const


class Database:
    def __init__(self, tokenizer, emb_model: SentenceTransformer, slice_size, use_cache=True, skelton=False, lang="python"):
        self.tokenizer = tokenizer
        self.tokenizer_name = utils_transformer.get_tokenizer_name(tokenizer)
        self.slice_size = slice_size
        self.lang = lang
        configs = {
            "max_chunk_size": slice_size,  # Maximum token counts per chunk
            "language": lang,  # Supported: python, java, csharp, typescript
            "metadata_template": "default",  # Metadata format for output
        }
        self.ast_chunker = ASTChunkBuilder(tokenizer, **configs)
        self.emb_model = emb_model
        self.use_cache = use_cache
        self.struct_dense = skelton
        self.repo_name = None

    def set_repo(self, repo_name):
        if self.repo_name == repo_name:
            return
        else:
            self.repo_name = repo_name
            self.slices = self.build()
            if self.emb_model is not None:
                self.emb_max_input_length = utils_transformer.get_max_input_len(self.emb_model)
                self.emb_model.max_seq_length = self.emb_max_input_length // 2
                self.emb_model_name = os.path.basename(self.emb_model[0].auto_model.config._name_or_path)
                self.dense_slices = self.build_dense()
                if self.struct_dense:
                    self.struct_dense_slices = self.build_struct_dense()

    def build(self):
        self.slices_file = f"cache/slices/{self.tokenizer_name}-slice_size{self.slice_size}/{self.repo_name}.pkl"

        if os.path.exists(self.slices_file) and self.use_cache:
            slices = utils.load_pickle(self.slices_file)
        else:
            slices = utils_repo.slice_repo_ast(self.repo_name, self.ast_chunker)
            logger.debug(f"Got {len(slices)} slices for {self.repo_name}")
            utils.save_pickle(slices, self.slices_file)

        return slices

    def build_dense(self):
        self.dense_slices_file = f"cache/slices-dense/{self.tokenizer_name}-slice_size{self.slice_size}/{self.emb_model_name}/{self.repo_name}.pt"

        if os.path.exists(self.dense_slices_file):
            logger.debug(f"loading cached dense slices from {self.dense_slices_file}")
            dense_slices = torch.load(self.dense_slices_file, weights_only=False)
            for s, dense_slice in zip(self.slices, dense_slices):
                s.update({"emb": dense_slice["emb"]})
            return dense_slices

        logger.debug(f"building index for {self.repo_name}")
        prompts = [self.tokenizer.decode(sample["input_ids"][: self.emb_max_input_length // 2]) for sample in self.slices]
        embeddings = self.emb_model.encode(prompts, batch_size=10, convert_to_tensor=True)

        logger.debug(f"saving dense slices from {self.dense_slices_file}")
        for s, emb in zip(self.slices, embeddings):
            s.update({"emb": emb.cpu().numpy()})
        utils.save_tensor(self.slices, self.dense_slices_file)
        return self.slices

    def build_struct_dense(self):
        self.struct_dense_file = (
            f"cache/slices-struct-dense/{self.tokenizer_name}-slice_size{self.slice_size}/{self.emb_model_name}/{self.repo_name}.pt"
        )

        if os.path.exists(self.struct_dense_file):
            struct_dense_slices = torch.load(self.struct_dense_file, weights_only=False)
            for s, dense_slice in zip(self.slices, struct_dense_slices):
                s.update({"struct_emb": dense_slice["struct_emb"]})
            return struct_dense_slices

        prompts = []
        for s in utils.tqdm(self.slices):
            ancestors = s["metadata"]["ancestors"]
            struct_context = s["metadata"]["struct_context"]
            metadata = {"file": s["metadata"]["file"].replace(const.REPOS_ROOT, ""), "ancestors": ancestors, "local_definitions": struct_context}
            prompts.append(str(metadata))

        embeddings = self.emb_model.encode(prompts, batch_size=10, convert_to_tensor=True)

        for s, emb in zip(self.slices, embeddings):
            s.update({"struct_emb": emb.cpu().numpy()})
        utils.save_tensor(self.slices, self.struct_dense_file)
        return self.slices

    def get_filtered_slices_by_file(self, file):
        filterd_slices = []
        for s in self.slices:
            s_file = s["metadata"]["file"]
            if s_file == file:
                continue
            filterd_slices.append(s)

        assert len(filterd_slices) < len(self.slices)

        return filterd_slices

    def get_filtered_slices_by_sample(self, sample):
        file = sample["metadata"]["file"]
        xfile_slices = []
        infile_slices = []
        for s in self.slices:
            s_file = s["metadata"]["file"]
            if s_file == file:
                if s["metadata"]["end_line_no"] > sample["metadata"]["start_line_no"]:
                    continue
                else:
                    infile_slices.append(s)
                    # print(self.tokenizer.decode(s["input_ids"]))
                    # print(s["summary"])
                    # print("===" * 30)
            else:
                xfile_slices.append(s)

        assert len(xfile_slices) < len(self.slices)

        slices = xfile_slices + infile_slices

        for s in slices:
            s["scores"] = {}

        return slices

    def update_infile_context(self, sample, use_right_context, double_infile_context=False):
        file = sample["metadata"]["file"]
        left_context = sample.get("prompt")
        right_context = sample.get("right_context") if use_right_context else None
        assert left_context is not None

        left_chunks = utils_repo.slice_code_ast(left_context, file, self.ast_chunker)
        if len(left_chunks) >= 2 and double_infile_context:
            sample.update({"prompt_input_ids": left_chunks[-2]["input_ids"] + left_chunks[-1]["input_ids"]})
        else:
            sample.update({"prompt_input_ids": left_chunks[-1]["input_ids"]})

        sample["metadata"].update({"ancestors": left_chunks[-1]["metadata"]["ancestors"]})
        sample["metadata"].update({"struct_context": left_chunks[-1]["metadata"]["struct_context"]})
        sample["metadata"].update({"start_line_no": left_chunks[-1]["metadata"]["start_line_no"]})
        sample["metadata"].update({"end_line_no": left_chunks[-1]["metadata"]["end_line_no"]})

        if len(left_chunks) > 1:
            left_context_chunks = left_chunks[:-1]
        else:
            left_context_chunks = None

        if right_context is not None:
            right_context_chunks = utils_repo.slice_code_ast(right_context, file, self.ast_chunker)
        else:
            right_context_chunks = None

        slices = []
        if left_context_chunks is not None:
            for chunk in left_context_chunks:
                chunk_meta = chunk["metadata"]
                chunk_meta.update({"infile_context": "left"})
                slices.append(chunk)
        if right_context_chunks is not None:
            for chunk in right_context_chunks:
                chunk_meta = chunk["metadata"]
                chunk_meta.update({"infile_context": "right"})
                slices.append(chunk)

        # sample.pop("prompt", None)
        sample.pop("right_context", None)

        return sample, slices


class TokenDatabase(Database):
    """
    Use fix num of tokens for chunking
    """

    def __init__(self, tokenizer, emb_model, slice_size, use_cache=True):
        super().__init__(tokenizer, emb_model, slice_size, use_cache, False)

    def build(self):
        self.slices_file = f"cache/slices-token/{self.tokenizer_name}-slice_size{self.slice_size}/{self.repo_name}.pkl"

        if os.path.exists(self.slices_file) and self.use_cache:
            slices = utils.load_pickle(self.slices_file)
        else:
            slices = utils_repo.slice_repo(self.repo_name, self.tokenizer, self.slice_size)
            logger.debug(f"Got {len(slices)} slices for {self.repo_name}")
            utils.save_pickle(slices, self.slices_file)

        return slices

    def build_dense(self):
        self.dense_slices_file = (
            f"cache/slices-token-dense/{self.tokenizer_name}-slice_size{self.slice_size}/{self.emb_model_name}/{self.repo_name}.pt"
        )

        if os.path.exists(self.dense_slices_file):
            # logger.debug(f"loading cached dense slices from {self.dense_slices_file}")
            dense_slices = torch.load(self.dense_slices_file, weights_only=False)
            for s, dense_slice in zip(self.slices, dense_slices):
                s.update({"emb": dense_slice["emb"]})
            return dense_slices

        logger.debug(f"building index for {self.repo_name}")
        prompts = [self.tokenizer.decode(sample["input_ids"][: self.emb_max_input_length // 2]) for sample in self.slices]
        embeddings = self.emb_model.encode(prompts, batch_size=10, convert_to_tensor=True)

        logger.debug(f"saving dense slices from {self.dense_slices_file}")
        for s, emb in zip(self.slices, embeddings):
            s.update({"emb": emb.cpu().numpy()})
        utils.save_tensor(self.slices, self.dense_slices_file)
        return self.slices

    def update_infile_context(self, sample, use_right_context, double_infile_context=False):
        file = sample["metadata"]["file"]
        left_context = sample.get("prompt")
        assert left_context is not None

        left_chunk_ids = self.tokenizer(left_context)["input_ids"][-self.slice_size :]
        left_chunk_text = self.tokenizer.decode(left_chunk_ids)
        num_lines = len(left_chunk_text.split("\n"))
        total_lines = len(left_context.split("\n"))

        sample.update({"prompt_input_ids": left_chunk_ids})
        sample["metadata"].update({"start_line_no": total_lines - num_lines})
        sample["metadata"].update({"end_line_no": total_lines})

        # sample.pop("prompt", None)
        sample.pop("right_context", None)

        return sample
