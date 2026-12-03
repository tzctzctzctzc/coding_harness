import torch
from sentence_transformers import SentenceTransformer

import const
import utils
from score import edit_similarity, file_distance
from utils_transformer import get_max_input_len

logger = utils.get_logger()


class SparseRetriever:
    def __init__(self, data_tokenizer):
        self.tokenizer = data_tokenizer

    def score(self, src_list, tgt_list):
        set1 = set(src_list)
        set2 = set(tgt_list)
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return float(intersection) / union

    def query(self, slices, sample):
        prompt_input_ids = sample["prompt_input_ids"]
        scores = [self.score(s["input_ids"], prompt_input_ids[-100:]) for s in slices]
        for score, s in zip(scores, slices):
            s["scores"].update({"sparse_score": score})

        slices = sorted(slices, key=lambda x: x["scores"]["sparse_score"], reverse=True)
        return slices


class RepoCoderRetriever(SparseRetriever):
    def query(self, slices, sample):
        prompt_input_ids = sample["prompt_input_ids"]
        pred = sample.get("pred", None)
        if pred is not None:
            pred_input_ids = self.tokenizer(sample["pred"])["input_ids"]
            query_input_ids = prompt_input_ids[-50:] + pred_input_ids[:50]
        else:
            query_input_ids = prompt_input_ids[-100:]

        scores = [self.score(s["input_ids"], query_input_ids) for s in slices]
        for score, s in zip(scores, slices):
            s.update({"scores": {"sparse_score": score}})

        slices = sorted(slices, key=lambda x: x["scores"]["sparse_score"], reverse=True)
        return slices


class DenseRetriver:
    def __init__(self, data_tokenizer, emb_model: SentenceTransformer):
        self.model = emb_model
        self.max_input_length = get_max_input_len(emb_model)
        self.data_tokenizer = data_tokenizer

    def query(self, slices, sample):
        prompt_input_ids = sample["prompt_input_ids"]
        prompt_input_ids = prompt_input_ids[-self.max_input_length // 2 :]
        query = self.data_tokenizer.decode(prompt_input_ids)
        query_emb = self.model.encode([query])
        for s in slices:
            emb = s.get("emb")
            if emb is None:
                s_input_ids = s.get("input_ids")
                s_input_ids = s_input_ids[: self.max_input_length // 2]
                cand_code = self.data_tokenizer.decode(s_input_ids)
                emb = self.model.encode([cand_code])[0]
                s.update({"emb": emb})

        cand_embs = [torch.tensor(s["emb"]) for s in slices]
        cand_embs = torch.stack(cand_embs, dim=0)

        sims = self.model.similarity(query_emb, cand_embs)[0]

        assert len(sims) == len(slices)

        for s, sim in zip(slices, sims):
            s["scores"].update({"dense_score": sim.item()})

        slices = sorted(slices, key=lambda x: x["scores"]["dense_score"], reverse=True)
        return slices


class SkeltonRetriever:
    def __init__(self, data_tokenizer, emb_model: SentenceTransformer):
        self.model = emb_model
        self.max_input_length = get_max_input_len(emb_model) - 200
        self.data_tokenizer = data_tokenizer

    def query(self, slices, sample):
        ancestors = sample["metadata"]["ancestors"]
        struct_context = sample["metadata"]["struct_context"]
        metadata = {"file": sample["metadata"]["file"].replace(const.REPOS_ROOT, ""), "ancestors": ancestors, "local_definitions": struct_context}
        query_emb = self.model.encode([str(metadata)])

        cand_embs = [torch.tensor(s["struct_emb"]) for s in slices]
        cand_embs = torch.stack(cand_embs, dim=0)

        sims = self.model.similarity(query_emb, cand_embs)[0]

        assert len(sims) == len(slices)

        for s, sim in zip(slices, sims):
            s["scores"].update({"skelton_score": sim.item()})

        slices = sorted(slices, key=lambda x: x["scores"]["skelton_score"], reverse=True)
        return slices


class StructRetriever:
    def __init__(self, data_tokenizer, emb_model: SentenceTransformer, targets: list[str], dataflow_src, lang="python"):
        """
        targets: ['sparse', 'dense', 'file_es', 'file_dist', 'class_es', 'def_es', 'skelton', 'dataflow']
        """
        logger.info("Init StructRetriever")
        self.targets = targets
        for t in targets:
            assert t in ["sparse", "dense", "file_es", "file_dist", "class_es", "def_es", "skelton", "dataflow"]
        self.sparse = SparseRetriever(data_tokenizer)
        self.dense = DenseRetriver(data_tokenizer, emb_model)
        self.skelton = SkeltonRetriever(data_tokenizer, emb_model)
        from astchunk.ast_utils import DataFlowExtractor

        self.df_extractor = DataFlowExtractor("python")
        self.lang = lang
        self.dataflow_src = dataflow_src

    def query(self, slices, sample):
        if "sparse" in self.targets:
            self.sparse.query(slices, sample)
        if "dense" in self.targets:
            self.dense.query(slices, sample)
        if "skelton" in self.targets:
            self.skelton.query(slices, sample)
        if "dataflow" in self.targets:
            if self.dataflow_src == "draco":
                df_contexts = sample["metadata"]["df_context"]  # df context from DraCo
            if self.dataflow_src == "llm":
                df_contexts = sample["metadata"]["pred_df"]

        for s in slices:
            s_file = s["metadata"]["file"]
            query_file = sample["metadata"]["file"]
            scores = s["scores"]
            scores.pop("struct_score", None)
            if "file_es" in self.targets:
                file_es = edit_similarity(query_file, s_file)
                scores.update({"file_score": file_es})
            if "file_dist" in self.targets:
                file_dist = file_distance(query_file, s_file)
                if file_dist == 0:
                    inverse_file_dist = 1
                else:
                    inverse_file_dist = 1 / file_dist
                scores.update({"inverse_file_dist": inverse_file_dist})
            if "class_es" in self.targets:
                slice_classes = [item for item in s["metadata"]["ancestors"] if "class" in item.lower()]
                query_classes = [item for item in sample["metadata"]["ancestors"] if "class" in item.lower()]
                slice_classes += s["metadata"]["struct_context"]["classes"]
                query_classes += sample["metadata"]["struct_context"]["classes"]

                if len(query_classes) > 0 and len(slice_classes) > 0:
                    query_class = query_classes[-1]
                    cls_es_list = [edit_similarity(query_class, sc) for sc in slice_classes]
                    scores.update({"class_score": max(cls_es_list)})
            if "def_es" in self.targets:
                slice_defs = [item for item in s["metadata"]["ancestors"] if "def " in item.lower()]
                query_defs = [item for item in sample["metadata"]["ancestors"] if "def " in item.lower()]
                slice_defs += s["metadata"]["struct_context"]["functions"]
                query_defs += sample["metadata"]["struct_context"]["functions"]

                if len(query_defs) > 0 and len(slice_defs) > 0:
                    query_def = query_defs[-1]
                    def_es_list = [edit_similarity(query_def, sd) for sd in slice_defs]
                    scores.update({"def_score": max(def_es_list)})
            if "dataflow" in self.targets:
                slice_classes = [item for item in s["metadata"]["ancestors"] if "class" in item.lower()]
                slice_classes += s["metadata"]["struct_context"]["classes"]
                slice_defs = [item for item in s["metadata"]["ancestors"] if "def " in item.lower()]
                slice_defs += s["metadata"]["struct_context"]["functions"]

                df_score = 0
                if len(df_contexts) > 0:
                    for i, context in enumerate(df_contexts):
                        context_name = context[1]
                        if len(context_name.strip()) < 3:
                            continue
                        for slice_cls in slice_classes:
                            if context_name in slice_cls:
                                df_score = 1
                        for slice_def in slice_defs:
                            if context_name in slice_def:
                                df_score = 1
                scores.update({"dataflow_score": df_score})

        k = 60
        for s in slices:
            s["scores"]["rrf_score"] = 0.0

        if slices:
            active_metrics = list(slices[0]["scores"].keys())
            active_metrics = [m for m in active_metrics if m != "rrf_score"]

            for metric in active_metrics:
                slices.sort(key=lambda x: x["scores"].get(metric, 0), reverse=True)
                for rank, s in enumerate(slices):
                    s["scores"]["rrf_score"] += 1.0 / (k + (rank + 1))

        slices.sort(key=lambda x: x["scores"]["rrf_score"], reverse=True)
        return slices


class DataflowDenseRetriever:
    def __init__(self, data_tokenizer, emb_model: SentenceTransformer):
        self.model = emb_model
        self.max_input_length = get_max_input_len(emb_model) - 200
        self.data_tokenizer = data_tokenizer

    def query(self, slices, sample):
        df_context = sample["metadata"]["df_context"]
        df_context = [item[1] for item in df_context]
        query_emb = self.model.encode([str(df_context)])

        cand_embs = [torch.tensor(s["struct_emb"]) for s in slices]
        cand_embs = torch.stack(cand_embs, dim=0)

        sims = self.model.similarity(query_emb, cand_embs)[0]

        assert len(sims) == len(slices)

        for s, sim in zip(slices, sims):
            s["scores"].update({"dataflow_dense_score": sim.item()})

        slices = sorted(slices, key=lambda x: x["scores"]["dataflow_dense_score"], reverse=True)
        return slices


class StructDenseRetriever:
    def __init__(self, data_tokenizer, emb_model: SentenceTransformer, targets: list[str], lang="python"):
        self.targets = targets
        self.sparse = SparseRetriever(data_tokenizer)
        self.dense = DenseRetriver(data_tokenizer, emb_model)
        self.skelton = SkeltonRetriever(data_tokenizer, emb_model)
        self.dataflow_dense = DataflowDenseRetriever(data_tokenizer, emb_model)

        for t in targets:
            assert t in ["sparse", "dense", "skelton", "dataflow"]

    def query(self, slices, sample):
        if "sparse" in self.targets:
            self.sparse.query(slices, sample)
        if "dense" in self.targets:
            self.dense.query(slices, sample)
        if "skelton" in self.targets:
            self.skelton.query(slices, sample)

        for s in slices:
            if "dataflow" in self.targets:
                df_contexts = sample["metadata"]["df_context"]
                slice_classes = [item for item in s["metadata"]["ancestors"] if "class" in item.lower()]
                slice_classes += s["metadata"]["struct_context"]["classes"]
                slice_defs = [item for item in s["metadata"]["ancestors"] if "class" not in item.lower()]
                slice_defs += s["metadata"]["struct_context"]["functions"]

                df_score = 0
                for i, context in enumerate(df_contexts):
                    context_name = context[1]
                    if len(context_name.strip()) < 3:
                        continue
                    decay = max((5 - i) / 5, 0)
                    for slice_cls in slice_classes:
                        if context_name in slice_cls:
                            df_score += 1 * decay
                    for slice_def in slice_defs:
                        if context_name in slice_def:
                            df_score += 1 * decay
                df_score = 1 if df_score > 1 else df_score

                s["scores"].update({"dataflow_score": df_score})

        for s in slices:
            scores = s["scores"].values()
            s["scores"].update({"struct_score": sum(scores) / len(scores)})

        slices = sorted(slices, key=lambda x: x["scores"]["struct_score"], reverse=True)

        return slices
