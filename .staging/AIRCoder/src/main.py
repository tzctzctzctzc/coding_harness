import const
import utils
import data_utils
import evaluation
from database import Database, TokenDatabase
from retriever import (
    DenseRetriver,
    SparseRetriever,
    StructRetriever,
    RepoCoderRetriever,
    SkeltonRetriever,
    StructDenseRetriever,
)
from generator import Generator
from common import RAGConfig
from utils_transformer import get_tokenizer, load_snt_transformer
import prompts
import reranker_context

logger = utils.get_logger()


def repo_coder(data_name, tokenizer_name, slice_size, generator: Generator, use_right_context=False, nsamples=None):
    data = data_utils.get_full_data(data_name)
    data = data[:nsamples] if nsamples is not None else data
    context = "lr" if use_right_context else "l"
    fout = f"outputs/{tokenizer_name}/{data_name}-context_{context}-repocoder_rag-ss{slice_size}.pkl"

    tokenizer_path = const.MODEL_DICT[tokenizer_name]
    tokenizer = get_tokenizer(tokenizer_path)

    retriever = RepoCoderRetriever(tokenizer)
    database = Database(tokenizer, None, slice_size, use_cache=True)

    num_iter = 3

    for i in range(num_iter):
        logger.info(f"repocoder iter {i}")

        rag_data = []
        for sample in utils.tqdm(data):
            database.set_repo(sample["metadata"]["repository"])
            cross_file_slices = database.get_filtered_slices_by_file(sample["metadata"]["file"])
            sample, infile_slices = database.update_infile_context(sample, use_right_context=use_right_context)
            slices = infile_slices + cross_file_slices

            rags = retriever.query(slices, sample)[:20]

            item = {
                "metadata": sample["metadata"],
                "groundtruth": sample["groundtruth"],
                "prompt": sample["prompt"],
                "prompt_input_ids": sample["prompt_input_ids"],
                "rags": rags,
            }
            rag_data.append(item)
        rag_fout = fout.replace(".pkl", f"-rg{i + 1}.pkl")
        rag_data = prompts.build_rag_prompt_by_data(rag_data, 7, tokenizer, 8 * slice_size)
        utils.save_pickle(rag_data, rag_fout)
        gen_fout = generator.left_context_rag(rag_fout)
        data = utils.load_data(gen_fout)
        evaluation.eval(gen_fout)


def air_coder(config: RAGConfig):
    data = data_utils.get_full_data(config.data_name)

    if config.task_ids is not None:
        data = [item for item in data if item["metadata"]["task_id"] in config.task_ids]
    if config.nsamples is not None:
        data = data[: config.nsamples]

    context = "lr" if config.use_right_context else "l"
    fout = f"datasets/{config.tokenizer_name}/{config.data_name}-context_{context}-{config.rag_mode}_rag-ss{config.slice_size}-smooth_k_60.pkl"

    tokenizer_path = const.MODEL_DICT[config.tokenizer_name]
    tokenizer = get_tokenizer(tokenizer_path)

    emb_model = None
    if config.rag_mode == "sparse":
        retriever = SparseRetriever(tokenizer)
    if config.rag_mode == "dense":
        emb_model = load_snt_transformer(const.MODEL_DICT[config.emb_model_name])
        retriever = DenseRetriver(tokenizer, emb_model)
        fout = fout.replace(".pkl", f"-emb_{config.emb_model_name}.pkl")
    if config.rag_mode == "skelton":
        emb_model = load_snt_transformer(const.MODEL_DICT[config.emb_model_name])
        retriever = SkeltonRetriever(tokenizer, emb_model)
        fout = fout.replace(".pkl", f"-emb_{config.emb_model_name}-skelton.pkl")

    if config.rag_mode == "struct":
        emb_model = load_snt_transformer(const.MODEL_DICT[config.emb_model_name])
        retriever = StructRetriever(tokenizer, emb_model, targets=config.struct_targets, dataflow_src=config.dataflow_src, lang="python")
        target_str = "_".join(config.struct_targets)
        fout = fout.replace(".pkl", f"-emb_{config.emb_model_name}-struct_{target_str}.pkl")
    if config.rag_mode == "struct_dense":
        emb_model = load_snt_transformer(const.MODEL_DICT[config.emb_model_name])
        retriever = StructDenseRetriever(tokenizer, emb_model, config.struct_targets)
        target_str = "_".join(config.struct_targets)
        fout = fout.replace(".pkl", f"-emb_{config.emb_model_name}-struct_{target_str}.pkl")

    if config.database_type == "cAST":
        logger.info("using cAST for code slicing")
        database = Database(tokenizer, emb_model, config.slice_size, use_cache=True, skelton=True, lang=config.lang)
    elif config.database_type == "token":
        logger.info("using token limit for code slicing")
        database = TokenDatabase(tokenizer, emb_model, config.slice_size, use_cache=True)

    rag_data = []
    for sample in utils.tqdm(data):
        database.set_repo(sample["metadata"]["repository"])
        database.update_infile_context(sample, config.use_right_context, config.double_infile_context)
        slices = database.get_filtered_slices_by_sample(sample)

        rags = retriever.query(slices, sample)[:10]

        item = {
            "metadata": sample["metadata"],
            "groundtruth": sample["groundtruth"],
            "prompt": sample["prompt"],
            "prompt_input_ids": sample["prompt_input_ids"],
            "rags": rags,
        }
        rag_data.append(item)
    utils.save_pickle(rag_data, fout)

    return fout


class Commands:
    def llm_df(self, fpath, lang):
        import llm_dep_ext

        llm_dep_ext.run(fpath, lang)

    def repo_coder(self):
        tokenizer_name = "starcoder2-3b"
        tokenizer_path = const.MODEL_DICT[tokenizer_name]
        generator = Generator(tokenizer_path)

        repo_coder(data_name="cceval", tokenizer_name=tokenizer_name, slice_size=800, generator=generator)
        repo_coder(data_name="repoeval", tokenizer_name=tokenizer_name, slice_size=800, generator=generator)
        repo_coder(data_name="cceval-java", tokenizer_name=tokenizer_name, slice_size=800, generator=generator)
        repo_coder(data_name="cceval-csharp", tokenizer_name=tokenizer_name, slice_size=800, generator=generator)
        repo_coder(data_name="cceval-ts", tokenizer_name=tokenizer_name, slice_size=800, generator=generator)

    def coderag(self):
        fpath = "datasets/coderag/repoeval-df-d-s-context8000-starcoder2-3b-formatted.jsonl"

        tokenizer_name = "starcoder2-3b"
        tokenizer_path = const.MODEL_DICT[tokenizer_name]
        generator = Generator(tokenizer_path)

        pred_fpath = generator.left_context_rag(fpath)
        evaluation.eval(pred_fpath)

    def air_coder(self):
        tokenizer_name = "starcoder2-3b"
        tokenizer_path = const.MODEL_DICT[tokenizer_name]
        tokenizer = get_tokenizer(tokenizer_path)
        generator = Generator(tokenizer_path)

        # available metrics: ['sparse', 'dense', 'file_es', 'file_dist', 'class_es', 'def_es', 'skelton', 'dataflow']
        metrics = ["sparse", "dense", "file_es", "file_dist", "class_es", "def_es", "dataflow"]

        rag_config = RAGConfig(
            data_name="cceval",
            # data_name="repoeval",
            rag_mode="struct",
            tokenizer_name=tokenizer_name,
            slice_size=1000,
            emb_model_name="unixcoder-base",
            struct_targets=metrics,
            database_type="cAST",
            lang="python",
            dataflow_src="llm",
            nsamples=None,
        )

        max_prompt_length = 8000
        num_rags = 10
        logger.info(rag_config.model_dump_json(indent=4))

        rag_out = air_coder(rag_config)
        rag_data = utils.load_data(rag_out)[:200]
        rag_prompt_data = prompts.build_rag_prompt_by_data(rag_data, num_rags, tokenizer, max_prompt_length)
        rag_prompt_fout = rag_out.replace(".pkl", f"-context{max_prompt_length}.pkl")
        utils.save_pickle(rag_prompt_data, rag_prompt_fout)
        pred_fpath = generator.left_context_rag(rag_prompt_fout)
        evaluation.eval(pred_fpath)

    def air_coder_adaptive(self, data_name):
        gen_model_path = "/sda/models/starcoder2-3b"
        tokenizer = get_tokenizer(gen_model_path)

        model_path, split_fout = reranker_context.query_aware_train(data_name, 7)
        pred_fout = reranker_context.load_and_eval(model_path, data_name, tokenizer, split_fout)
        data = utils.load_data(pred_fout)
        rag_prompt_data = prompts.build_rag_prompt_by_data(data, 10, tokenizer, 8000)
        rag_prompt_fout = pred_fout.replace(".pkl", f"-context{8000}.pkl")
        utils.save_data(rag_prompt_data, rag_prompt_fout)
        generator = Generator(gen_model_path)
        gen_fout = generator.left_context_rag(rag_prompt_fout)
        evaluation.eval(gen_fout)


if __name__ == "__main__":
    from fire import Fire

    Fire(Commands)
