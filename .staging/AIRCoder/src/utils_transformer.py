import math
import os
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer, models

import torch

import utils

logger = utils.get_logger()


def count_tokens(tokenizer, text: str):
    return len(tokenizer(text)["input_ids"])


@dataclass
class Token:
    token: str
    id: int


@dataclass
class SpecialTokens:
    file_sep: Token
    fim_prefix: Token
    fim_middle: Token
    fim_suffix: Token


def get_special_tokens(tokenizer):
    tokenizer_path = tokenizer.name_or_path
    if "starcoder2" in tokenizer_path:
        file_sep = "<file_sep>"
        prefix_token, middle_token, suffix_token = "<fim_prefix>", "<fim_middle>", "<fim_suffix>"
    elif "Qwen2.5-Coder" in tokenizer_path:
        file_sep = "<|file_sep|>"
        prefix_token, middle_token, suffix_token = "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"
    else:
        logger.info(f"tokenizer `{tokenizer.name_or_path}` do not support fim")
        return None

    tokens = SpecialTokens(
        file_sep=Token(file_sep, tokenizer.convert_tokens_to_ids(file_sep)),
        fim_prefix=Token(prefix_token, tokenizer.convert_tokens_to_ids(prefix_token)),
        fim_middle=Token(middle_token, tokenizer.convert_tokens_to_ids(middle_token)),
        fim_suffix=Token(suffix_token, tokenizer.convert_tokens_to_ids(suffix_token)),
    )

    return tokens


def get_tokenizer(model_path):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    logger.info(f"loading tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    special_tokens = get_special_tokens(tokenizer)
    if special_tokens is not None:
        tokenizer.file_sep_token = special_tokens.file_sep.token
        tokenizer.file_sep_id = special_tokens.file_sep.id
        tokenizer.fim_prefix_token = special_tokens.fim_prefix.token
        tokenizer.fim_prefix_id = special_tokens.fim_prefix.id
        tokenizer.fim_middle_token = special_tokens.fim_middle.token
        tokenizer.fim_middle_id = special_tokens.fim_middle.id
        tokenizer.fim_suffix_token = special_tokens.fim_suffix.token
        tokenizer.fim_suffix_id = special_tokens.fim_suffix.id

    return tokenizer


def get_tokenizer_name(tokenizer):
    name_or_path = tokenizer.name_or_path
    return os.path.basename(name_or_path)


def get_max_input_len(model: SentenceTransformer):
    return model[0].auto_model.config.max_position_embeddings


def get_model_max_input_len(model):
    print(model.config)


def get_model(model_path):
    logger.info(f"loading model from {model_path}")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path).to(device="cuda", dtype=torch.bfloat16)
    return model


def load_snt_transformer(model_path):
    logger.info(f"loading sentence transformer from {model_path}")
    word_embedding_model = models.Transformer(model_path, max_seq_length=1024)

    pooling_model = models.Pooling(
        word_embedding_model.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=False,
        pooling_mode_cls_token=True,
        pooling_mode_max_tokens=False,
    )

    model = SentenceTransformer(modules=[word_embedding_model, pooling_model], trust_remote_code=True, device="cuda")
    print(model)

    return model


def gpu_stats(device):
    used_memory = torch.cuda.memory_allocated(device)
    logger.info(f"gpu memory: {used_memory / 1024**3:.2f} GB")


def model_stats(model):
    trainable_params = [{"name": name, "param": param} for name, param in model.named_parameters() if param.requires_grad]
    trainable_weights = []
    for item in trainable_params:
        count = math.prod([i for i in item["param"].shape])
        trainable_weights.append(count)
    logger.info(f"num params: {sum(trainable_weights)}")


def print_param(model, target_name):
    for name, param in model.named_parameters():
        if target_name in name:
            logger.info(name)
            logger.info(param)
