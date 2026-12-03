REPOEVAL_DATA_RAW = "/sda/datasets/repoeval/api.jsonl"
REPOEVAL_DATA = "datasets/repoeval/api.jsonl"

REPOS_ROOT = "/sda/datasets/repos"
CCEVAL_DATA_RAW = "/sda/datasets/cceval/python/line_completion.jsonl"
CCEVAL_DATA = "datasets/cceval/line_completion-pred_df.jsonl"
CCEVAL_SPLIT_FILE = "datasets/cceval/splits-6_2_2.json"

CCEVAL_DATA_JAVA = "datasets/cceval/line_completion-java-pred_df.jsonl"
CCEVAL_DATA_CSHARP = "datasets/cceval/line_completion-csharp-pred_df.jsonl"
CCEVAL_DATA_TS = "datasets/cceval/line_completion-ts-pred_df.jsonl"

RECCEVAL_DATA_RAW = "/sda/datasets/recceval/completion.jsonl"
RECCEVAL_DATA = "datasets/recceval/completion.jsonl"

CCEVAL_DEMO_DATA = "datasets/cceval_demo.jsonl"
DEMO_REPO = "turboderp-exllama-a544085"
DEMO_REPO_CONTEXT = "/sda/datasets/repos/turboderp-exllama-a544085/generator.py"

MODEL_ROOT = "/sda/models"
MODELS = [
    "Qwen3-8B",
    "deepseek-coder-1.3b-base",
    "deepseek-coder-6.7b-base",
    "starcoderbase-3b",
    "starcoder2-3b",
    "starcoder2-7b",
    "Qwen2.5-Coder-3B",
    "Qwen2.5-Coder-7B",
    "CodeRankEmbed",
    "Qwen3-Reranker-0.6B",
    "nomic-embed-text-v1.5",
    "unixcoder-base",
    "RLRetriever",
]
MODEL_DICT = {k: f"{MODEL_ROOT}/{k}" for k in MODELS}

SLICE_SIZE = 500
CODE_PROMPT_LENGTH = 1000
MAX_GEN_TOKENS = 48
NUM_MEM_TOKEN = 10

DRACO_GRAPH_DIR = "draco/graphs"
