import const
import utils
from astchunk.astchunk_builder import ASTChunkBuilder
from utils_transformer import get_tokenizer
from utils_repo import slice_code_ast

def run():
    tokenizer = get_tokenizer(const.MODEL_DICT["starcoder2-3b"])
    configs = {
        "max_chunk_size": 1000,  # Maximum token counts per chunk
        "language": "python",  # Supported: python, java, csharp, typescript
        "metadata_template": "default",  # Metadata format for output
    }
    chunker = ASTChunkBuilder(tokenizer, **configs)

    code = utils.read_file(const.DEMO_REPO_CONTEXT)

    chunks = slice_code_ast(code, const.DEMO_REPO_CONTEXT, chunker)

    for i, chunk in enumerate(chunks):
        print(f"[Chunk {i + 1}]")
        print(tokenizer.decode(chunk['input_ids']))
        print(f"Metadata: {chunk['metadata']}")
        print("-" * 50)
    
