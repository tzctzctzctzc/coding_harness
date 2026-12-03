import os

from loguru import logger

import const
import utils
from astchunk.astchunk_builder import ASTChunkBuilder
from utils_transformer import count_tokens

black_file_list = ["config_batch_dict.py"]


def get_ext(lang):
    if lang == 'python':
        return '.py'
    if lang == 'java':
        return '.java'
    if lang == 'csharp':
        return '.cs'
    if lang == 'typescript':
        return '.ts'


def get_repo_files(name, ext=".py"):
    root_dir = f"{const.REPOS_ROOT}/{name}"
    logger.debug(f"Getting files from {root_dir}")
    target_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if os.path.islink(file_path):
                continue
            if file.endswith(ext):
                target_files.append(file_path)

    if ext == '.ts':
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                file_path = os.path.join(root, file)
                if os.path.islink(file_path):
                    continue
                if file.endswith('.tsx'):
                    target_files.append(file_path)

    return target_files


def slice_repo(name, tokenizer, slice_size, lang='python'):
    ext = get_ext(lang)
    files = get_repo_files(name, ext)
    assert len(files) > 0
    result = []
    for file in files:
        code = utils.read_file(file).strip()
        input_ids = tokenizer(code)["input_ids"]
        chunks = utils.chunk_input_ids(input_ids, slice_size)
        start_line = 0
        for i, chunk in enumerate(chunks):
            chunk_text = tokenizer.decode(chunk)
            num_lines = len(chunk_text.split('\n'))
            result.append(
                {
                    "input_ids": chunk,
                    "metadata": {
                        "start_line_no": start_line,
                        "end_line_no": start_line + num_lines,
                        "file": file.replace(f"{const.REPOS_ROOT}/{name}/", ""),
                    },
                }
            )
            start_line += num_lines

    for i, item in enumerate(result):
        item.update({"id": i})

    return result


def slice_code_ast(code, rel_file_path, ast_chunker: ASTChunkBuilder):
    configs = ast_chunker.configs
    result = []
    configs["repo_level_metadata"] = {"filepath": rel_file_path}
    chunks = ast_chunker.chunkify(code, **configs)

    for i, chunk in enumerate(chunks):
        chunk_meta = chunk["metadata"]
        chunk_meta.update({"token_count": count_tokens(ast_chunker.tokenizer, chunk["content"])})
        result.append({"input_ids": ast_chunker.tokenizer(chunk["content"])["input_ids"], "metadata": chunk_meta})

    return result


def slice_repo_ast(repo_name, ast_chunker: ASTChunkBuilder):
    configs = ast_chunker.configs
    lang = ast_chunker.language
    ext = get_ext(lang)
    files = get_repo_files(repo_name, ext)
    assert len(files) > 0

    result = []
    for file in utils.tqdm(files):
        if os.path.basename(file) in black_file_list:
            continue
        configs["repo_level_metadata"] = {"filepath": file}
        code = utils.read_file(file)

        if code is None:
            continue
        if len(code.strip()) == 0:
            continue

        rel_file_path = file.replace(f"{const.REPOS_ROOT}/{repo_name}/", "")
        result.extend(slice_code_ast(code, rel_file_path, ast_chunker))

    for i, item in enumerate(result):
        item.update({"id": i})

    return result


def count_repo_tokens(name, tokenizer):
    repo_files = get_repo_files(name)
    codes = "".join([utils.read_file(f) for f in repo_files])

    n_tokens = count_tokens(tokenizer, codes)
    logger.info(f"{name}: {n_tokens}")
    return n_tokens