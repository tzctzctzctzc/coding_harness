# AIRCoder: Multi-Dimensional Retrieval for Repository-Level Code Completion

AIRCoder is a multi-dimensional retrieval framework designed to enhance repository-level code completion. It integrates eight complementary metrics across three dimensions: textual similarity, dependency existence, and structural hierarchy. By employing a structure-preserving chunking strategy and a lightweight fusion module, AIRCoder adaptively retrieves the most relevant context for each query.

## Project Architecture
The project is modularly designed with the following core components:
- `src/astchunk/`: AST-based, structure-aware code chunking.
- `src/draco/`: Dataflow analysis for logic-level dependency extraction.
- `src/retriever.py`: Multi-metric retrievers (Sparse, Dense, Struct, Skeleton, etc.).
- `src/database.py`: Vector database and cache management (Python, Java, C#, TS).
- `src/generator.py`: Generation core interfacing with LLMs (Starcoder2, Qwen, etc.).
- `src/main.py`: Main entry point for RepoCoder, CodeRAG, and AIRCoder pipelines.

## Configuration
1. **Environment**:
   - Ensure `uv` is installed.
   - Install dependencies: `uv sync`
2. **Setup**:
   - Configure `REPOS_ROOT` and `MODEL_ROOT` in `src/const.py`.
   - Place datasets (RepoEval, CrossCodeEval) in the `datasets/` directory.
3. **Cache**:
   - AST chunks and vector indices are automatically cached in `cache/` during the first run.

## Usage
Execute tasks via `run.sh` or `src/main.py`:

### Dependency Extraction
```bash
uv run src/main.py llm_df --fpath datasets/cceval/line_completion.jsonl --lang python
```

### Run AIRCoder
```bash
uv run src/main.py air_coder
```
*Modify `RAGConfig` in `src/main.py` (e.g., metrics, slice_size, max_prompt_length) to tune performance.*

### Baselines (RepoCoder / CodeRAG)
```bash
uv run src/main.py repo_coder
uv run src/main.py coderag
```

## Datasets
Please obtain the full completion task data and repository files from the following GitHub repositories:
- **RepoEval**: https://github.com/microsoft/CodeT/tree/main/RepoCoder
- **CrossCodeEval**: https://crosscodeeval.github.io/