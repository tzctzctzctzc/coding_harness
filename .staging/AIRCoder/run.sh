### Dependency Extraction
uv run src/main.py llm_df --fpath datasets/cceval/line_completion.jsonl --lang python


### Reproduce RepoCoder
uv run src/main.py repo_coder

### Reproduce CodeRAG
uv run src/main.py coderag

### Reproduce AIRCoder
uv run src/main.py air_coder