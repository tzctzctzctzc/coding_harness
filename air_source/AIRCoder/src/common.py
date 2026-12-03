from typing import Literal, List, Optional
from pydantic import BaseModel, field_validator


class RAGConfig(BaseModel):
    data_name: Literal["cceval", "repoeval", "cceval-java", "cceval-csharp", "cceval-ts"]
    rag_mode: str
    tokenizer_name: str
    slice_size: int
    emb_model_name: Literal["unixcoder-base", "RLRetriever"] = "unixcoder-base"
    struct_targets: List[str] = []
    use_right_context: bool = False
    task_ids: Optional[List[str]] = None
    nsamples: Optional[int] = None
    double_infile_context: bool = False
    dataflow_src: Literal["draco", "llm"] = "draco"
    database_type: str = "cAST"
    lang: Literal["python", "java", "csharp", "typescript"] = "python"

    @field_validator("struct_targets")
    @classmethod
    def validate_struct_targets(cls, v):
        allowed = ["sparse", "dense", "file_es", "file_dist", "class_es", "def_es", "skelton", "dataflow"]

        for t in v:
            if t not in allowed:
                raise ValueError(f"struct_targets contains invalid value: {t}. Allowed values are: {allowed}")

        return v
