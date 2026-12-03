"""Write F16 Qwen2 base checkpoints using llama.cpp's tensor-name map and GGUF writer."""
import json
import struct
import sys
import types
from pathlib import Path
import numpy as np

def main(model, output, gguf_path):
    # Only the writer is needed. Avoid loading unrelated SentencePiece and model-card readers.
    package = types.ModuleType("gguf")
    package.__path__ = [str(gguf_path)]
    sys.modules["gguf"] = package
    from gguf.constants import MODEL_ARCH, LlamaFileType
    from gguf.tensor_mapping import get_tensor_name_map
    from gguf.gguf_writer import GGUFWriter
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    tok = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    if vocab.get("\u010a") != 198 or vocab.get("\u0120") != 220:
        raise ValueError("Qwen newline or space token failed the vocabulary check")
    w = GGUFWriter(output.with_suffix(".partial"), "qwen2")
    w.add_name(model.name)
    w.add_file_type(LlamaFileType.MOSTLY_F16)
    w.add_block_count(config["num_hidden_layers"])
    w.add_context_length(config["max_position_embeddings"])
    w.add_embedding_length(config["hidden_size"])
    w.add_feed_forward_length(config["intermediate_size"])
    w.add_head_count(config["num_attention_heads"])
    w.add_head_count_kv(config["num_key_value_heads"])
    w.add_layer_norm_rms_eps(config["rms_norm_eps"])
    w.add_rope_freq_base(config["rope_theta"])
    size = config["vocab_size"]
    tokens = [f"[PAD{i}]" for i in range(size)]
    types_ = [5] * size
    for token, index in tok["model"]["vocab"].items():
        tokens[index], types_[index] = token, 1
    for obj in tok["added_tokens"]:
        tokens[obj["id"]], types_[obj["id"]] = obj["content"], 3 if obj["special"] else 4
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types_)
    w.add_token_merges([x if isinstance(x,str) else " ".join(x) for x in tok["model"]["merges"]])
    w.add_bos_token_id(config["bos_token_id"])
    w.add_eos_token_id(config["eos_token_id"])
    w.add_pad_token_id(config["eos_token_id"])
    w.add_add_bos_token(False)
    mapping = get_tensor_name_map(MODEL_ARCH.QWEN2, config["num_hidden_layers"])
    index = model/"model.safetensors.index.json"
    filenames = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    for filename in filenames:
        path = model/filename
        with path.open("rb") as f:
            length = struct.unpack("<Q",f.read(8))[0]
            specs = json.loads(f.read(length))
        for name,spec in specs.items():
            if name=="__metadata__":continue
            key = mapping.get_name(name,try_suffixes=(".weight",".bias"))
            if key is None:raise ValueError(name)
            dtype = {"BF16":"<u2","F16":"<f2","F32":"<f4"}[spec["dtype"]]
            shape = tuple(spec["shape"])
            raw = np.memmap(path,dtype=dtype,mode="r",offset=8+length+spec["data_offsets"][0],shape=shape)
            if spec["dtype"]=="BF16":
                raw = (raw.astype(np.uint32) << 16).view(np.float32)
            w.add_tensor(key,raw.astype(np.float32 if len(shape)==1 else np.float16,copy=False))
        print("mapped",filename,flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    output.with_suffix(".partial").replace(output)
    print("ready",output,flush=True)

if __name__=="__main__":
    main(*map(Path, sys.argv[1:]))

