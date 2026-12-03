import json
import os
import random
from datetime import datetime

import jsonlines
from loguru import logger
from tqdm import auto as tqdm_lib
import sys
from pprint import pprint
import torch
import pickle

pprint = pprint


def get_logger():
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    return logger


logger = get_logger()


def save_model(model, fpath):
    logger.info(f"saving model weights to {fpath}")
    torch.save(model.state_dict(), fpath)


def load_model(model, fpath):
    logger.info(f"loading ckpt weights from {fpath}")
    state_dict = torch.load(fpath, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model


def save_tensor(obj, fpath):
    os.makedirs(os.path.dirname(fpath), exist_ok=True)

    torch.save(obj, fpath)


def load_pickle(fpath):
    assert str(fpath).endswith(".pkl")
    logger.debug(f"loading pickle file from {fpath}")

    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    with open(fpath, "rb") as file:
        loaded_data = pickle.load(file)
        return loaded_data


def save_pickle(data, fpath):
    assert str(fpath).endswith(".pkl")
    logger.info(f"saving pickle file to {fpath}")

    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    with open(fpath, "wb") as file:
        pickle.dump(data, file)


def load_jsonl(fpath, nsamples: int = None):
    assert str(fpath).endswith(".jsonl")

    if nsamples is not None:
        data_iter = jsonlines.open(fpath).iter()
        result = [next(data_iter) for _ in range(nsamples)]
        return result
    else:
        return [item for item in jsonlines.open(fpath).iter()]


def save_jsonl(obj, fpath, mode="w"):
    assert str(fpath).endswith(".jsonl")
    logger.info(f"a jsonl file is saved to: {fpath}")
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    with jsonlines.open(fpath, mode) as f:
        f.write_all(obj)


def load_data(fpath):
    assert str(fpath).endswith(".jsonl") or str(fpath).endswith(".pkl")

    if str(fpath).endswith(".jsonl"):
        return load_jsonl(fpath)

    if str(fpath).endswith(".pkl"):
        return load_pickle(fpath)


def save_data(obj, fpath, mode="w"):
    assert str(fpath).endswith(".jsonl") or str(fpath).endswith(".pkl")

    if str(fpath).endswith(".jsonl"):
        return save_jsonl(obj, fpath, "w")

    if str(fpath).endswith(".pkl"):
        return save_pickle(obj, fpath)


def load_json(fpath):
    assert str(fpath).endswith(".json")
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def save_json(obj: dict, fpath):
    assert str(fpath).endswith(".json")
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    with open(fpath, "w") as f:
        json.dump(obj, f, indent=4)


def read_file(fpath):
    try:
        with open(fpath, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError as e:
        print(f"{fpath}: {e}")
        return None


def filter_data(data, fout):
    ext = str(fout)
    assert ext.endswith(".jsonl") or ext.endswith(".pkl")

    if os.path.exists(fout):
        logger.info(f"found existed output file {fout}")

        if ext.endswith(".jsonl"):
            existed = load_jsonl(fout)
        if ext.endswith(".pkl"):
            existed = load_pickle(fout)

        existed_ids = [item["metadata"]["task_id"] for item in existed]
        return [item for item in data if item["metadata"]["task_id"] not in existed_ids]
    else:
        return data


def batch_list(lst, k):
    return [lst[i : i + k] for i in range(0, len(lst), k)]


def batch_list_random(lst, k):
    shuffled = lst.copy()
    random.shuffle(shuffled)

    return batch_list(shuffled, k)


def chunk_input_ids(input_ids, chunk_size, first_chunk="left"):
    if first_chunk == "left":
        chunks = [input_ids[i : i + chunk_size] for i in range(0, len(input_ids), chunk_size)]

    if first_chunk == "right":
        chunks = [input_ids[max(0, i - chunk_size) : i] for i in range(len(input_ids), 0, -chunk_size)][::-1]

    return chunks


def chunk_text(tokenizer, text, chunk_size, first_chunk="left", return_text=False):
    input_ids = tokenizer(text)["input_ids"]

    chunks = chunk_input_ids(input_ids, chunk_size, first_chunk)

    if return_text:
        return tokenizer.batch_decode(chunks)
    else:
        return chunks


def shift_with_padding(input_ids_batch, shifts, pad_token_id):
    batch = []
    for input_ids, shift in zip(input_ids_batch, shifts):
        paddings = [pad_token_id] * shift
        input_ids = input_ids[:-shift].tolist()
        input_ids = paddings + input_ids
        batch.append(input_ids)

    return batch


def get_date_time_str():
    now = datetime.now()
    datetime_str = now.strftime("%Y-%m-%d_%H-%M")
    return datetime_str


def setup_proxy():
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"


## tqdm
class EmptyTqdm:
    """Dummy tqdm which doesn't do anything."""

    def __init__(self, *args, **kwargs):  # pylint: disable=unused-argument
        self._iterator = args[0] if args else None

    def __iter__(self):
        return iter(self._iterator)

    def __getattr__(self, _):
        """Return empty function."""

        def empty_fn(*args, **kwargs):  # pylint: disable=unused-argument
            return

        return empty_fn

    def __enter__(self):
        return self

    def __exit__(self, type_, value, traceback):
        return


_tqdm_active = True


class _tqdm_cls:
    def __call__(self, *args, **kwargs):
        if _tqdm_active:
            return tqdm_lib.tqdm(*args, **kwargs)
        else:
            return EmptyTqdm(*args, **kwargs)

    def set_lock(self, *args, **kwargs):
        self._lock = None
        if _tqdm_active:
            return tqdm_lib.tqdm.set_lock(*args, **kwargs)

    def get_lock(self):
        if _tqdm_active:
            return tqdm_lib.tqdm.get_lock()


tqdm = _tqdm_cls()


def is_progress_bar_enabled() -> bool:
    """Return a boolean indicating whether tqdm progress bars are enabled."""
    global _tqdm_active
    return bool(_tqdm_active)


def enable_progress_bar():
    """Enable tqdm progress bar."""
    global _tqdm_active
    _tqdm_active = True


def disable_progress_bar():
    """Enable tqdm progress bar."""
    global _tqdm_active
    _tqdm_active = False
