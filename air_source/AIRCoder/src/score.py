import editdistance
import utils
from pathlib import Path
from sentence_transformers import SentenceTransformer


def jaccard_similarity(tokenized_text1: list[int], tokenized_text2: list[int]):
    set1 = set(tokenized_text1)
    set2 = set(tokenized_text2)
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return float(intersection) / union


def edit_similarity(text1, text2):
    es = 1 - (editdistance.eval(text1, text2) / max(len(text1), len(text2)))
    return es


def norm_ed(text1, text2):
    return editdistance.eval(text1, text2) / max(len(text1), len(text2))


def dense_similarity(query: str, candidates: list[str], emb_model: SentenceTransformer):
    query_embeddings = emb_model.encode([query])
    cand_batches = utils.batch_list(candidates, 10)
    sims = []
    for batch in cand_batches:
        code_embeddings = emb_model.encode(batch)
        similarity = emb_model.similarity(query_embeddings, code_embeddings)[0]
        sims.extend(similarity.tolist())

    return sims


def file_distance(fpath1, fpath2) -> int:
    fpath1_obj = Path(fpath1)
    fpath2_obj = Path(fpath2)
    f1 = fpath1_obj.parts
    f2 = fpath2_obj.parts
    common_length = 0

    for i, (folder1, folder2) in enumerate(zip(f1, f2)):
        if folder1 == folder2:
            common_length += 1
        else:
            break
    d1 = len(f1) - common_length
    d2 = len(f2) - common_length

    return d1 + d2


def min_max_normalize(data: list[int]):
    min_dist = min(data)
    max_dist = max(data)

    if min_dist == max_dist:
        return [0.5] * len(data)
    else:
        return [(d - min_dist) / (max_dist - min_dist) for d in data]
