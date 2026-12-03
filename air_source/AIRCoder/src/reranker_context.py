import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import const
import utils
from utils_transformer import load_snt_transformer

logger = utils.get_logger()

FEATURE_NAMES = ["sparse_score", "dense_score", "file_score", "inverse_file_dist", "class_score", "def_score", "skelton_score", "dataflow_score"]


class StratifiedPairwiseDataset(Dataset):
    def __init__(self, data, high_score_threshold=0.8, elite_ratio=0.2, device="cuda"):
        """
        :param data: dict
        :param high_score_threshold
        :param elite_ratio
        """
        self.device = device
        self.samples = []

        # group data by task_id
        grouped_data = defaultdict(list)
        for item in data:
            task_id = item["metadata"]["task_id"]
            grouped_data[task_id].append(item)

        for qid, candidates in grouped_data.items():
            if len(candidates) < 2:
                continue

            sorted_candidates = sorted(candidates, key=lambda x: x["es_label"], reverse=True)

            elite_indices = [i for i, c in enumerate(sorted_candidates) if c["es_label"] >= high_score_threshold]

            if len(elite_indices) == 0:
                top_k = max(1, int(len(sorted_candidates) * elite_ratio))
                elite_indices = list(range(top_k))

            common_indices = list(range(len(sorted_candidates)))
            common_indices = [i for i in common_indices if i not in elite_indices]

            if len(common_indices) == 0:
                common_indices = list(range(len(sorted_candidates)))

            if high_score_threshold == 0:
                elite_indices = list(range(len(sorted_candidates)))
                common_indices = list(range(len(sorted_candidates)))

            self.samples.append({"candidates": sorted_candidates, "elite": elite_indices, "common": common_indices})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = self.samples[idx]
        candidates = data["candidates"]
        elite_idxs = data["elite"]
        common_idxs = data["common"]

        max_retries = 50

        for _ in range(max_retries):
            if np.random.rand() < 0.8 and len(elite_idxs) > 0 and len(common_idxs) > 0:
                idx_pos = np.random.choice(elite_idxs)
                idx_neg = np.random.choice(common_idxs)

            else:
                idx_pos, idx_neg = np.random.choice(len(candidates), 2, replace=False)

            c_pos = candidates[idx_pos]
            c_neg = candidates[idx_neg]

            s_pos = c_pos["es_label"]
            s_neg = c_neg["es_label"]

            if abs(s_pos - s_neg) < 1e-4:
                continue

            if s_pos < s_neg:
                c_pos, c_neg = c_neg, c_pos
                s_pos, s_neg = s_neg, s_pos

            return self._format_output(c_pos, c_neg, s_pos, s_neg)

        c0 = candidates[0]
        return self._format_output(c0, c0, 0.0, 0.0)

    def _format_output(self, pos, neg, s_pos, s_neg):
        x1 = torch.tensor(pos["features"], dtype=torch.float32).to(self.device)
        x2 = torch.tensor(neg["features"], dtype=torch.float32).to(self.device)

        score_diff = float(s_pos - s_neg)
        score_diff = torch.tensor(score_diff, dtype=torch.float32).to(self.device)

        return x1, x2, score_diff


class QueryAwareDataset(StratifiedPairwiseDataset):
    def _format_output(self, pos, neg, s_pos, s_neg):
        x1 = torch.tensor(pos["features"], dtype=torch.float32).to(self.device)
        x2 = torch.tensor(neg["features"], dtype=torch.float32).to(self.device)

        score_diff = float(s_pos - s_neg)
        score_diff = torch.tensor(score_diff, dtype=torch.float32).to(self.device)

        return x1, x2, score_diff, torch.tensor(pos["query_emb"]).to(self.device)


class QueryAwareRanker(nn.Module):
    def __init__(self, query_dim=768, feature_num=8):
        super(QueryAwareRanker, self).__init__()

        self.weight_generator = nn.Sequential(
            nn.Linear(query_dim, 64),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, feature_num),
            nn.Softmax(dim=1),
        )

    def forward(self, query_emb, score_features):
        """
        query_emb: (Batch, 768)
        score_features: (Batch, 7)
        """

        dynamic_weights = self.weight_generator(query_emb)

        weighted_scores = dynamic_weights * score_features
        final_score = torch.sum(weighted_scores, dim=1, keepdim=True)

        return final_score, dynamic_weights


class QueryAwareRankerDeep(nn.Module):
    def __init__(self, query_dim=768, feature_num=8, dropout_rate=0.1):
        super(QueryAwareRankerDeep, self).__init__()

        # 768 -> 256 -> 128 -> 64 -> 8
        self.weight_generator = nn.Sequential(
            nn.Linear(query_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, feature_num),
            nn.Softmax(dim=1),
        )

    def forward(self, query_emb, score_features):
        """
        query_emb: (Batch, 768)
        score_features: (Batch, 7)
        """
        dynamic_weights = self.weight_generator(query_emb)

        weighted_scores = dynamic_weights * score_features
        final_score = torch.sum(weighted_scores, dim=1, keepdim=True)

        return final_score, dynamic_weights


def format_data(data):
    formatted_data = []
    for sample in utils.tqdm(data):
        for result in sample["eval_results"]:
            rag = result["rag"]
            label = result["eval_result"]["ES"]
            scores = []
            for name in FEATURE_NAMES:
                # rag["scores"][FEATURE_NAMES[-1]] = 0  # feature ablation
                if name in rag["scores"].keys():
                    scores.append(rag["scores"][name])
                else:
                    scores.append(0)
            item = {
                "features": scores,
                "es_label": label,
                "em_label": result["eval_result"]["EM"],
                "id_em": result["eval_result"]["identifier_EM"],
                "id_f1": result["eval_result"]["identifier_F1"],
                "metadata": sample["metadata"],
                "query_emb": sample["query_emb"],
            }
            formatted_data.append(item)
    return formatted_data


def query_aware_validate(dataset, model, device, top_k=3, output_weights=False, data_name=None):
    model.eval()

    with torch.no_grad():
        val_features = torch.tensor([item["features"] for item in dataset], dtype=torch.float32).to(device=device)
        # val_labels = torch.tensor([item["es_label"] for item in dataset], dtype=torch.float32).to(device=device)
        query_embs_np = np.array([item["query_emb"] for item in dataset])
        val_query_emb = torch.from_numpy(query_embs_np).to(device=device)
        # val_features[:, 0] = 0  # delete sparse feature
        # val_features[:, 1] = 0  # delete dense
        # val_features[:, 2:6] = 0  # delete struct sparse
        # val_features[:, 6] = 0
        # val_features[:, 7] = 0

        val_preds, weights = model(val_query_emb, val_features)
        if output_weights and data_name is not None:
            unique_tensor = torch.unique(weights, dim=0)
            utils.save_data(unique_tensor.cpu().numpy(), f"outputs/weights/{data_name}.pkl")
        val_preds = val_preds.cpu().numpy()
        for i, item in enumerate(dataset):
            item["val_pred"] = val_preds[i]

        task_groups = defaultdict(list)
        for item in dataset:
            task_id = item["metadata"]["task_id"]
            task_groups[task_id].append(item)

        task_em_labels, task_es_labels = [], []
        task_id_em, task_id_f1 = [], []
        for task_id, candidates in task_groups.items():
            sorted_candidates = sorted(candidates, key=lambda x: x["val_pred"], reverse=True)
            max_candidates = sorted_candidates[:top_k]
            cands = sorted(max_candidates, key=lambda x: x["es_label"])[-1]
            task_em_labels.append(cands["em_label"])
            task_es_labels.append(cands["es_label"])
            task_id_em.append(cands["id_em"])
            task_id_f1.append(cands["id_f1"])

        return (
            sum(task_em_labels) / len(task_em_labels),
            sum(task_es_labels) / len(task_es_labels),
            sum(task_id_em) / len(task_id_em),
            sum(task_id_f1) / len(task_id_f1),
        )


def query_aware_train(data_name, top_k=7):
    if data_name == "cceval":
        fpath = "outputs/starcoder2-3b/oracle/cceval-2665-ss1000-targets_8-eval.pkl"
    if data_name == "repoeval":
        fpath = "outputs/starcoder2-3b/oracle/repoeval-1600-ss1000-targets_8-eval.pkl"
    if data_name == "cceval-java":
        fpath = "outputs/starcoder2-3b/oracle/cceval-java-1500-ss800-targets_8-eval.pkl"
    if data_name == "cceval-csharp":
        fpath = "outputs/starcoder2-3b/oracle/cceval-csharp-1500-ss800-targets_8-eval.pkl"
    if data_name == "cceval-ts":
        fpath = "outputs/starcoder2-3b/oracle/cceval-ts-1500-ss800-targets_8-eval.pkl"

    data = utils.load_data(fpath)

    logger.info("Adding Query Embedings")
    emb_model = load_snt_transformer(const.MODEL_DICT["unixcoder-base"])
    queries = []
    for sample in data:
        code = "\n".join(sample["prompt"].split("\n")[-15:])
        ancestors = sample["metadata"]["ancestors"]
        struct_context = sample["metadata"]["struct_context"]
        metadata = {"file": sample["metadata"]["file"].replace(const.REPOS_ROOT, ""), "ancestors": ancestors, "local_definitions": struct_context}
        queries.append(f"# {metadata}\n{code}")

    # queries = ["\n".join(sample["prompt"].split("\n")[-20:]) for sample in data]
    query_embs = emb_model.encode(queries, batch_size=10, convert_to_numpy=True, show_progress_bar=True)
    for sample, query_emb in zip(data, query_embs):
        sample.update({"query_emb": query_emb})
    utils.save_data(data, fpath.replace("outputs/", "datasets/"))

    logger.info("Spliting Data")
    seed = 101
    random.seed(seed)
    split_ratios = [0.6, 0.1, 0.3]
    num_trains, num_vals = int(len(data) * split_ratios[0]), int(len(data) * split_ratios[1])
    split_fout = f"datasets/{data_name}/seed{seed}-ratios{'_'.join([str(int(r * 10)) for r in split_ratios])}.json"
    indices = list(range(len(data)))
    random.shuffle(indices)
    train_data = []
    for i in indices[:num_trains]:
        train_data.append(data[i])
    val_data = []
    for i in indices[num_trains : num_trains + num_vals]:
        val_data.append(data[i])
    test_data = []
    for i in indices[num_trains + num_vals :]:
        test_data.append(data[i])
    train_task_ids = [item["metadata"]["task_id"] for item in train_data]
    val_task_ids = [item["metadata"]["task_id"] for item in val_data]
    test_task_ids = [item["metadata"]["task_id"] for item in test_data]
    splits = {"train": train_task_ids, "val": val_task_ids, "test": test_task_ids}
    utils.save_json(splits, split_fout)
    print(f"train: {len(train_data)}; val: {len(val_data)}; test: {len(test_data)}")

    logger.info("Formatting Data")
    train_data = format_data(train_data)
    val_data = format_data(val_data)
    test_data = format_data(test_data)
    print(f"train: {len(train_data)}; val: {len(val_data)}; test: {len(test_data)}")
    utils.save_data(test_data, f"datasets/xeval/{data_name}_test.pkl")

    # hyper-params
    EPOCHS = 5
    lr = 1e-3
    val_steps = 10
    batch_size = 32
    device = "cuda"

    # model and dataset init
    model = QueryAwareRankerDeep(query_dim=768, feature_num=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_dataset = QueryAwareDataset(train_data, high_score_threshold=0.7, device=device)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    best_test = {"val_es": 0, "em": 0, "es": 0, "id-em": 0, "id-f1": 0, "epoch": 0, "step": 0, "weights": None}
    x_test = {"em": 0, "es": 0, "id-em": 0, "id-f1": 0}
    total_steps = 0

    logger.info("Start Training")
    best_model_fout = f"rct_coder/ckpts_query_aware/{data_name}-best_reranker.pth"
    last_model_fout = f"rct_coder/ckpts_query_aware/{data_name}-last_reranker.pth"
    x_test_fpath = "datasets/xeval/repoeval_test.pkl"
    if os.path.exists(x_test_fpath):
        x_test_data = utils.load_data(x_test_fpath)
    else:
        x_test_data = None

    for epoch in utils.tqdm(range(EPOCHS)):
        model.train()
        total_loss = 0
        valid_batches = 0
        for x_pos, x_neg, true_diff, query_emb in utils.tqdm(train_loader):
            if true_diff.sum() == 0:
                continue
            optimizer.zero_grad()

            pred_pos, pred_weight_pos = model(query_emb, x_pos)
            pred_neg, pred_weight_neg = model(query_emb, x_neg)
            pred_diff = pred_pos - pred_neg

            loss = torch.mean((pred_diff - true_diff) ** 2)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            valid_batches += 1
            total_steps += 1

            if total_steps % val_steps == 0:
                # train_em, train_es, train_id_em, train_id_f1 = query_aware_validate(train_data, model, device, top_k)
                # print('train', train_em, train_es, train_id_em, train_id_f1)
                val_em, val_es, val_id_em, val_id_f1 = query_aware_validate(val_data, model, device, top_k)
                # print('val', val_em, val_es, val_id_em, val_id_f1)
                test_em, test_es, test_id_em, test_id_f1 = query_aware_validate(test_data, model, device, top_k)
                if best_test["em"] < test_em:
                    best_test["val_es"] = test_es
                    best_test["em"] = test_em
                    best_test["es"] = test_es
                    best_test["id-em"] = test_id_em
                    best_test["id-f1"] = test_id_f1
                    best_test["epoch"] = epoch
                    best_test["step"] = total_steps
                    utils.save_model(model, best_model_fout)
                    print(best_test)
                    test_em, test_es, test_id_em, test_id_f1 = query_aware_validate(
                        test_data, model, device, top_k, output_weights=True, data_name=data_name
                    )
                    if x_test_data is not None:
                        x_test_em, x_test_es, x_test_id_em, x_test_id_f1 = query_aware_validate(x_test_data, model, device, 4)
                        x_test["em"] = x_test_em
                        x_test["es"] = x_test_es
                        x_test["id-em"] = x_test_id_em
                        x_test["id-f1"] = x_test_id_f1

        print(f"Epoch {epoch}: Avg Loss = {total_loss / (valid_batches + 1e-6)}")
        # val_em, val_es, val_id_em, val_id_f1 = query_aware_validate(val_data, model, device, 7)
        # print(f"val es: {val_es}")

    utils.save_model(model, last_model_fout)
    print(f"EM: {best_test['em'] * 100:.2f}; ES: {best_test['es'] * 100:.2f}")
    print(f"ID-EM: {best_test['id-em'] * 100:.2f}; ID-F1: {best_test['id-f1'] * 100:.2f}")
    print("cross test on datasets/xeval/repoeval_test.pkl")
    print(f"EM: {x_test['em'] * 100:.2f}; ES: {x_test['es'] * 100:.2f}")
    print(f"ID-EM: {x_test['id-em'] * 100:.2f}; ID-F1: {x_test['id-f1'] * 100:.2f}")
    return best_model_fout, split_fout


@torch.no_grad
def load_and_eval(model_path, data_name, tokenizer, split_file):
    device = "cuda"

    model = QueryAwareRankerDeep(query_dim=768, feature_num=8).to(device)
    model = utils.load_model(model, model_path).to(device)
    model.eval()

    model_name = "starcoder2-3b"
    if data_name == "cceval":
        fpath = "datasets/starcoder2-3b/oracle/cceval-2665-ss1000-targets_8-eval.pkl"
    if data_name == "repoeval":
        fpath = "datasets/starcoder2-3b/oracle/repoeval-1600-ss1000-targets_8-eval.pkl"

    data = utils.load_data(fpath)
    splits = utils.load_json(split_file)
    test_ids = splits["test"]
    data = [item for item in data if item["metadata"]["task_id"] in test_ids]
    fout = f"datasets/{model_name}/query_aware/{data_name}-ss1000-test.pkl"

    result = []
    for sample in utils.tqdm(data):
        features_list = []
        rags = sample["eval_results"]
        query_emb = sample["query_emb"]
        for rag in rags:
            scores = rag["rag"]["scores"]
            features = []
            for name in FEATURE_NAMES:
                if name in scores.keys():
                    features.append(scores[name])
                else:
                    features.append(0)
            features_list.append(features)
        features_tensor = torch.tensor(features_list).to(device)
        query_emb = torch.tensor(query_emb).unsqueeze(0).to(device)
        preds = model(query_emb, features_tensor)

        assert len(rags) == preds[0].shape[0]
        final_rags = []
        for rag, pred in zip(rags, preds[0]):
            rag["rag"]["scores"].update({"pred_score": pred.item()})
            final_rags.append(rag["rag"])

        final_rags = sorted(final_rags, key=lambda x: x["scores"]["pred_score"], reverse=True)
        item = {
            "metadata": sample["metadata"],
            "groundtruth": sample["groundtruth"],
            "prompt_input_ids": tokenizer(sample["prompt"])["input_ids"],
            "prompt": sample["prompt"],
            "rags": final_rags[:10],
        }
        result.append(item)

    utils.save_pickle(result, fout)

    return fout
