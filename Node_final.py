# -*- coding: utf-8 -*-
"""
STRICT Anchor-Driven Local Subgraph + MLP
========================================

对应图片结构：
1. 原始交易网络
2. 严格归纳划分
3. 锚点选择
4. 局部候选节点构造
5. 预算约束局部子图生成
6. 节点级简化模型：MLP
7. 节点风险预测

重要说明：
- 本代码不再是 DHGNN / HGNN。
- 不构建时间超边。
- 不构建特征超边。
- 不做风险加权超边。
- 不做一致性正则。
- 不做多子图推理集成。
- 局部子图只作为“训练样本组织方式”和“严格信息边界控制方式”。
- MLP 只基于节点自身特征进行分类。

数据要求：
./elliptic_bitcoin_dataset/
    - elliptic_txs_features.csv
    - elliptic_txs_classes.csv
    - elliptic_txs_edgelist.csv  可选
    - feature_hyperedges.pkl     可选；若不存在，则自动按特征维度均分为若干组计算异常度

输出：
    - logs/log_xxx.txt
    - strict_anchor_subgraph_mlp_results.csv
"""

import os
import sys
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 0. 日志
# ============================================================

log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(log_dir, f"log_{timestamp}.txt")


class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


sys.stdout = Logger(log_path)
print(f"[INFO] Logging to {log_path}")


# ============================================================
# 1. 路径与超参数
# ============================================================

DATA_DIR = "./elliptic_bitcoin_dataset"

FEATURES_CSV = os.path.join(DATA_DIR, "elliptic_txs_features.csv")
CLASSES_CSV = os.path.join(DATA_DIR, "elliptic_txs_classes.csv")
EDGES_CSV = os.path.join(DATA_DIR, "elliptic_txs_edgelist.csv")
FEAT_PKL = os.path.join(DATA_DIR, "feature_hyperedges.pkl")

RESULT_CSV = "strict_anchor_subgraph_mlp_results.csv"

# ---------- 严格划分 ----------
TEST_SIZE = 0.20
RANDOM_SEED = 42

# ---------- 局部子图采样 ----------
DELTA = 11                 # 时间窗口半径
BUDGET = 800              # 子图最大节点预算
P_LABELED = 0.50          # 子图中有标签节点比例
TOP_M_FACTOR = 3          # 候选池先取 3 * BUDGET 个相似节点

# ---------- 锚点采样权重 ----------
W_ILLICIT = 10.0
W_LICIT = 1.0

# ---------- 训练 ----------
NUM_TRAIN_SUBGRAPHS = 30000
EPOCHS = 5
BATCH_ACCUM_STEPS = 1

# ---------- MLP ----------
HIDDEN_DIM = 64
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 5e-5
BCE_POS_WEIGHT_FACTOR = 1.0

# ---------- 其他 ----------
EPS = 1e-6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device = {device}")


# ============================================================
# 2. 工具函数
# ============================================================

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def smart_read_features(path: str) -> pd.DataFrame:
    """
    兼容 Elliptic features 是否带表头的两种情况。
    """
    df = pd.read_csv(path)

    def is_number_like(x):
        try:
            float(str(x))
            return True
        except Exception:
            return False

    if len(df.columns) >= 2 and is_number_like(df.columns[0]) and is_number_like(df.columns[1]):
        df = pd.read_csv(path, header=None)
        df.columns = ["txId", "time_step"] + [f"f{i}" for i in range(df.shape[1] - 2)]
    else:
        df = df.copy()
        df.rename(columns={df.columns[0]: "txId", df.columns[1]: "time_step"}, inplace=True)

    return df


def cosine_sim(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    计算 A 中每一行与向量 b 的余弦相似度。
    """
    b_norm = np.linalg.norm(b) + EPS
    A_norm = np.linalg.norm(A, axis=1) + EPS
    return (A @ b) / (A_norm * b_norm)


def make_week2idx(t_array: np.ndarray):
    """
    按 time_step 建立索引。
    """
    min_week = int(t_array.min())
    max_week = int(t_array.max())
    week2idx = {}

    for w in range(min_week, max_week + 1):
        idx = np.where(t_array == w)[0]
        if len(idx) > 0:
            week2idx[w] = idx

    return week2idx, min_week, max_week


def try_load_edges(edges_csv: str, txid2idx: dict):
    """
    加载交易边，用于 1-hop 交易邻域。
    如果没有边文件，则返回 None。
    """
    if not os.path.exists(edges_csv):
        print("[WARN] Edge file not found. 1-hop transaction neighbors disabled.")
        return None

    try:
        ed = pd.read_csv(edges_csv)
        c0, c1 = ed.columns[0], ed.columns[1]

        src = ed[c0].astype(str).values
        dst = ed[c1].astype(str).values

        nbr = [[] for _ in range(len(txid2idx))]

        valid_edges = 0
        for s, d in zip(src, dst):
            si = txid2idx.get(s, None)
            di = txid2idx.get(d, None)

            if si is None or di is None:
                continue

            nbr[si].append(di)
            nbr[di].append(si)
            valid_edges += 1

        print(f"[INFO] Loaded tx edges: {valid_edges}")
        return nbr

    except Exception as e:
        print("[WARN] load edges failed:", e)
        return None


def load_or_create_feature_groups(feat_pkl: str, feat_dim: int, default_k: int = 16):
    """
    只用于计算异常度 s(v)，不是用于构建特征超边。

    如果 feature_hyperedges.pkl 存在：
        使用原来的特征分组。
    如果不存在：
        自动把特征维度均分为 default_k 组。
    """
    if os.path.exists(feat_pkl):
        with open(feat_pkl, "rb") as f:
            pack = pickle.load(f)

        if isinstance(pack, dict) and "feature_hyperedges" in pack:
            groups = pack["feature_hyperedges"]
            K = len(groups)
            print(f"[INFO] Loaded feature groups from {feat_pkl}, K={K}")
            return groups

    print(f"[WARN] {feat_pkl} not found. Auto-splitting features into {default_k} groups.")

    indices = np.arange(feat_dim)
    split_groups = np.array_split(indices, default_k)
    groups = [g.astype(np.int64).tolist() for g in split_groups if len(g) > 0]

    print(f"[INFO] Auto feature groups K={len(groups)}")
    return groups


def compute_anomaly_scores(X_np: np.ndarray, feat_groups: list) -> np.ndarray:
    """
    计算每个节点在每个特征组上的异常度：
        s_g(v) = mean(|z-score features in group g|)

    这个 s 只用于：
    - 锚点局部候选节点筛选
    - 异常相似度计算

    不再用于构建特征超边。
    """
    N, F_dim = X_np.shape
    K = len(feat_groups)

    mu = X_np.mean(axis=0)
    sigma = X_np.std(axis=0) + EPS

    s = np.zeros((N, K), dtype=np.float32)

    for g, idxs in enumerate(feat_groups):
        idxs = np.array(idxs, dtype=np.int64)
        idxs = idxs[(idxs >= 0) & (idxs < F_dim)]

        if len(idxs) == 0:
            continue

        Z = (X_np[:, idxs] - mu[idxs]) / sigma[idxs]
        s[:, g] = np.mean(np.abs(Z), axis=1)

    return s


# ============================================================
# 3. MLP 模型
# ============================================================

class NodeMLP(nn.Module):
    """
    图片中的“节点级简化模型”。

    输入：
        节点属性 X

    输出：
        节点为非法交易的 logit
    """

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, 1),
        )

    def forward(self, X):
        return self.net(X).squeeze(-1)


# ============================================================
# 4. 严格局部子图采样
# ============================================================

def sample_subgraph_nodes_strict(
    anchor_a: int,
    t: np.ndarray,
    s: np.ndarray,
    week2idx: dict,
    min_week: int,
    max_week: int,
    y_raw: np.ndarray,
    y_bin: np.ndarray,
    set_test_l: set,
    nbr: list,
    allow_anchor_in_test: bool,
    use_tx_neighbors: bool = True,
):
    """
    对应图片中的：
    3. 锚点选择
    4. 局部候选节点构造
    5. 预算约束局部子图生成

    STRICT 规则：
    - 训练阶段：
        子图中不允许出现任何测试标签节点。
    - 测试阶段：
        目标测试锚点可以出现；
        其他测试标签节点不允许出现。
    """

    wa = int(t[anchor_a])

    w_min = max(min_week, wa - DELTA)
    w_max = min(max_week, wa + DELTA)

    # --------------------------------------------------------
    # 4.1 时间窗口候选池
    # --------------------------------------------------------
    pool_parts = []
    for wk in range(w_min, w_max + 1):
        if wk in week2idx:
            pool_parts.append(week2idx[wk])

    if len(pool_parts) == 0:
        return np.array([anchor_a], dtype=np.int64)

    Wpool = np.concatenate(pool_parts)

    # --------------------------------------------------------
    # 4.2 严格排除测试标签节点
    # --------------------------------------------------------
    if allow_anchor_in_test:
        keep_mask = np.array(
            [(i not in set_test_l) or (i == anchor_a) for i in Wpool],
            dtype=bool
        )
    else:
        keep_mask = np.array(
            [(i not in set_test_l) for i in Wpool],
            dtype=bool
        )

    Wpool = Wpool[keep_mask]

    if len(Wpool) == 0:
        return np.array([anchor_a], dtype=np.int64)

    # --------------------------------------------------------
    # 4.3 基于异常度 / 异常相似性的候选节点筛选
    # --------------------------------------------------------
    sW = s[Wpool]
    sim = cosine_sim(sW, s[anchor_a])

    M = min(len(Wpool), TOP_M_FACTOR * BUDGET)
    if M <= 0:
        return np.array([anchor_a], dtype=np.int64)

    topM_local = np.argpartition(sim, -M)[-M:]
    C = Wpool[topM_local]

    # --------------------------------------------------------
    # 4.4 加入 1-hop 交易邻域
    # --------------------------------------------------------
    if use_tx_neighbors and (nbr is not None):
        neigh = np.array(nbr[anchor_a], dtype=np.int64)

        if len(neigh) > 0:
            in_win = (t[neigh] >= w_min) & (t[neigh] <= w_max)
            neigh = neigh[in_win]

            if len(neigh) > 0:
                if allow_anchor_in_test:
                    neigh = np.array(
                        [i for i in neigh if (i not in set_test_l) or (i == anchor_a)],
                        dtype=np.int64
                    )
                else:
                    neigh = np.array(
                        [i for i in neigh if i not in set_test_l],
                        dtype=np.int64
                    )

                if len(neigh) > 0:
                    C = np.unique(np.concatenate([C, neigh]))

    # --------------------------------------------------------
    # 5. 预算约束局部子图生成
    # --------------------------------------------------------
    C_l = C[(y_raw[C] != "unknown")]
    C_u = C[(y_raw[C] == "unknown")]

    B_L = int(np.floor(P_LABELED * BUDGET))
    B_U = BUDGET - B_L

    # 有标签节点不足时，从时间窗口池补充
    if len(C_l) < B_L:
        W_l = Wpool[(y_raw[Wpool] != "unknown")]
        need = B_L - len(C_l)

        if len(W_l) > 0:
            extra = np.random.choice(
                W_l,
                size=min(need, len(W_l)),
                replace=False
            )
            C_l = np.unique(np.concatenate([C_l, extra]))

    # 无标签节点不足时，从时间窗口池补充
    if len(C_u) < B_U:
        W_u = Wpool[(y_raw[Wpool] == "unknown")]
        need = B_U - len(C_u)

        if len(W_u) > 0:
            extra = np.random.choice(
                W_u,
                size=min(need, len(W_u)),
                replace=False
            )
            C_u = np.unique(np.concatenate([C_u, extra]))

    # --------------------------------------------------------
    # 5.1 有标签节点带类别权重采样
    # --------------------------------------------------------
    if len(C_l) > 0:
        yl = y_bin[C_l]

        # 非法类采样权重大，避免锚点训练被合法类淹没
        wl = np.where(yl == 1, W_ILLICIT, W_LICIT).astype(np.float64)
        pl = wl / (wl.sum() + EPS)

        take_l = min(B_L, len(C_l))
        sub_l = np.random.choice(
            C_l,
            size=take_l,
            replace=False,
            p=pl
        )
    else:
        sub_l = np.array([], dtype=np.int64)

    # --------------------------------------------------------
    # 5.2 无标签节点随机采样
    # --------------------------------------------------------
    if len(C_u) > 0:
        take_u = min(B_U, len(C_u))
        sub_u = np.random.choice(
            C_u,
            size=take_u,
            replace=False
        )
    else:
        sub_u = np.array([], dtype=np.int64)

    # 保证锚点在子图内
    sub_nodes = np.unique(np.concatenate([[anchor_a], sub_l, sub_u]))

    # --------------------------------------------------------
    # 5.3 如果没达到预算，从窗口池继续补
    # --------------------------------------------------------
    if len(sub_nodes) < BUDGET:
        need = BUDGET - len(sub_nodes)
        remain_pool = np.setdiff1d(Wpool, sub_nodes, assume_unique=False)

        if len(remain_pool) > 0:
            extra = np.random.choice(
                remain_pool,
                size=min(need, len(remain_pool)),
                replace=False
            )
            sub_nodes = np.unique(np.concatenate([sub_nodes, extra]))

    # --------------------------------------------------------
    # 5.4 最后再次执行 STRICT 检查
    # --------------------------------------------------------
    if allow_anchor_in_test:
        sub_nodes = np.array(
            [i for i in sub_nodes if (i not in set_test_l) or (i == anchor_a)],
            dtype=np.int64
        )
    else:
        sub_nodes = np.array(
            [i for i in sub_nodes if i not in set_test_l],
            dtype=np.int64
        )

    if len(sub_nodes) == 0:
        sub_nodes = np.array([anchor_a], dtype=np.int64)

    return sub_nodes.astype(np.int64)


# ============================================================
# 5. 训练与推理
# ============================================================

def train_model(
    model,
    X_all_tensor,
    y_bin,
    y_raw,
    t,
    s,
    week2idx,
    min_week,
    max_week,
    nbr,
    idx_train_l,
    idx_test_l,
    set_test_l,
):
    model.train()

    y_train = y_bin[idx_train_l]
    num_pos = int((y_train == 1).sum())
    num_neg = int((y_train == 0).sum())

    pos_weight_value = (num_neg / (num_pos + EPS)) * BCE_POS_WEIGHT_FACTOR
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # 锚点采样权重：非法锚点权重大
    anchor_y = y_bin[idx_train_l]
    anchor_w = np.where(anchor_y == 1, W_ILLICIT, W_LICIT).astype(np.float64)
    anchor_p = anchor_w / (anchor_w.sum() + EPS)

    print("\n[TRAIN CONFIG]")
    print(f"NUM_TRAIN_SUBGRAPHS = {NUM_TRAIN_SUBGRAPHS}")
    print(f"EPOCHS              = {EPOCHS}")
    print(f"BUDGET              = {BUDGET}")
    print(f"DELTA               = {DELTA}")
    print(f"P_LABELED           = {P_LABELED}")
    print(f"W_ILLICIT/W_LICIT   = {W_ILLICIT}/{W_LICIT}")
    print(f"BCE pos_weight      = {pos_weight_value:.4f}")
    print()

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        total_steps = 0

        for step in range(NUM_TRAIN_SUBGRAPHS):
            # ------------------------------------------------
            # 3. 从训练标签节点中选择锚点
            # ------------------------------------------------
            anchor_pos = np.random.choice(len(idx_train_l), p=anchor_p)
            anchor = idx_train_l[anchor_pos]

            # ------------------------------------------------
            # 4-5. 生成严格局部子图
            # ------------------------------------------------
            sub_nodes = sample_subgraph_nodes_strict(
                anchor_a=anchor,
                t=t,
                s=s,
                week2idx=week2idx,
                min_week=min_week,
                max_week=max_week,
                y_raw=y_raw,
                y_bin=y_bin,
                set_test_l=set_test_l,
                nbr=nbr,
                allow_anchor_in_test=False,
                use_tx_neighbors=True,
            )

            y_sub = y_bin[sub_nodes]
            labeled_mask = (y_sub >= 0)

            if labeled_mask.sum() == 0:
                continue

            labeled_nodes = sub_nodes[labeled_mask]
            labels_np = y_bin[labeled_nodes].astype(np.float32)

            X_batch = X_all_tensor[labeled_nodes]
            y_batch = torch.from_numpy(labels_np).float().to(device)

            # ------------------------------------------------
            # 6. MLP 节点分类
            # ------------------------------------------------
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_steps += 1

            if (step + 1) % 5000 == 0:
                avg_loss = total_loss / max(total_steps, 1)
                print(
                    f"Epoch {epoch:02d} | "
                    f"Step {step + 1:06d}/{NUM_TRAIN_SUBGRAPHS} | "
                    f"loss={avg_loss:.6f}"
                )

        avg_epoch_loss = total_loss / max(total_steps, 1)
        print(f"[Epoch {epoch:02d}] avg_loss={avg_epoch_loss:.6f}")


@torch.no_grad()
def infer_anchor_logits(
    model,
    X_all_tensor,
    nodes,
    y_bin,
    y_raw,
    t,
    s,
    week2idx,
    min_week,
    max_week,
    nbr,
    set_test_l,
    allow_anchor_in_test: bool,
):
    """
    对应图片第 7 步：目标节点风险预测。

    注意：
    MLP 不做邻域聚合，所以最终 logit 来自锚点自身特征。
    但这里仍然执行局部子图采样，用于保持流程一致与 STRICT 边界检查。
    """

    model.eval()

    nodes = np.array(nodes, dtype=np.int64)
    logits_out = np.zeros(len(nodes), dtype=np.float64)

    for pos, gi in enumerate(nodes.tolist()):
        sub_nodes = sample_subgraph_nodes_strict(
            anchor_a=gi,
            t=t,
            s=s,
            week2idx=week2idx,
            min_week=min_week,
            max_week=max_week,
            y_raw=y_raw,
            y_bin=y_bin,
            set_test_l=set_test_l,
            nbr=nbr,
            allow_anchor_in_test=allow_anchor_in_test,
            use_tx_neighbors=True,
        )

        # MLP 只对锚点本身预测
        X_anchor = X_all_tensor[[gi]]
        logit = model(X_anchor)[0]

        logits_out[pos] = float(logit.item())

        if (pos + 1) % 1000 == 0 or (pos + 1) == len(nodes):
            print(f"  Inferred {pos + 1}/{len(nodes)} nodes ...")

    return logits_out


def evaluate_logits(logits: np.ndarray, idx_nodes: np.ndarray, y_bin: np.ndarray):
    y_true = y_bin[idx_nodes]

    y_score = 1.0 / (1.0 + np.exp(-logits))
    y_pred = (y_score >= 0.5).astype(int)

    result = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }

    return result


# ============================================================
# 6. 主程序
# ============================================================

def main():
    set_seed(RANDOM_SEED)

    # --------------------------------------------------------
    # 1. 原始交易网络：节点属性、交易关系、时间信息
    # --------------------------------------------------------
    print("\n[1] Loading Elliptic data ...")

    feat_df = smart_read_features(FEATURES_CSV)
    cls_df = pd.read_csv(CLASSES_CSV)

    feat_cols = [c for c in feat_df.columns if c not in ["txId", "time_step"]]

    X_np = feat_df[feat_cols].to_numpy(dtype=np.float32)
    tx_ids = feat_df["txId"].astype(str).to_numpy()
    t = feat_df["time_step"].to_numpy(dtype=np.int32)

    N, F_dim = X_np.shape
    txid2idx = {txid: i for i, txid in enumerate(tx_ids.tolist())}

    print(f"[DATA] nodes={N}, feat_dim={F_dim}")
    print(f"[DATA] time_step range={int(t.min())} - {int(t.max())}")

    # --------------------------------------------------------
    # 标签读取
    # --------------------------------------------------------
    cls_df["txId"] = cls_df["txId"].astype(str)
    cls_df["class"] = cls_df["class"].astype(str)

    y_map = dict(zip(cls_df["txId"].values, cls_df["class"].values))
    y_raw = np.array([y_map.get(v, "unknown") for v in tx_ids], dtype=object)

    labeled_mask = (y_raw != "unknown")
    labeled_idx_all = np.where(labeled_mask)[0]

    y_l_raw = y_raw[labeled_mask]
    uniq, cnt = np.unique(y_l_raw, return_counts=True)
    label_dist = dict(zip(uniq.tolist(), cnt.tolist()))

    # Elliptic 原始：class=1 通常为非法，class=2 通常为合法
    # 这里仍然自动判断少数类为非法类，防止文件格式变化
    c1 = label_dist.get("1", 0)
    c2 = label_dist.get("2", 0)
    illicit_class = "1" if c1 < c2 else "2"

    y_bin = np.full(N, -1, dtype=np.int32)
    y_bin[labeled_mask] = (y_raw[labeled_mask] == illicit_class).astype(np.int32)

    print(f"[LABEL] raw label dist = {label_dist}")
    print(f"[LABEL] illicit_class = {illicit_class}")
    print(f"[LABEL] labeled nodes = {len(labeled_idx_all)}")
    print(f"[LABEL] illicit labeled = {int((y_bin[labeled_idx_all] == 1).sum())}")
    print(f"[LABEL] licit labeled   = {int((y_bin[labeled_idx_all] == 0).sum())}")

    # --------------------------------------------------------
    # 2. 严格归纳划分
    # --------------------------------------------------------
    print("\n[2] STRICT inductive split ...")

    y_l_bin = y_bin[labeled_idx_all]

    idx_train_l, idx_test_l = train_test_split(
        labeled_idx_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_l_bin,
    )

    idx_train_l = np.array(idx_train_l, dtype=np.int64)
    idx_test_l = np.array(idx_test_l, dtype=np.int64)
    set_test_l = set(idx_test_l.tolist())

    print(f"[STRICT] train labeled = {len(idx_train_l)}")
    print(f"[STRICT] test labeled  = {len(idx_test_l)}")
    print(f"[STRICT] train illicit ratio = {float(y_bin[idx_train_l].mean()):.6f}")
    print(f"[STRICT] test illicit ratio  = {float(y_bin[idx_test_l].mean()):.6f}")
    print("[STRICT] training subgraphs will exclude all test-labeled nodes.")
    print("[STRICT] test subgraph allows only the target anchor itself if it is test-labeled.")

    # --------------------------------------------------------
    # 3-4. 异常度计算、时间索引、交易邻居
    # --------------------------------------------------------
    print("\n[3-4] Preparing anomaly scores, temporal index and 1-hop neighbors ...")

    feat_groups = load_or_create_feature_groups(FEAT_PKL, F_dim)
    s = compute_anomaly_scores(X_np, feat_groups)

    week2idx, min_week, max_week = make_week2idx(t)
    nbr = try_load_edges(EDGES_CSV, txid2idx)

    print(f"[INFO] anomaly score shape = {s.shape}")
    print(f"[INFO] weeks = {min_week} - {max_week}")
    print("[INFO] local candidates will be built by temporal window + anomaly similarity + optional 1-hop neighbors.")

    # --------------------------------------------------------
    # 6. 节点级简化模型：MLP
    # --------------------------------------------------------
    print("\n[6] Building MLP model ...")

    X_all_tensor = torch.from_numpy(X_np).float().to(device)

    model = NodeMLP(
        in_dim=F_dim,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT
    ).to(device)

    print(model)

    # --------------------------------------------------------
    # 训练
    # --------------------------------------------------------
    train_model(
        model=model,
        X_all_tensor=X_all_tensor,
        y_bin=y_bin,
        y_raw=y_raw,
        t=t,
        s=s,
        week2idx=week2idx,
        min_week=min_week,
        max_week=max_week,
        nbr=nbr,
        idx_train_l=idx_train_l,
        idx_test_l=idx_test_l,
        set_test_l=set_test_l,
    )

    # --------------------------------------------------------
    # 7. 节点风险预测
    # --------------------------------------------------------
    print("\n[7] Inference on train labeled nodes ...")
    train_logits = infer_anchor_logits(
        model=model,
        X_all_tensor=X_all_tensor,
        nodes=idx_train_l,
        y_bin=y_bin,
        y_raw=y_raw,
        t=t,
        s=s,
        week2idx=week2idx,
        min_week=min_week,
        max_week=max_week,
        nbr=nbr,
        set_test_l=set_test_l,
        allow_anchor_in_test=False,
    )

    print("\n[7] Inference on test labeled nodes ...")
    test_logits = infer_anchor_logits(
        model=model,
        X_all_tensor=X_all_tensor,
        nodes=idx_test_l,
        y_bin=y_bin,
        y_raw=y_raw,
        t=t,
        s=s,
        week2idx=week2idx,
        min_week=min_week,
        max_week=max_week,
        nbr=nbr,
        set_test_l=set_test_l,
        allow_anchor_in_test=True,
    )

    # --------------------------------------------------------
    # 评估
    # --------------------------------------------------------
    print("\n[EVAL] Evaluating ...")

    train_m = evaluate_logits(train_logits, idx_train_l, y_bin)
    test_m = evaluate_logits(test_logits, idx_test_l, y_bin)

    print("\n---- TRAIN ----")
    for k, v in train_m.items():
        print(f"{k:10s}: {v:.6f}")

    print("\n---- TEST ----")
    for k, v in test_m.items():
        print(f"{k:10s}: {v:.6f}")

    # --------------------------------------------------------
    # 保存结果
    # --------------------------------------------------------
    result = {
        "model": "STRICT_anchor_subgraph_MLP",
        "delta": DELTA,
        "budget": BUDGET,
        "p_labeled": P_LABELED,
        "num_train_subgraphs": NUM_TRAIN_SUBGRAPHS,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS,
        "test_size": TEST_SIZE,
        "random_seed": RANDOM_SEED,
        "use_time_hyperedge": 0,
        "use_feature_hyperedge": 0,
        "use_risk_weight": 0,
        "use_hgnn": 0,
        "use_mlp": 1,
    }

    for k, v in train_m.items():
        result["train_" + k] = v

    for k, v in test_m.items():
        result["test_" + k] = v

    df = pd.DataFrame([result])
    df.to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n[OK] Saved results to {RESULT_CSV}")
    print("\n[DONE]")


if __name__ == "__main__":
    main()