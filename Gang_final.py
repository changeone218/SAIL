# -*- coding: utf-8 -*-
"""
DHGNN on AMLSim for Group Member Recovery (group-level strict split, single .py)
=================================================================================
目标：
- 尽量保留原来 DHGNN 的主体结构：
  - 子图采样
  - 仅时间超边（已删除特征超边和风险加权特征超边）
  - HGNN 编码器
  - 训练 / 推理整体框架
- 把任务设为“锚点驱动的团伙成员识别”：
  给定锚点账户 a，在其子图中判断每个节点 i 是否与 a 同属一个 alert group。

本版本做了两个消融：
1) 去掉多子图推理：
   - 推理阶段每个锚点只采样 1 个子图
2) 去掉一致性正则：
   - 训练阶段只保留分类损失，不再对重复节点 embedding 方差做惩罚

输入：
  默认使用 AMLSim 数据：
    /root/AMLSim/outputs/sample-10K/
      - accounts.csv
      - transactions.csv
      - alert_accounts.csv
      - alert_transactions.csv (可选)
      - sar_accounts.csv (可选)

输出：
  - 控制台打印 train / test 指标
  - 保存日志到 ./logs/
  - 保存结果到 amlsim_group_recovery_results.csv
  - 保存测试集每个锚点的团伙恢复结果到 amlsim_group_recovery_predictions.csv
"""

import os
import csv
import sys
import math
import random
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 自动保存日志 =====================
log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = os.path.join(log_dir, f"amlsim_group_recovery_group_strict_timeonly_{timestamp}.txt")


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


# ===================== 路径 =====================
DATA_DIR = "/root/AMLSim/outputs/sample-10K"
ACCOUNTS_CSV = os.path.join(DATA_DIR, "accounts.csv")
TRANSACTIONS_CSV = os.path.join(DATA_DIR, "transactions.csv")
ALERT_ACCOUNTS_CSV = os.path.join(DATA_DIR, "alert_accounts.csv")
ALERT_TRANSACTIONS_CSV = os.path.join(DATA_DIR, "alert_transactions.csv")
SAR_ACCOUNTS_CSV = os.path.join(DATA_DIR, "sar_accounts.csv")


# ===================== 超参数 =====================
SEED = 52
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] device = {device}")

TEST_SIZE = 0.20

DELTA_DAYS = 11
BUDGET = 200
P_CAND_NEIGHBOR = 0.80
NUM_TRAIN_SUBGRAPHS = 5000
NUM_SUB_PER_ANCHOR_TRAIN = 2   # 保留训练多视角采样，但不再做一致性正则

# 原始推理设置
NUM_SUBGRAPH_INFER_TRAIN_BASE = 5
NUM_SUBGRAPH_INFER_TEST_BASE = 5

# ===================== 消融开关 =====================
ABLATE_MULTI_SUBGRAPH_INFERENCE = True   # 推理阶段每个锚点只采样 1 个子图
ABLATE_CONSISTENCY_REGULARIZATION = True # 删除一致性正则

if ABLATE_MULTI_SUBGRAPH_INFERENCE:
    NUM_SUBGRAPH_INFER_TRAIN = 1
    NUM_SUBGRAPH_INFER_TEST = 1
else:
    NUM_SUBGRAPH_INFER_TRAIN = NUM_SUBGRAPH_INFER_TRAIN_BASE
    NUM_SUBGRAPH_INFER_TEST = NUM_SUBGRAPH_INFER_TEST_BASE

W_POS_MEMBER = 8.0
W_NEG_MEMBER = 1.0

HIDDEN_DIM = 64
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 5e-5
EPOCHS = 5
LAMBDA_CONS = 0.0 if ABLATE_CONSISTENCY_REGULARIZATION else 1e-3

ALPHA_TIME = 0.10

EPS = 1e-8


# ===================== 工具函数 =====================
def choose_col(df, candidates, required=True):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(
            f"Cannot find required column among candidates={candidates}. "
            f"df.columns={list(df.columns)}"
        )
    return None


def parse_datetime_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str), errors="coerce", utc=False)


def cosine_sim(A, b):
    b_norm = np.linalg.norm(b) + EPS
    A_norm = np.linalg.norm(A, axis=1) + EPS
    return (A @ b) / (A_norm * b_norm)


def safe_roc_auc(y_true, y_score):
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def safe_pr_auc(y_true, y_score):
    try:
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def group_prf(pred: set, truth: set):
    inter = len(pred & truth)
    p = inter / (len(pred) + EPS)
    r = inter / (len(truth) + EPS)
    f1 = 2 * p * r / (p + r + EPS)
    iou = inter / (len(pred | truth) + EPS) if (pred or truth) else 1.0
    return p, r, f1, iou, inter


def scipy_coo_to_torch_sparse(H: coo_matrix, device):
    if H.nnz == 0 or H.shape[1] == 0:
        indices = torch.zeros((2, 0), dtype=torch.long, device=device)
        values = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(indices, values, size=H.shape).coalesce()

    row = torch.from_numpy(H.row).long()
    col = torch.from_numpy(H.col).long()
    data = torch.from_numpy(H.data).float()
    indices = torch.stack([row, col], dim=0)
    H_t = torch.sparse_coo_tensor(indices, data, size=H.shape)
    return H_t.coalesce().to(device)


def hypergraph_propagation(H_sparse, X, edge_weight=None):
    if H_sparse is None or H_sparse._nnz() == 0 or H_sparse.shape[1] == 0:
        return X

    dv = torch.sparse.sum(H_sparse, dim=1).to_dense()
    de = torch.sparse.sum(H_sparse, dim=0).to_dense()

    HT = torch.transpose(H_sparse, 0, 1)
    Z = torch.sparse.mm(HT, X)
    Z = Z / (de.unsqueeze(-1) + EPS)

    if edge_weight is not None and edge_weight.numel() == Z.shape[0]:
        Z = edge_weight.unsqueeze(-1) * Z

    Xp = torch.sparse.mm(H_sparse, Z)
    Xp = Xp / (dv.unsqueeze(-1) + EPS)
    return Xp


# ===================== 读 AMLSim 数据 =====================
def load_amlsim_tables():
    print("[INFO] Loading AMLSim tables...")

    accounts = pd.read_csv(ACCOUNTS_CSV)
    tx = pd.read_csv(TRANSACTIONS_CSV)
    alert_acc = pd.read_csv(ALERT_ACCOUNTS_CSV)

    sar_acc = None
    if os.path.exists(SAR_ACCOUNTS_CSV):
        sar_acc = pd.read_csv(SAR_ACCOUNTS_CSV)

    acct_id_col = choose_col(accounts, ["ACCOUNT_ID", "acct_id", "account_id"])
    src_col = choose_col(tx, ["orig_acct", "src_acct", "source", "from_acct", "originator", "sender"])
    dst_col = choose_col(tx, ["bene_acct", "dst_acct", "target", "to_acct", "beneficiary", "receiver"])
    amt_col = choose_col(tx, ["base_amt", "amount", "amt", "transaction_amount"], required=False)
    time_col = choose_col(tx, ["tran_timestamp", "timestamp", "date", "tran_time", "tx_time"])
    tx_id_col = choose_col(tx, ["tran_id", "tx_id", "transaction_id"], required=False)
    is_sar_tx_col = choose_col(tx, ["is_sar", "IS_SAR"], required=False)

    alert_acct_col = choose_col(alert_acc, ["acct_id", "ACCOUNT_ID", "account_id"])
    alert_id_col = choose_col(alert_acc, ["alert_id", "ALERT_ID"])

    accounts[acct_id_col] = accounts[acct_id_col].astype(str)
    tx[src_col] = tx[src_col].astype(str)
    tx[dst_col] = tx[dst_col].astype(str)
    tx[time_col] = parse_datetime_series(tx[time_col])

    if amt_col is not None:
        tx[amt_col] = pd.to_numeric(tx[amt_col], errors="coerce").fillna(0.0)
    else:
        tx["__amount__"] = 0.0
        amt_col = "__amount__"

    alert_acc[alert_acct_col] = alert_acc[alert_acct_col].astype(str)
    alert_acc[alert_id_col] = alert_acc[alert_id_col].astype(str)

    return {
        "accounts": accounts,
        "tx": tx,
        "alert_acc": alert_acc,
        "sar_acc": sar_acc,
        "acct_id_col": acct_id_col,
        "src_col": src_col,
        "dst_col": dst_col,
        "amt_col": amt_col,
        "time_col": time_col,
        "tx_id_col": tx_id_col,
        "is_sar_tx_col": is_sar_tx_col,
        "alert_acct_col": alert_acct_col,
        "alert_id_col": alert_id_col,
    }


# ===================== 账户特征构造 =====================
def build_account_features(bundle):
    accounts = bundle["accounts"].copy()
    tx = bundle["tx"].copy()
    sar_acc = bundle["sar_acc"]

    acct_id_col = bundle["acct_id_col"]
    src_col = bundle["src_col"]
    dst_col = bundle["dst_col"]
    amt_col = bundle["amt_col"]
    time_col = bundle["time_col"]
    is_sar_tx_col = bundle["is_sar_tx_col"]

    account_ids = accounts[acct_id_col].astype(str).tolist()
    feat = pd.DataFrame({"account_id": account_ids})

    out_cnt = tx.groupby(src_col).size().rename("out_cnt")
    in_cnt = tx.groupby(dst_col).size().rename("in_cnt")
    out_amt = tx.groupby(src_col)[amt_col].sum().rename("out_amt")
    in_amt = tx.groupby(dst_col)[amt_col].sum().rename("in_amt")
    uniq_dst = tx.groupby(src_col)[dst_col].nunique().rename("uniq_dst")
    uniq_src = tx.groupby(dst_col)[src_col].nunique().rename("uniq_src")
    out_first = tx.groupby(src_col)[time_col].min().rename("out_first")
    in_first = tx.groupby(dst_col)[time_col].min().rename("in_first")
    out_last = tx.groupby(src_col)[time_col].max().rename("out_last")
    in_last = tx.groupby(dst_col)[time_col].max().rename("in_last")

    feat = feat.merge(out_cnt, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(in_cnt, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(out_amt, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(in_amt, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(uniq_dst, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(uniq_src, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(out_first, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(in_first, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(out_last, left_on="account_id", right_index=True, how="left")
    feat = feat.merge(in_last, left_on="account_id", right_index=True, how="left")

    for c in ["out_cnt", "in_cnt", "out_amt", "in_amt", "uniq_dst", "uniq_src"]:
        feat[c] = feat[c].fillna(0.0)

    feat["first_time"] = feat[["out_first", "in_first"]].min(axis=1)
    feat["last_time"] = feat[["out_last", "in_last"]].max(axis=1)
    feat["active_days"] = (feat["last_time"] - feat["first_time"]).dt.total_seconds() / 86400.0
    feat["active_days"] = feat["active_days"].fillna(0.0).clip(lower=0.0)

    feat["deg"] = feat["out_cnt"] + feat["in_cnt"]
    feat["amt"] = feat["out_amt"] + feat["in_amt"]
    feat["io_imbalance"] = np.abs(feat["out_cnt"] - feat["in_cnt"]) / (feat["deg"] + EPS)
    feat["amt_imbalance"] = np.abs(feat["out_amt"] - feat["in_amt"]) / (feat["amt"] + EPS)
    feat["avg_amt"] = feat["amt"] / (feat["deg"] + EPS)

    if is_sar_tx_col is not None:
        tx[is_sar_tx_col] = pd.to_numeric(tx[is_sar_tx_col], errors="coerce").fillna(0)
        src_sar = tx.groupby(src_col)[is_sar_tx_col].sum().rename("src_sar_cnt")
        dst_sar = tx.groupby(dst_col)[is_sar_tx_col].sum().rename("dst_sar_cnt")
        feat = feat.merge(src_sar, left_on="account_id", right_index=True, how="left")
        feat = feat.merge(dst_sar, left_on="account_id", right_index=True, how="left")
        feat[["src_sar_cnt", "dst_sar_cnt"]] = feat[["src_sar_cnt", "dst_sar_cnt"]].fillna(0.0)
        feat["sar_touch"] = (feat["src_sar_cnt"] + feat["dst_sar_cnt"]) / (feat["deg"] + EPS)
    else:
        feat["sar_touch"] = 0.0

    feat["sar_account_flag"] = 0.0
    if sar_acc is not None and len(sar_acc) > 0:
        sar_acct_col = None
        for c in sar_acc.columns:
            if c.lower() in ["acct_id", "account_id"]:
                sar_acct_col = c
                break
        if sar_acct_col is not None:
            sar_set = set(sar_acc[sar_acct_col].astype(str).tolist())
            feat["sar_account_flag"] = feat["account_id"].isin(sar_set).astype(float)

    feat_cols = [
        "out_cnt", "in_cnt", "out_amt", "in_amt",
        "uniq_dst", "uniq_src", "active_days",
        "deg", "amt", "io_imbalance", "amt_imbalance",
        "avg_amt", "sar_touch", "sar_account_flag"
    ]

    X_np = feat[feat_cols].fillna(0.0).to_numpy(dtype=np.float32)
    mu = X_np.mean(axis=0)
    sigma = X_np.std(axis=0) + EPS
    X_np = (X_np - mu) / sigma

    account_ids = feat["account_id"].astype(str).tolist()
    acct2idx = {a: i for i, a in enumerate(account_ids)}

    t_series = feat["first_time"].copy()
    global_min_time = t_series.dropna().min()
    if pd.isna(global_min_time):
        t_days = np.zeros(len(feat), dtype=np.int32)
    else:
        t_days = ((t_series - global_min_time).dt.total_seconds() / 86400.0).fillna(0).astype(int).to_numpy()

    return feat, X_np, account_ids, acct2idx, t_days, feat_cols


# ===================== 团伙标签 =====================
def build_group_labels(bundle, account_ids):
    alert_acc = bundle["alert_acc"]
    alert_acct_col = bundle["alert_acct_col"]
    alert_id_col = bundle["alert_id_col"]

    acct2group = {}
    group2members = defaultdict(set)
    multi_group_accounts = set()
    temp = defaultdict(set)

    for row in alert_acc[[alert_acct_col, alert_id_col]].itertuples(index=False):
        a = str(row[0])
        g = str(row[1])
        temp[a].add(g)

    for a, gs in temp.items():
        if len(gs) > 1:
            multi_group_accounts.add(a)
        g = sorted(list(gs))[0]
        acct2group[a] = g
        group2members[g].add(a)

    account_group = np.array([acct2group.get(a, "NONE") for a in account_ids], dtype=object)
    in_group_mask = np.array([g != "NONE" for g in account_group], dtype=bool)
    single_group_mask = np.array([a not in multi_group_accounts for a in account_ids], dtype=bool)

    print(f"[INFO] total accounts             = {len(account_ids)}")
    print(f"[INFO] accounts with group label = {int(in_group_mask.sum())}")
    print(f"[INFO] multi-group accounts      = {len(multi_group_accounts)}")
    print(f"[INFO] usable single-group accts = {int((in_group_mask & single_group_mask).sum())}")
    print(f"[INFO] total true groups         = {len(group2members)}")

    return account_group, in_group_mask, single_group_mask, acct2group, group2members


def build_group_level_split(account_group, usable_anchor_idx, test_size=0.50, random_seed=42):
    usable_anchor_groups = account_group[usable_anchor_idx]
    usable_groups = np.array(sorted(list(set(usable_anchor_groups.tolist()))), dtype=object)

    if len(usable_groups) < 2:
        raise ValueError("Not enough groups for train/test split.")

    train_groups, test_groups = train_test_split(
        usable_groups,
        test_size=test_size,
        random_state=random_seed,
    )

    train_groups = set(train_groups.tolist())
    test_groups = set(test_groups.tolist())

    idx_train_anchor = np.array(
        [i for i in usable_anchor_idx if account_group[i] in train_groups],
        dtype=np.int64
    )
    idx_test_anchor = np.array(
        [i for i in usable_anchor_idx if account_group[i] in test_groups],
        dtype=np.int64
    )

    return idx_train_anchor, idx_test_anchor, train_groups, test_groups


# ===================== 交易邻居与 pair 统计 =====================
def build_neighbors_and_pair_stats(bundle, acct2idx, account_ids):
    tx = bundle["tx"]
    src_col = bundle["src_col"]
    dst_col = bundle["dst_col"]
    amt_col = bundle["amt_col"]

    nbr = [[] for _ in range(len(account_ids))]
    pair_cnt = defaultdict(int)
    pair_amt = defaultdict(float)

    for row in tx[[src_col, dst_col, amt_col]].itertuples(index=False):
        s = str(row[0])
        d = str(row[1])
        a = float(row[2])

        if s not in acct2idx or d not in acct2idx:
            continue

        si = acct2idx[s]
        di = acct2idx[d]

        nbr[si].append(di)
        nbr[di].append(si)

        key = (min(si, di), max(si, di))
        pair_cnt[key] += 1
        pair_amt[key] += a

    nbr = [np.array(sorted(set(x)), dtype=np.int64) if len(x) > 0 else np.array([], dtype=np.int64)
           for x in nbr]
    return nbr, pair_cnt, pair_amt


def make_day2idx(t_days):
    day2idx = defaultdict(list)
    for i, d in enumerate(t_days.tolist()):
        day2idx[int(d)].append(i)
    day2idx = {k: np.array(v, dtype=np.int64) for k, v in day2idx.items()}
    max_day = int(np.max(t_days)) if len(t_days) > 0 else 0
    return day2idx, max_day


# ===================== feature groups / 异常分数 =====================
def build_feature_groups_from_features(X_np, n_groups=4):
    D = X_np.shape[1]
    if n_groups <= 1:
        return [np.arange(D, dtype=np.int64)], 1

    groups = []
    indices = np.arange(D, dtype=np.int64)
    splits = np.array_split(indices, n_groups)
    for sp in splits:
        if len(sp) > 0:
            groups.append(np.array(sp, dtype=np.int64))
    return groups, len(groups)


def compute_anomaly_scores(X_np, feat_groups):
    X_abs = np.abs(X_np)
    s_list = []
    for g in feat_groups:
        sg = X_abs[:, g].mean(axis=1, keepdims=True)
        s_list.append(sg)
    s = np.concatenate(s_list, axis=1).astype(np.float32)
    return s


# ===================== incidence 构建：仅构建时间超边 =====================
def build_time_incidence(time_steps_sub, use_time=True):
    """
    仅根据子图内节点的时间信息构建时间超边。

    已删除：
    - 特征型超边及其风险加权机制

    返回：
    - H_time: 节点-时间超边关联矩阵
    - ew_time: 时间超边权重，默认全 1
    """
    n = len(time_steps_sub)
    time_rows, time_cols, time_vals = [], [], []
    ew_time = []

    if use_time:
        uniq_t = np.unique(time_steps_sub)
        eidx = 0
        for tt in uniq_t:
            members = np.where(time_steps_sub == tt)[0]
            if len(members) == 0:
                continue
            for i in members:
                time_rows.append(int(i))
                time_cols.append(int(eidx))
                time_vals.append(1.0)
            ew_time.append(1.0)
            eidx += 1

    if len(time_cols) == 0:
        H_time = coo_matrix((n, 0), dtype=np.float32)
        ew_time = np.zeros((0,), dtype=np.float32)
    else:
        H_time = coo_matrix(
            (np.array(time_vals, dtype=np.float32),
             (np.array(time_rows, dtype=np.int64), np.array(time_cols, dtype=np.int64))),
            shape=(n, max(time_cols) + 1),
            dtype=np.float32,
        )
        ew_time = np.array(ew_time, dtype=np.float32)

    return H_time, ew_time


# ===================== 模型：仅时间超图编码器 =====================
class TimeHGNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, alpha_time, dropout=0.0):
        super().__init__()
        self.lin_h = nn.Linear(in_dim, out_dim)
        self.lin_skip = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha_time = float(alpha_time)

    def forward(self, X, H_time, ew_time):
        X_time = hypergraph_propagation(H_time, X, ew_time)
        a_t = self.alpha_time
        X_mix = (1.0 - a_t) * X + a_t * X_time
        out = self.lin_h(X_mix) + self.lin_skip(X)
        out = F.relu(out)
        out = self.dropout(out)
        return out


class AnchorMemberHead(nn.Module):
    """
    anchor-member pair classification head.
    pair = [z_i, z_a, |z_i-z_a|, z_i*z_a]
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, Z, anchor_idx_local):
        z_anchor = Z[anchor_idx_local].unsqueeze(0)
        z_anchor_exp = z_anchor.expand(Z.size(0), -1)
        pair_feat = torch.cat([
            Z,
            z_anchor_exp,
            torch.abs(Z - z_anchor_exp),
            Z * z_anchor_exp,
        ], dim=1)
        logit = self.mlp(pair_feat).squeeze(-1)
        return logit


class TimeHGNNGroupModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, alpha_time, dropout=0.0):
        super().__init__()
        self.encoder = TimeHGNNLayer(in_dim, hidden_dim, alpha_time, dropout=dropout)
        self.head = AnchorMemberHead(hidden_dim)

    def forward(self, X, H_time, ew_time, anchor_idx_local):
        Z = self.encoder(X, H_time, ew_time)
        logit = self.head(Z, anchor_idx_local)
        return logit, Z


# ===================== 子图采样（group-level strict） =====================
def sample_subgraph_nodes_group_task(
    anchor_idx,
    t_days,
    s,
    day2idx,
    max_day,
    account_group,
    nbr,
    forbidden_groups,
):
    da = int(t_days[anchor_idx])
    d_min = max(0, da - DELTA_DAYS)
    d_max = min(max_day, da + DELTA_DAYS)

    pool = []
    for d in range(d_min, d_max + 1):
        if d in day2idx:
            pool.append(day2idx[d])

    if len(pool) == 0:
        return np.array([anchor_idx], dtype=np.int64)

    Wpool = np.concatenate(pool)

    if forbidden_groups is not None and len(forbidden_groups) > 0:
        mask = np.array([account_group[i] not in forbidden_groups for i in Wpool], dtype=bool)
        Wpool = Wpool[mask]

    if anchor_idx not in Wpool:
        Wpool = np.unique(np.concatenate([Wpool, np.array([anchor_idx], dtype=np.int64)]))

    if len(Wpool) == 0:
        return np.array([anchor_idx], dtype=np.int64)

    neigh = np.array(nbr[anchor_idx], dtype=np.int64)
    if len(neigh) > 0:
        in_win = (t_days[neigh] >= d_min) & (t_days[neigh] <= d_max)
        neigh = neigh[in_win]

        if forbidden_groups is not None and len(forbidden_groups) > 0:
            neigh = np.array(
                [i for i in neigh if account_group[i] not in forbidden_groups],
                dtype=np.int64
            )
    else:
        neigh = np.array([], dtype=np.int64)

    sW = s[Wpool]
    sim = cosine_sim(sW, s[anchor_idx])
    M = min(len(Wpool), max(BUDGET, 3 * BUDGET // 2))
    topM_local = np.argpartition(sim, -M)[-M:]
    similar_pool = Wpool[topM_local]

    target_neigh = int(BUDGET * P_CAND_NEIGHBOR)
    target_sim = BUDGET - target_neigh

    if len(neigh) > 0:
        take_n = min(target_neigh, len(neigh))
        sub_n = np.random.choice(neigh, size=take_n, replace=False)
    else:
        sub_n = np.array([], dtype=np.int64)

    rem_sim_pool = np.setdiff1d(similar_pool, sub_n, assume_unique=False)
    rem_sim_pool = np.setdiff1d(rem_sim_pool, np.array([anchor_idx], dtype=np.int64), assume_unique=False)

    if len(rem_sim_pool) > 0:
        take_s = min(target_sim, len(rem_sim_pool))
        sub_s = np.random.choice(rem_sim_pool, size=take_s, replace=False)
    else:
        sub_s = np.array([], dtype=np.int64)

    sub_nodes = np.unique(np.concatenate([[anchor_idx], sub_n, sub_s]))

    if len(sub_nodes) < BUDGET:
        need = BUDGET - len(sub_nodes)
        extra_pool = np.setdiff1d(Wpool, sub_nodes, assume_unique=False)
        if len(extra_pool) > 0:
            extra = np.random.choice(extra_pool, size=min(need, len(extra_pool)), replace=False)
            sub_nodes = np.unique(np.concatenate([sub_nodes, extra]))

    return sub_nodes.astype(np.int64)


def build_same_group_labels(sub_nodes, anchor_idx, account_group):
    g_anchor = account_group[anchor_idx]
    y = np.zeros(len(sub_nodes), dtype=np.int32)
    if g_anchor == "NONE":
        return y
    for i, gi in enumerate(sub_nodes):
        y[i] = int(account_group[gi] == g_anchor)
    return y


# ===================== 训练 / 推理 =====================
def run_group_recovery(
    X_np,
    t_days,
    account_ids,
    account_group,
    feat_groups,
    s,
    day2idx,
    max_day,
    nbr,
    idx_train_anchor,
    idx_test_anchor,
    train_groups,
    test_groups,
    group2members,
):
    X_all_tensor = torch.from_numpy(X_np).float().to(device)
    _, F_dim = X_np.shape

    model = TimeHGNNGroupModel(
        in_dim=F_dim,
        hidden_dim=HIDDEN_DIM,
        alpha_time=ALPHA_TIME,
        dropout=DROPOUT,
    ).to(device)

    pos_weight = torch.tensor(
        [W_POS_MEMBER / (W_NEG_MEMBER + EPS)],
        dtype=torch.float32,
        device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print("\n==================== GROUP MEMBER RECOVERY ====================")
    print(f"train groups = {len(train_groups)}, test groups = {len(test_groups)}")
    print(f"train anchors = {len(idx_train_anchor)}, test anchors = {len(idx_test_anchor)}")
    print(f"alpha_time={ALPHA_TIME}")
    print("[INFO] time-only model: feature hyperedges and risk-weighted feature hyperedges are disabled.")
    print(f"BUDGET={BUDGET}, DELTA_DAYS={DELTA_DAYS}, EPOCHS={EPOCHS}, NUM_TRAIN_SUBGRAPHS={NUM_TRAIN_SUBGRAPHS}")
    print(f"ABLATE_MULTI_SUBGRAPH_INFERENCE={ABLATE_MULTI_SUBGRAPH_INFERENCE}")
    print(f"ABLATE_CONSISTENCY_REGULARIZATION={ABLATE_CONSISTENCY_REGULARIZATION}")
    print(f"NUM_SUBGRAPH_INFER_TRAIN={NUM_SUBGRAPH_INFER_TRAIN}")
    print(f"NUM_SUBGRAPH_INFER_TEST={NUM_SUBGRAPH_INFER_TEST}")
    print(f"LAMBDA_CONS={LAMBDA_CONS}")

    # ========== train ==========
    model.train()

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        total_cls = 0.0
        total_steps = 0

        anchor_groups = account_group[idx_train_anchor]
        anchor_w = np.array(
            [len(group2members[g]) if g in group2members else 1 for g in anchor_groups],
            dtype=np.float64
        )
        anchor_w = anchor_w / (anchor_w.sum() + EPS)

        for step in range(NUM_TRAIN_SUBGRAPHS):
            a_pos = np.random.choice(len(idx_train_anchor), p=anchor_w)
            anchor = idx_train_anchor[a_pos]

            logits_list = []
            labels_list = []

            for _ in range(NUM_SUB_PER_ANCHOR_TRAIN):
                sub_nodes = sample_subgraph_nodes_group_task(
                    anchor_idx=anchor,
                    t_days=t_days,
                    s=s,
                    day2idx=day2idx,
                    max_day=max_day,
                    account_group=account_group,
                    nbr=nbr,
                    forbidden_groups=test_groups,
                )

                local_anchor = np.where(sub_nodes == anchor)[0]
                if len(local_anchor) == 0:
                    continue
                local_anchor = int(local_anchor[0])

                X_sub = X_all_tensor[sub_nodes]
                t_sub = t_days[sub_nodes]
                s_sub = s[sub_nodes]

                H_time_coo, ew_time_np = build_time_incidence(
                    time_steps_sub=t_sub,
                    use_time=True,
                )
                H_time_sp = scipy_coo_to_torch_sparse(H_time_coo, device) if H_time_coo.shape[1] > 0 else None
                ew_time = torch.from_numpy(ew_time_np).float().to(device) if ew_time_np.size > 0 else None

                y_sub = build_same_group_labels(sub_nodes, anchor, account_group)

                logit_sub, _ = model(
                    X_sub,
                    H_time_sp, ew_time,
                    local_anchor,
                )

                logits_list.append(logit_sub)
                labels_list.append(torch.from_numpy(y_sub.astype(np.float32)).to(device))

            if len(logits_list) == 0:
                continue

            logits_cat = torch.cat(logits_list, dim=0)
            labels_cat = torch.cat(labels_list, dim=0)

            cls_loss = criterion(logits_cat, labels_cat)
            loss = cls_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_cls += float(cls_loss.item())
            total_steps += 1

            if (step + 1) % 1000 == 0:
                print(
                    f"Epoch {epoch} | Step {step+1}/{NUM_TRAIN_SUBGRAPHS} | "
                    f"loss={total_loss/max(total_steps,1):.4f} | "
                    f"cls={total_cls/max(total_steps,1):.4f}"
                )

        print(
            f"[Epoch {epoch}] avg_loss={total_loss/max(total_steps,1):.4f}, "
            f"cls={total_cls/max(total_steps,1):.4f}"
        )

    # ========== inference ==========
    model.eval()

    def infer_for_anchor(anchor_idx, num_subgraphs_per_anchor, split_name):
        pred_prob_sum = defaultdict(float)
        pred_prob_cnt = defaultdict(int)

        if split_name == "train":
            forbidden_groups = test_groups
        else:
            forbidden_groups = train_groups

        effective_num_subgraphs = 1 if ABLATE_MULTI_SUBGRAPH_INFERENCE else num_subgraphs_per_anchor

        for _ in range(effective_num_subgraphs):
            sub_nodes = sample_subgraph_nodes_group_task(
                anchor_idx=anchor_idx,
                t_days=t_days,
                s=s,
                day2idx=day2idx,
                max_day=max_day,
                account_group=account_group,
                nbr=nbr,
                forbidden_groups=forbidden_groups,
            )

            local_anchor = np.where(sub_nodes == anchor_idx)[0]
            if len(local_anchor) == 0:
                continue
            local_anchor = int(local_anchor[0])

            X_sub = X_all_tensor[sub_nodes]
            t_sub = t_days[sub_nodes]
            s_sub = s[sub_nodes]

            H_time_coo, ew_time_np = build_time_incidence(
                time_steps_sub=t_sub,
                use_time=True,
            )
            H_time_sp = scipy_coo_to_torch_sparse(H_time_coo, device) if H_time_coo.shape[1] > 0 else None
            ew_time = torch.from_numpy(ew_time_np).float().to(device) if ew_time_np.size > 0 else None

            with torch.no_grad():
                logit_sub, _ = model(
                    X_sub,
                    H_time_sp, ew_time,
                    local_anchor,
                )
                prob_sub = torch.sigmoid(logit_sub).detach().cpu().numpy()

            for gi, p in zip(sub_nodes.tolist(), prob_sub.tolist()):
                pred_prob_sum[gi] += float(p)
                pred_prob_cnt[gi] += 1

        pred_prob = {}
        for gi in pred_prob_sum.keys():
            pred_prob[gi] = pred_prob_sum[gi] / (pred_prob_cnt[gi] + EPS)

        return pred_prob

    def evaluate_anchor_set(anchor_indices, split_name, num_subgraphs_per_anchor):
        y_true_all = []
        y_prob_all = []
        y_pred_all = []

        pred_rows = []

        for k, anchor_idx in enumerate(anchor_indices.tolist()):
            pred_prob = infer_for_anchor(anchor_idx, num_subgraphs_per_anchor, split_name)

            g_true = account_group[anchor_idx]
            truth_members = set(np.where(account_group == g_true)[0].tolist()) if g_true != "NONE" else set()

            pred_members = set([gi for gi, p in pred_prob.items() if p >= 0.5])

            eval_nodes = sorted(list(pred_prob.keys()))
            for gi in eval_nodes:
                yi = int(account_group[gi] == g_true) if g_true != "NONE" else 0
                pi = float(pred_prob[gi])
                y_true_all.append(yi)
                y_prob_all.append(pi)
                y_pred_all.append(int(pi >= 0.5))

            gp, gr, gf1, giou, inter = group_prf(pred_members, truth_members)

            pred_rows.append({
                "split": split_name,
                "anchor_idx": int(anchor_idx),
                "anchor_account": account_ids[anchor_idx],
                "true_group": g_true,
                "true_group_size": int(len(truth_members)),
                "pred_group_size": int(len(pred_members)),
                "group_precision": float(gp),
                "group_recall": float(gr),
                "group_f1": float(gf1),
                "group_iou": float(giou),
                "intersection_size": int(inter),
                "effective_num_subgraphs": int(1 if ABLATE_MULTI_SUBGRAPH_INFERENCE else num_subgraphs_per_anchor),
            })

            if (k + 1) % 200 == 0 or (k + 1) == len(anchor_indices):
                print(f"[{split_name}] evaluated anchors {k+1}/{len(anchor_indices)}")

        pred_df = pd.DataFrame(pred_rows)

        out = {}
        out["acc"] = float(accuracy_score(y_true_all, y_pred_all)) if len(y_true_all) > 0 else float("nan")
        out["prec"] = float(precision_score(y_true_all, y_pred_all, zero_division=0)) if len(y_true_all) > 0 else float("nan")
        out["rec"] = float(recall_score(y_true_all, y_pred_all, zero_division=0)) if len(y_true_all) > 0 else float("nan")
        out["f1"] = float(f1_score(y_true_all, y_pred_all, zero_division=0)) if len(y_true_all) > 0 else float("nan")
        out["roc_auc"] = safe_roc_auc(y_true_all, y_prob_all) if len(y_true_all) > 0 else float("nan")
        out["pr_auc"] = safe_pr_auc(y_true_all, y_prob_all) if len(y_true_all) > 0 else float("nan")

        out["avg_group_precision"] = float(pred_df["group_precision"].mean()) if len(pred_df) > 0 else 0.0
        out["avg_group_recall"] = float(pred_df["group_recall"].mean()) if len(pred_df) > 0 else 0.0
        out["avg_group_f1"] = float(pred_df["group_f1"].mean()) if len(pred_df) > 0 else 0.0
        out["avg_group_iou"] = float(pred_df["group_iou"].mean()) if len(pred_df) > 0 else 0.0
        out["effective_num_subgraphs"] = int(1 if ABLATE_MULTI_SUBGRAPH_INFERENCE else num_subgraphs_per_anchor)

        return out, pred_df

    print("\n[INFER] Train anchors.")
    train_m, train_pred_df = evaluate_anchor_set(idx_train_anchor, "train", NUM_SUBGRAPH_INFER_TRAIN)
    print("[INFER] Test anchors.")
    test_m, test_pred_df = evaluate_anchor_set(idx_test_anchor, "test", NUM_SUBGRAPH_INFER_TEST)

    print("\n---- TRAIN MEMBER RECOVERY ----")
    for k, v in train_m.items():
        print(f"{k:20s}: {v:.6f}" if isinstance(v, float) and not math.isnan(v) else f"{k:20s}: {v}")

    print("---- TEST MEMBER RECOVERY ----")
    for k, v in test_m.items():
        print(f"{k:20s}: {v:.6f}" if isinstance(v, float) and not math.isnan(v) else f"{k:20s}: {v}")

    result = {
        "task": "amlsim_group_member_recovery_group_strict_timeonly",
        "ablate_multi_subgraph_inference": int(ABLATE_MULTI_SUBGRAPH_INFERENCE),
        "ablate_consistency_regularization": int(ABLATE_CONSISTENCY_REGULARIZATION),
        "num_train_subgraphs": int(NUM_TRAIN_SUBGRAPHS),
        "num_sub_per_anchor_train": int(NUM_SUB_PER_ANCHOR_TRAIN),
        "num_subgraph_infer_train": int(NUM_SUBGRAPH_INFER_TRAIN),
        "num_subgraph_infer_test": int(NUM_SUBGRAPH_INFER_TEST),
        "lambda_cons": float(LAMBDA_CONS),
    }
    for k, v in train_m.items():
        result["train_" + k] = v
    for k, v in test_m.items():
        result["test_" + k] = v

    pred_df_all = pd.concat([train_pred_df, test_pred_df], axis=0, ignore_index=True)
    return result, pred_df_all


# ===================== 主程序 =====================
def main():
    bundle = load_amlsim_tables()
    feat_df, X_np, account_ids, acct2idx, t_days, feature_names = build_account_features(bundle)
    account_group, in_group_mask, single_group_mask, acct2group, group2members = build_group_labels(bundle, account_ids)
    nbr, pair_cnt, pair_amt = build_neighbors_and_pair_stats(bundle, acct2idx, account_ids)
    day2idx, max_day = make_day2idx(t_days)

    usable_anchor_mask = in_group_mask & single_group_mask
    usable_anchor_idx = np.where(usable_anchor_mask)[0]
    usable_anchor_groups = account_group[usable_anchor_idx]

    print(f"[INFO] usable anchor count = {len(usable_anchor_idx)}")
    grp_cnt = pd.Series(usable_anchor_groups).value_counts().to_dict()
    print(f"[INFO] group distribution among anchors = {grp_cnt}")

    idx_train_anchor, idx_test_anchor, train_groups, test_groups = build_group_level_split(
        account_group=account_group,
        usable_anchor_idx=usable_anchor_idx,
        test_size=TEST_SIZE,
        random_seed=SEED,
    )

    print("\n[GROUP-LEVEL STRICT SPLIT]")
    print("train groups :", len(train_groups))
    print("test groups  :", len(test_groups))
    print("train anchors:", len(idx_train_anchor))
    print("test anchors :", len(idx_test_anchor))

    train_anchor_groups = set(account_group[idx_train_anchor].tolist())
    test_anchor_groups = set(account_group[idx_test_anchor].tolist())
    print("group overlap between train/test:", len(train_anchor_groups & test_anchor_groups))
    assert len(train_anchor_groups & test_anchor_groups) == 0, "Train/Test groups overlap!"

    print("sample train groups:", list(sorted(train_groups))[:10])
    print("sample test groups :", list(sorted(test_groups))[:10])

    feat_groups, K = build_feature_groups_from_features(X_np, n_groups=4)
    s = compute_anomaly_scores(X_np, feat_groups)

    result, pred_df_all = run_group_recovery(
        X_np=X_np,
        t_days=t_days,
        account_ids=account_ids,
        account_group=account_group,
        feat_groups=feat_groups,
        s=s,
        day2idx=day2idx,
        max_day=max_day,
        nbr=nbr,
        idx_train_anchor=idx_train_anchor,
        idx_test_anchor=idx_test_anchor,
        train_groups=train_groups,
        test_groups=test_groups,
        group2members=group2members,
    )

    result_csv = "amlsim_group_recovery_timeonly_results.csv"
    pred_csv = "amlsim_group_recovery_timeonly_predictions.csv"

    write_header = not os.path.exists(result_csv)
    with open(result_csv, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(result)

    pred_df_all.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    print(f"\n[OK] Saved results to {result_csv}")
    print(f"[OK] Saved predictions to {pred_csv}")
    print(f"[OK] Log saved to {log_path}")


if __name__ == "__main__":
    main()