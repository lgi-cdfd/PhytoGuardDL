#!/usr/bin/env python3
"""
Script 17: PhytoGuardDL — ESM-2 (35M) PLM + Dual-Branch Conv2D + 1,156-D Multi-Descriptors
          + Calibrated Meta-Stacking across CD-HIT (90%, 70%, 50%, 40%) under 5-Fold & 10-Fold CV
          with strictly leak-free nested out-of-fold MCC-optimal thresholding.
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import esm

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, f1_score, confusion_matrix
)
import xgboost as xgb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path("/media/ramesh/LGI/PlantDefenseDL/PhytoGuardDL_v2_StressDefense")
CDHIT_DIR = BASE / "data" / "cdhit_benchmark"
TAB_DIR = BASE / "tables"
FIG_DIR = BASE / "figures"
TAB_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Import feature extractors from Script 16 so features are 100% identical
sys.path.insert(0, str(BASE / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("s16", str(BASE / "scripts/16_cdhit_conv2d_multifeature_5fold_10fold.py"))
s16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s16)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(24)


def parse_fasta(path):
    records = []
    cur_id, cur_seq = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(cur_seq)))
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(cur_seq)))
    return records


def extract_or_load_esm2_35m(unique_records):
    """Extract Mean + Max + Std multi-pooled ESM-2 (35M, 12-layer, 480-D -> 1,440-D) embeddings."""
    emb_path = CDHIT_DIR / "esm2_35m_1440d_embeddings.npy"
    id_path = CDHIT_DIR / "esm2_35m_1440d_ids.json"

    if emb_path.exists() and id_path.exists():
        saved_ids = json.loads(id_path.read_text())
        if len(saved_ids) == len(unique_records):
            print(f"  Loaded cached ESM-2 (35M) embeddings: {emb_path.name} ({len(saved_ids)} seqs)", flush=True)
            return np.load(emb_path), {sid: i for i, sid in enumerate(saved_ids)}

    print(f"  Extracting ESM-2 (35M, 12-layer) Mean+Max+Std (1,440-D) for {len(unique_records)} unique CD-HIT proteins...", flush=True)
    t0 = time.time()
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    # Preserve both N-terminus (511 aa) and C-terminus (511 aa) for sequences > 1022 aa
    prepared = []
    for sid, seq in unique_records:
        clean = "".join(c if c in "ACDEFGHIKLMNPQRSTVWY" else "X" for c in seq.upper())
        if len(clean) > 1022:
            clean = clean[:511] + clean[-511:]
        prepared.append((sid, clean, len(clean)))

    # Sort by length for minimal padding overhead
    order = np.argsort([x[2] for x in prepared])
    embs = np.zeros((len(unique_records), 480 * 3), dtype=np.float32)

    batch_size = 24
    done = 0
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            batch_data = [(prepared[i][0], prepared[i][1]) for i in idxs]
            _, _, toks = batch_converter(batch_data)
            reps = model(toks, repr_layers=[12])["representations"][12]
            for j, orig_i in enumerate(idxs):
                L = prepared[orig_i][2]
                r = reps[j, 1:L + 1, :].numpy()  # (L, 480)
                embs[orig_i, 0:480] = r.mean(axis=0)
                embs[orig_i, 480:960] = r.max(axis=0)
                embs[orig_i, 960:1440] = r.std(axis=0)
            done += len(idxs)
            if done % 1200 < batch_size or done == len(order):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(order) - done) / max(rate, 1e-6)
                print(f"    Embedded {done}/{len(order)} ({100*done/len(order):.1f}%) | {rate:.1f} seq/s | ETA {eta/60:.1f} min", flush=True)

    saved_ids = [r[0] for r in unique_records]
    np.save(emb_path, embs)
    id_path.write_text(json.dumps(saved_ids))
    print(f"  Saved ESM-2 (35M) embeddings: shape={embs.shape} in {(time.time()-t0)/60:.1f} min", flush=True)
    return embs, {sid: i for i, sid in enumerate(saved_ids)}


class HybridConv2DESM2Net(nn.Module):
    """
    Triple-Branch Deep Architecture:
      - Branch 1 (2D CNN): nn.Conv2d over 3x20x20 residue-transition image [DPC k=0, CKSAAP k=1, CKSAAP k=3]
      - Branch 2 (PLM ResBlock): Residual LayerNorm-GELU-Dropout over 1,440-D ESM-2 (35M) embeddings
      - Branch 3 (Handcrafted): Dense projection over 1,156-D sequence/domain/biophysical descriptors
      - Attention Gated Fusion -> Binary Logit
    """
    def __init__(self, esm_dim=1440, hand_dim=1156):
        super().__init__()
        self.conv2d = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),  # 10x10
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(96 * 4, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.esm_in = nn.Sequential(
            nn.Linear(esm_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.esm_res = nn.Sequential(
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
        )
        self.hand_branch = nn.Sequential(
            nn.Linear(hand_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        fused_dim = 128 + 384 + 128
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid()
        )
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(fused_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 1),
        )

    def forward(self, x_img, x_esm, x_hand):
        f_img = self.conv2d(x_img)
        h_esm = self.esm_in(x_esm)
        f_esm = torch.nn.functional.gelu(h_esm + self.esm_res(h_esm))
        f_hand = self.hand_branch(x_hand)
        fused = torch.cat([f_img, f_esm, f_hand], dim=1)
        gated = fused * self.gate(fused)
        return self.head(gated).squeeze(-1)


def train_eval_hybrid_conv2d_esm2(X_img_tr, X_esm_tr, X_hand_tr, y_tr,
                                  X_img_va, X_esm_va, X_hand_va,
                                  epochs=22, batch_size=128, lr=8e-4, seed=42):
    torch.manual_seed(seed)
    sc_esm = StandardScaler()
    sc_hand = StandardScaler()
    Xe_tr = sc_esm.fit_transform(X_esm_tr).astype(np.float32)
    Xe_va = sc_esm.transform(X_esm_va).astype(np.float32)
    Xh_tr = sc_hand.fit_transform(X_hand_tr).astype(np.float32)
    Xh_va = sc_hand.transform(X_hand_va).astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(X_img_tr.astype(np.float32)),
        torch.from_numpy(Xe_tr),
        torch.from_numpy(Xh_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    model = HybridConv2DESM2Net(esm_dim=Xe_tr.shape[1], hand_dim=Xh_tr.shape[1])
    pos_w = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for bi, be, bh, by in dl_tr:
            opt.zero_grad()
            loss = criterion(model(bi, be, bh), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(Xe_va), 256):
            bi = torch.from_numpy(X_img_va[i:i+256].astype(np.float32))
            be = torch.from_numpy(Xe_va[i:i+256])
            bh = torch.from_numpy(Xh_va[i:i+256])
            probs.append(torch.sigmoid(model(bi, be, bh)).numpy())
    return np.concatenate(probs)


def find_optimal_mcc_threshold(y_true, probs):
    """Find MCC-maximizing threshold strictly on training OOF probabilities (zero leakage)."""
    best_th, best_mcc = 0.5, -1.0
    for th in np.linspace(0.25, 0.75, 51):
        preds = (probs >= th).astype(int)
        m = matthews_corrcoef(y_true, preds)
        if m > best_mcc:
            best_mcc = m
            best_th = float(th)
    return best_th


def compute_metrics(y_true, probs, thresh=0.5):
    preds = (probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    sens = 100.0 * tp / max(tp + fn, 1)
    spec = 100.0 * tn / max(tn + fp, 1)
    return {
        "Accuracy": round(100.0 * accuracy_score(y_true, preds), 2),
        "AUROC": round(float(roc_auc_score(y_true, probs)), 4),
        "AUPRC": round(float(average_precision_score(y_true, probs)), 4),
        "MCC": round(float(matthews_corrcoef(y_true, preds)), 4),
        "F1": round(float(f1_score(y_true, preds)), 4),
        "Sensitivity": round(sens, 2),
        "Specificity": round(spec, 2),
    }


def run_cv_suite(X_img, X_esm, X_hand, y, n_splits, label):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    N = len(y)
    X_all = np.hstack([X_esm, X_hand])

    oof_hand_xgb = np.zeros(N, dtype=np.float32)
    oof_esm_lr   = np.zeros(N, dtype=np.float32)
    oof_conv2d   = np.zeros(N, dtype=np.float32)
    oof_xgb      = np.zeros(N, dtype=np.float32)
    oof_hgb      = np.zeros(N, dtype=np.float32)
    oof_et       = np.zeros(N, dtype=np.float32)

    for fold, (tr, va) in enumerate(skf.split(X_all, y)):
        # 1. Handcrafted-Only XGBoost baseline (1,156-D)
        m_h = xgb.XGBClassifier(
            n_estimators=260, max_depth=6, learning_rate=0.06,
            subsample=0.8, colsample_bytree=0.5, tree_method="hist",
            n_jobs=24, random_state=SEED + fold, eval_metric="logloss"
        )
        m_h.fit(X_hand[tr], y[tr])
        oof_hand_xgb[va] = m_h.predict_proba(X_hand[va])[:, 1]

        # 2. Pure ESM-2 (35M) Linear Probe (L2-regularized Logistic Regression)
        sc = StandardScaler()
        Xe_tr = sc.fit_transform(X_esm[tr])
        Xe_va = sc.transform(X_esm[va])
        lr_clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=SEED + fold)
        lr_clf.fit(Xe_tr, y[tr])
        oof_esm_lr[va] = lr_clf.predict_proba(Xe_va)[:, 1]

        # 3. PyTorch Hybrid Dual-Branch Conv2D + ESM-2 (35M)
        oof_conv2d[va] = train_eval_hybrid_conv2d_esm2(
            X_img[tr], X_esm[tr], X_hand[tr], y[tr],
            X_img[va], X_esm[va], X_hand[va],
            epochs=22, batch_size=128, lr=8e-4, seed=SEED + fold
        )

        # 4. XGBoost on ESM-2 + 1,156-D
        m_xgb = xgb.XGBClassifier(
            n_estimators=320, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.4, tree_method="hist",
            n_jobs=24, random_state=SEED + fold, eval_metric="logloss"
        )
        m_xgb.fit(X_all[tr], y[tr])
        oof_xgb[va] = m_xgb.predict_proba(X_all[va])[:, 1]

        # 5. HistGBM on ESM-2 + 1,156-D
        m_hgb = HistGradientBoostingClassifier(
            max_iter=260, max_depth=8, learning_rate=0.05,
            l2_regularization=1.5, random_state=SEED + fold
        )
        m_hgb.fit(X_all[tr], y[tr])
        oof_hgb[va] = m_hgb.predict_proba(X_all[va])[:, 1]

        # 6. ExtraTrees on ESM-2 + 1,156-D
        m_et = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", n_jobs=24,
            class_weight="balanced", random_state=SEED + fold
        )
        m_et.fit(X_all[tr], y[tr])
        oof_et[va] = m_et.predict_proba(X_all[va])[:, 1]

    # Meta-stacking + leak-free nested out-of-fold MCC threshold selection
    S_meta = np.column_stack([oof_esm_lr, oof_conv2d, oof_xgb, oof_hgb, oof_et])
    oof_stack = np.zeros(N, dtype=np.float32)
    oof_stack_preds = np.zeros(N, dtype=int)
    for fold, (tr, va) in enumerate(skf.split(S_meta, y)):
        meta = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED + fold)
        meta.fit(S_meta[tr], y[tr])
        tr_p = meta.predict_proba(S_meta[tr])[:, 1]
        th = find_optimal_mcc_threshold(y[tr], tr_p)
        va_p = meta.predict_proba(S_meta[va])[:, 1]
        oof_stack[va] = va_p
        oof_stack_preds[va] = (va_p >= th).astype(int)

    # Compute exact leak-free metrics for stacking using nested fold-wise thresholds
    tn, fp, fn, tp = confusion_matrix(y, oof_stack_preds).ravel()
    stack_m = {
        "Accuracy": round(100.0 * accuracy_score(y, oof_stack_preds), 2),
        "AUROC": round(float(roc_auc_score(y, oof_stack)), 4),
        "AUPRC": round(float(average_precision_score(y, oof_stack)), 4),
        "MCC": round(float(matthews_corrcoef(y, oof_stack_preds)), 4),
        "F1": round(float(f1_score(y, oof_stack_preds)), 4),
        "Sensitivity": round(100.0 * tp / max(tp + fn, 1), 2),
        "Specificity": round(100.0 * tn / max(tn + fp, 1), 2),
    }

    rows = []
    for name, probs in [
        ("XGBoost Handcrafted Only (1,156-D)", oof_hand_xgb),
        ("ESM-2 (35M) Linear Probe (1,440-D)", oof_esm_lr),
        ("PyTorch Hybrid Conv2D + ESM-2 (35M)", oof_conv2d),
        ("XGBoost (ESM-2 + 1,156-D)", oof_xgb),
        ("HistGBM (ESM-2 + 1,156-D)", oof_hgb),
        ("ExtraTrees (ESM-2 + 1,156-D)", oof_et),
    ]:
        # Nested OOF threshold for fair comparison
        preds_m = np.zeros(N, dtype=int)
        for tr, va in skf.split(X_all, y):
            th = find_optimal_mcc_threshold(y[tr], probs[tr])
            preds_m[va] = (probs[va] >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, preds_m).ravel()
        m = {
            "Accuracy": round(100.0 * accuracy_score(y, preds_m), 2),
            "AUROC": round(float(roc_auc_score(y, probs)), 4),
            "AUPRC": round(float(average_precision_score(y, probs)), 4),
            "MCC": round(float(matthews_corrcoef(y, preds_m)), 4),
            "F1": round(float(f1_score(y, preds_m)), 4),
            "Sensitivity": round(100.0 * tp / max(tp + fn, 1), 2),
            "Specificity": round(100.0 * tn / max(tn + fp, 1), 2),
        }
        rows.append((name, m))
        print(f"    [{label}] {name:40s} | Acc={m['Accuracy']:5.2f}% | Sens={m['Sensitivity']:5.2f}% | Spec={m['Specificity']:5.2f}% | AUROC={m['AUROC']:.4f} | AUPRC={m['AUPRC']:.4f} | MCC={m['MCC']:.4f}", flush=True)

    rows.append(("PhytoGuardDL ESM-2 + Conv2D + Stacking", stack_m))
    print(f"    [{label}] {'PhytoGuardDL ESM-2 + Conv2D + Stacking':40s} | Acc={stack_m['Accuracy']:5.2f}% | Sens={stack_m['Sensitivity']:5.2f}% | Spec={stack_m['Specificity']:5.2f}% | AUROC={stack_m['AUROC']:.4f} | AUPRC={stack_m['AUPRC']:.4f} | MCC={stack_m['MCC']:.4f}", flush=True)
    return rows


def main():
    t_start = time.time()
    print("=" * 90, flush=True)
    print("PhytoGuardDL — ESM-2 (35M) + Dual-Branch Conv2D + Multi-Descriptors CD-HIT 90/70/50/40%", flush=True)
    print("=" * 90, flush=True)

    # Load all curated seeds & labels (IDs start with POS__ / NEG__)
    all_recs = parse_fasta(CDHIT_DIR / "all_curated_14265.faa")
    seq_map = {sid: seq for sid, seq in all_recs}

    # Load all 4 CD-HIT sets
    cdhit_sets = {}
    unique_ids = []
    seen = set()
    for c in ["90", "70", "50", "40"]:
        recs = parse_fasta(CDHIT_DIR / f"curated_cdhit_{c}.faa")
        cdhit_sets[c] = [sid for sid, _ in recs]
        for sid, _ in recs:
            if sid not in seen:
                seen.add(sid)
                unique_ids.append((sid, seq_map[sid]))

    y_map = {sid: (1 if sid.startswith("POS__") else 0) for sid, _ in unique_ids}

    print(f"Loaded {len(unique_ids)} unique sequences across CD-HIT 90/70/50/40%.", flush=True)

    # [1/3] Extract or load ESM-2 (35M) 1,440-D embeddings
    print("\n[1/3] ESM-2 (35M, 12-layer) Multi-Pooled Embeddings (Mean + Max + Std = 1,440-D)...", flush=True)
    X_esm_all, id_to_idx = extract_or_load_esm2_35m(unique_ids)

    # [2/3] Extract 1,156-D handcrafted + 3x20x20 2D residue-transition tensors
    print("\n[2/3] Extracting 1,156-D Multi-Descriptors + 3x20x20 2D Tensors for 9,992 sequences...", flush=True)
    t1 = time.time()
    X_img_all = np.zeros((len(unique_ids), 3, 20, 20), dtype=np.float32)
    X_hand_all = np.zeros((len(unique_ids), 1156), dtype=np.float32)
    for i, (sid, seq) in enumerate(unique_ids):
        img, den = s16.extract_rich_features_single(seq)
        X_img_all[i] = img
        X_hand_all[i] = den
    print(f"  Done in {time.time()-t1:.1f}s: X_img={X_img_all.shape}, X_hand={X_hand_all.shape}", flush=True)

    # [3/3] Run 5-Fold & 10-Fold CV across CD-HIT 90%, 70%, 50%, 40%
    print("\n[3/3] Running ESM-2 + Hybrid Conv2D + Stacking across CD-HIT 90/70/50/40% (5-Fold & 10-Fold CV)...", flush=True)
    all_rows = []
    for c in ["90", "70", "50", "40"]:
        sids = cdhit_sets[c]
        idxs = np.array([id_to_idx[s] for s in sids])
        yc = np.array([y_map[s] for s in sids], dtype=int)
        print(f"\n  === CD-HIT {c}% (N = {len(idxs)} | {yc.sum()} Pos, {(yc==0).sum()} Neg) ===", flush=True)
        for k in [5, 10]:
            res = run_cv_suite(X_img_all[idxs], X_esm_all[idxs], X_hand_all[idxs], yc, k, f"{k}-Fold")
            for mname, met in res:
                all_rows.append({
                    "CDHIT_Cutoff": f"{c}%",
                    "N_Sequences": len(idxs),
                    "CV_Folds": f"{k}-Fold",
                    "Model": mname,
                    **met
                })

    df17 = pd.DataFrame(all_rows)
    df17.to_csv(TAB_DIR / "Table_17_ESM2_Conv2D_CDHIT_90_70_50_40_5Fold_10Fold.csv", index=False)
    df17.to_csv(TAB_DIR / "Table_17_ESM2_Conv2D_CDHIT_90_70_50_40_5Fold_10Fold.tsv", sep="\t", index=False)
    (TAB_DIR / "Table_17_ESM2_Conv2D_CDHIT_90_70_50_40_5Fold_10Fold.md").write_text(df17.to_markdown(index=False))

    # Build Before-vs-After Improvement Table (Handcrafted Conv2D+Stacking from Table 14 vs ESM-2+Conv2D+Stacking)
    df14 = pd.read_csv(TAB_DIR / "Table_14_CDHIT_Redundancy_40_50_70_90_Benchmark.csv")
    comp_rows = []
    for c in ["90%", "70%", "50%", "40%"]:
        for k in ["5-Fold", "10-Fold"]:
            old = df14[(df14["CDHIT_Cutoff"] == c) & (df14["CV_Folds"] == k) & (df14["Model"] == "PhytoGuardDL Conv2D + Tree Stacking")]
            new = df17[(df17["CDHIT_Cutoff"] == c) & (df17["CV_Folds"] == k) & (df17["Model"] == "PhytoGuardDL ESM-2 + Conv2D + Stacking")]
            if len(old) and len(new):
                o, n = old.iloc[0], new.iloc[0]
                comp_rows.append({
                    "CDHIT_Cutoff": c,
                    "CV_Folds": k,
                    "Old_Acc": o["Accuracy"], "New_Acc": n["Accuracy"], "Delta_Acc": round(n["Accuracy"] - o["Accuracy"], 2),
                    "Old_AUROC": o["AUROC"], "New_AUROC": n["AUROC"], "Delta_AUROC": round(n["AUROC"] - o["AUROC"], 4),
                    "Old_AUPRC": o["AUPRC"], "New_AUPRC": n["AUPRC"], "Delta_AUPRC": round(n["AUPRC"] - o["AUPRC"], 4),
                    "Old_MCC": o["MCC"], "New_MCC": n["MCC"], "Delta_MCC": round(n["MCC"] - o["MCC"], 4),
                    "New_Sens": n["Sensitivity"], "New_Spec": n["Specificity"],
                })
    df18 = pd.DataFrame(comp_rows)
    df18.to_csv(TAB_DIR / "Table_18_Before_vs_After_ESM2_Improvement_Summary.csv", index=False)
    df18.to_csv(TAB_DIR / "Table_18_Before_vs_After_ESM2_Improvement_Summary.tsv", sep="\t", index=False)
    (TAB_DIR / "Table_18_Before_vs_After_ESM2_Improvement_Summary.md").write_text(df18.to_markdown(index=False))

    # Generate 600 DPI Figure 13
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#333333", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.5), dpi=600)

    # Panel A: Handcrafted vs ESM-2 + Conv2D + Stacking across CD-HIT 90/70/50/40% (10-Fold CV)
    ax = axes[0]
    cuts = ["90%", "70%", "50%", "40%"]
    cx = np.arange(len(cuts))
    d10 = df17[df17["CV_Folds"] == "10-Fold"]
    d14_10 = df14[df14["CV_Folds"] == "10-Fold"]

    new_au = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PhytoGuardDL ESM-2 + Conv2D + Stacking")]["AUROC"].values[0]) for c in cuts]
    c2_au  = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PyTorch Hybrid Conv2D + ESM-2 (35M)")]["AUROC"].values[0]) for c in cuts]
    old_au = [float(d14_10[(d14_10["CDHIT_Cutoff"]==c) & (d14_10["Model"]=="PhytoGuardDL Conv2D + Tree Stacking")]["AUROC"].values[0]) for c in cuts]

    ax.plot(cx, new_au, "-o", color="#0a3d2e", linewidth=2.6, markersize=7.5, label="ESM-2 + Conv2D + Stacking (New)")
    ax.plot(cx, c2_au,  "-^", color="#6c3483", linewidth=2.1, markersize=6.5, label="PyTorch Hybrid Conv2D + ESM-2")
    ax.plot(cx, old_au, "--s", color="#c8833a", linewidth=2.0, markersize=6.0, label="Handcrafted Conv2D + Stacking (No PLM)")
    for i in range(len(cuts)):
        ax.text(cx[i], new_au[i] + 0.013, f"{new_au[i]:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0a3d2e")
        ax.text(cx[i], old_au[i] - 0.016, f"{old_au[i]:.3f}", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#9c6323")
    ax.set_xticks(cx)
    ax.set_xticklabels([f"CD-HIT {c}" for c in cuts], fontsize=9.2, fontweight="bold")
    ax.set_xlim(-0.35, 3.45)
    ax.set_ylim(0.70, 1.02)
    ax.set_ylabel("10-Fold CV AUROC", fontweight="bold", fontsize=10)
    ax.set_title("A. PLM + Conv2D Breakthrough Across CD-HIT", fontweight="bold", fontsize=11, color="#0a3d2e", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    # Panel B: Balanced Metrics at CD-HIT 90%, 70%, 50%, 40% (10-Fold CV)
    ax = axes[1]
    w = 0.20
    accs = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PhytoGuardDL ESM-2 + Conv2D + Stacking")]["Accuracy"].values[0])/100.0 for c in cuts]
    sens = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PhytoGuardDL ESM-2 + Conv2D + Stacking")]["Sensitivity"].values[0])/100.0 for c in cuts]
    spec = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PhytoGuardDL ESM-2 + Conv2D + Stacking")]["Specificity"].values[0])/100.0 for c in cuts]
    mccs = [float(d10[(d10["CDHIT_Cutoff"]==c) & (d10["Model"]=="PhytoGuardDL ESM-2 + Conv2D + Stacking")]["MCC"].values[0]) for c in cuts]

    ax.bar(cx - 1.5*w, accs, w, label="Accuracy", color="#0a3d2e")
    ax.bar(cx - 0.5*w, sens, w, label="Sensitivity", color="#1a5276")
    ax.bar(cx + 0.5*w, spec, w, label="Specificity", color="#2d9e6b")
    ax.bar(cx + 1.5*w, mccs, w, label="MCC", color="#c8833a")
    for i in range(len(cuts)):
        ax.text(cx[i] - 1.5*w, accs[i] + 0.01, f"{accs[i]*100:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0a3d2e", rotation=90)
        ax.text(cx[i] + 1.5*w, mccs[i] + 0.01, f"{mccs[i]:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#9c6323", rotation=90)
    ax.set_xticks(cx)
    ax.set_xticklabels([f"CD-HIT {c}" for c in cuts], fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score / Proportion (10-Fold CV)", fontweight="bold", fontsize=10)
    ax.set_title("B. Balanced Accuracy, Sens, Spec & MCC", fontweight="bold", fontsize=11, color="#0a3d2e", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    # Panel C: 5-Fold vs 10-Fold CV Model Comparison on CD-HIT 70%
    ax = axes[2]
    models_c = [
        "XGBoost Handcrafted Only (1,156-D)",
        "ESM-2 (35M) Linear Probe (1,440-D)",
        "ExtraTrees (ESM-2 + 1,156-D)",
        "HistGBM (ESM-2 + 1,156-D)",
        "XGBoost (ESM-2 + 1,156-D)",
        "PyTorch Hybrid Conv2D + ESM-2 (35M)",
        "PhytoGuardDL ESM-2 + Conv2D + Stacking",
    ]
    labels_c = ["Handcrafted\nOnly", "ESM-2\nLinear", "Extra\nTrees", "HistGBM", "XGBoost", "Conv2D+\nESM-2", "Full\nStacking"]
    d70_5  = df17[(df17["CDHIT_Cutoff"]=="70%") & (df17["CV_Folds"]=="5-Fold")]
    d70_10 = df17[(df17["CDHIT_Cutoff"]=="70%") & (df17["CV_Folds"]=="10-Fold")]
    v5  = [float(d70_5[d70_5["Model"]==m]["AUROC"].values[0]) for m in models_c]
    v10 = [float(d70_10[d70_10["Model"]==m]["AUROC"].values[0]) for m in models_c]
    xc = np.arange(len(labels_c))
    ax.bar(xc - 0.19, v5,  0.36, label="5-Fold CV", color="#1a5276")
    ax.bar(xc + 0.19, v10, 0.36, label="10-Fold CV", color="#0a3d2e")
    for i, (a5, a10) in enumerate(zip(v5, v10)):
        ax.text(i - 0.19, a5 + 0.004, f"{a5:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1a5276", rotation=90)
        ax.text(i + 0.19, a10 + 0.004, f"{a10:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0a3d2e", rotation=90)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=7.6)
    ax.set_ylim(0.75, 1.02)
    ax.set_ylabel("Cross-Validated AUROC", fontweight="bold", fontsize=10)
    ax.set_title("C. 5-Fold vs. 10-Fold CV (CD-HIT 70%)", fontweight="bold", fontsize=11, color="#0a3d2e", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.3)

    plt.tight_layout(w_pad=2.4)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"Figure_13_ESM2_Conv2D_Stacking_CDHIT_Breakthrough_600DPI.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"\nCompleted Script 17 in {(time.time()-t_start)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
