#!/usr/bin/env python3
"""
server_phytoguarddl.py

PhytoGuardDL — Two-Phase Plant Defense Gene & Immunity Class Predictor
=============================================================================
Phase I : Binary Screening (Defense Response Gene vs Non-Defense, Threshold 0.5591)
Phase II: Multi-Class Functional Mechanism & Localization Engine:
          - 5 Plant Immunity Classes (PRR/RLK, NLR, WRKY TF, PR-Protein, Enzyme/ROS)
          - Subcellular Localization (Apoplast, Plasma Membrane, Nucleus, Cytoplasm)
          - Signal Peptide & Transmembrane Helices
          - Exact Locus Domain Residue Coordinates (e.g. LRR aa 284-751, Kinase aa 650-920)
          - Phytohormone Signaling Association (Salicylic Acid, Jasmonic Acid, Ethylene)
          - Gene Ontology (GO Terms), KEGG Pathways, Pfam Domains, Secondary Structure
"""

import argparse
import datetime
import html
import io
import json
import math
import os
import pickle
import re
import smtplib
import sys
import time
from collections import defaultdict
import numpy as np
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
import uuid

# FastAPI & Uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn

BASE_V2 = Path(__file__).resolve().parent.parent
BASE = BASE_V2

HTML_FILE = BASE_V2 / "webserver/PhytoGuardDL.html"
EMAIL_DIR = BASE_V2 / "webserver/email_results"
CONTACT_DIR = BASE_V2 / "webserver/contact_messages"
JOBS_DIR = BASE_V2 / "webserver/job_store"
SAMPLE_FASTA_FILE = BASE_V2 / "examples/sample_proteins.fasta"
SAMPLE_CDS_FILE = BASE_V2 / "examples/sample_cds_dreb1a.fasta"
CLIENT_PY_FILE = BASE_V2 / "phytoguarddl_client.py"

EMAIL_DIR.mkdir(parents=True, exist_ok=True)
CONTACT_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# Simple in-memory IP rate limiter & resource-protection controls
import threading
_RATE_BUCKETS: Dict[str, List[float]] = defaultdict(list)
_RATE_LOCK = threading.Lock()
_ASYNC_JOB_SEMAPHORE = threading.Semaphore(2)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_JOB_ID_RE = re.compile(r"^pg_job_[a-f0-9]{10,16}$")
_TRUSTED_PROXIES = {
    ip.strip()
    for ip in os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1").split(",")
    if ip.strip()
}


def _clean_header_value(val: str, max_len: int = 240) -> str:
    """Strip CR/LF control characters to prevent SMTP/HTTP header injection (CWE-93)."""
    return re.sub(r"[\r\n\x00]+", " ", str(val or "")).strip()[:max_len]


def _get_client_ip(request: Request) -> str:
    """Extract client IP safely; only trust proxy headers from trusted loopback/proxy hosts (CWE-290)."""
    peer = request.client.host if request.client else "unknown"
    if peer in _TRUSTED_PROXIES:
        x_real = (request.headers.get("x-real-ip") or "").strip()
        if x_real:
            return x_real
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            for hop in reversed(parts):
                if hop not in _TRUSTED_PROXIES:
                    return hop
            if parts:
                return parts[0]
    return peer


def _check_rate_limit(client_ip: str, bucket: str, max_calls: int = 10, window_s: int = 600) -> None:
    now = time.time()
    key = f"{bucket}:{client_ip}"
    with _RATE_LOCK:
        hits = [t for t in _RATE_BUCKETS[key] if now - t < window_s]
        if len(hits) >= max_calls:
            raise HTTPException(429, "Rate limit exceeded. Please wait before submitting again.")
        hits.append(now)
        _RATE_BUCKETS[key] = hits


def _prune_old_jobs(max_age_days: int = 7, max_files: int = 250) -> None:
    cutoff = time.time() - max_age_days * 86400
    try:
        files = sorted(JOBS_DIR.glob("pg_job_*.json"), key=lambda p: p.stat().st_mtime)
        for p in files:
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
        remaining = [p for p in files if p.exists()]
        if len(remaining) > max_files:
            for p in remaining[: len(remaining) - max_files]:
                p.unlink(missing_ok=True)
    except Exception:
        pass


STATS_FILE = BASE_V2 / "webserver/usage_stats.json"
_STATS_LOCK = threading.Lock()


def _save_stats_unlocked(data: Dict[str, Any]) -> None:
    tmp_path = STATS_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(STATS_FILE)


def _load_or_init_stats_unlocked() -> Dict[str, Any]:
    today_key = datetime.datetime.now().strftime("%Y-%m-%d")
    month_key = datetime.datetime.now().strftime("%Y-%m")
    if STATS_FILE.exists():
        try:
            data = json.loads(STATS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("daily_sequences", {})
                data.setdefault("monthly_sequences", {})
                data.setdefault("daily_visitors", {})
                data.setdefault("monthly_visitors", {})
                data.setdefault("total_sequences", 0)
                data.setdefault("total_jobs", 0)
                data.setdefault("total_visitors", 0)
                return data
        except Exception:
            pass
    data = {
        "daily_sequences": {},
        "monthly_sequences": {},
        "daily_visitors": {},
        "monthly_visitors": {},
        "total_sequences": 0,
        "total_jobs": 0,
        "total_visitors": 0,
    }
    try:
        for fp in JOBS_DIR.glob("pg_job_*.json"):
            try:
                jd = json.loads(fp.read_text(encoding="utf-8"))
                if jd.get("status") != "finished":
                    continue
                n_seq = int(jd.get("total") or len(jd.get("results") or []))
                ts_str = str(jd.get("timestamp") or "")
                d_key = ts_str[:10] if len(ts_str) >= 10 else datetime.datetime.fromtimestamp(fp.stat().st_mtime).strftime("%Y-%m-%d")
                m_key = d_key[:7]
                data["total_sequences"] += n_seq
                data["total_jobs"] += 1
                data["daily_sequences"][d_key] = data["daily_sequences"].get(d_key, 0) + n_seq
                data["monthly_sequences"][m_key] = data["monthly_sequences"].get(m_key, 0) + n_seq
            except Exception:
                pass
    except Exception:
        pass
    data["daily_sequences"].setdefault(today_key, 0)
    data["monthly_sequences"].setdefault(month_key, 0)
    try:
        _save_stats_unlocked(data)
    except Exception:
        pass
    return data


def _metrics_snapshot(data: Dict[str, Any]) -> Dict[str, Any]:
    today_key = datetime.datetime.now().strftime("%Y-%m-%d")
    month_key = datetime.datetime.now().strftime("%Y-%m")
    return {
        "date": today_key,
        "month": month_key,
        "sequences_today": int(data.get("daily_sequences", {}).get(today_key, 0)),
        "sequences_this_month": int(data.get("monthly_sequences", {}).get(month_key, 0)),
        "sequences_total": int(data.get("total_sequences", 0)),
        "jobs_total": int(data.get("total_jobs", 0)),
        "visitors_today": int(data.get("daily_visitors", {}).get(today_key, 0)),
        "visitors_this_month": int(data.get("monthly_visitors", {}).get(month_key, 0)),
        "visitors_total": int(data.get("total_visitors", 0)),
    }


def get_usage_metrics() -> Dict[str, Any]:
    with _STATS_LOCK:
        return _metrics_snapshot(_load_or_init_stats_unlocked())


def record_sequence_telemetry(seq_count: int, jobs_inc: int = 1) -> Dict[str, Any]:
    today_key = datetime.datetime.now().strftime("%Y-%m-%d")
    month_key = datetime.datetime.now().strftime("%Y-%m")
    n = max(0, int(seq_count))
    j = max(0, int(jobs_inc))
    with _STATS_LOCK:
        data = _load_or_init_stats_unlocked()
        data["total_sequences"] = int(data.get("total_sequences", 0)) + n
        data["total_jobs"] = int(data.get("total_jobs", 0)) + j
        data["daily_sequences"][today_key] = int(data["daily_sequences"].get(today_key, 0)) + n
        data["monthly_sequences"][month_key] = int(data["monthly_sequences"].get(month_key, 0)) + n
        try:
            _save_stats_unlocked(data)
        except Exception:
            pass
        return _metrics_snapshot(data)


def record_site_visit() -> Dict[str, Any]:
    today_key = datetime.datetime.now().strftime("%Y-%m-%d")
    month_key = datetime.datetime.now().strftime("%Y-%m")
    with _STATS_LOCK:
        data = _load_or_init_stats_unlocked()
        data["total_visitors"] = int(data.get("total_visitors", 0)) + 1
        data["daily_visitors"][today_key] = int(data["daily_visitors"].get(today_key, 0)) + 1
        data["monthly_visitors"][month_key] = int(data["monthly_visitors"].get(month_key, 0)) + 1
        try:
            _save_stats_unlocked(data)
        except Exception:
            pass
        return _metrics_snapshot(data)


# Gmail Credentials (strictly via environment variables; never hardcode secrets)
GMAIL_SENDER = os.getenv("GMAIL_USER", "akmlgi2021@gmail.com")
GMAIL_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587


# Robust Cross-Version Unpickler
class CompatibleUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "_loss":
            import sklearn._loss.loss as loss_mod
            return getattr(loss_mod, name, object)
        return super().find_class(module, name)


def load_compatible_model(model_path):
    with open(model_path, "rb") as f:
        return CompatibleUnpickler(f).load()


def _parse_xgb_base_score(raw_val) -> float:
    if isinstance(raw_val, (int, float)):
        return float(raw_val)
    s = str(raw_val).strip()
    if s.startswith("["):
        parsed = json.loads(s)
        return float(parsed[0]) if isinstance(parsed, list) and parsed else 0.5
    return float(s)


# Load Production 5-Model 496-D Stress & Defense Stacking Ensemble
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(BASE_V2 / "scripts"))
from report_builder import generate_pdf_report_bytes, generate_html_report
from importlib import import_module
_feat496_mod = import_module("04_extract_stress_defense_pfam_channels")
extract_496d_vector = _feat496_mod.extract_496d_vector

prod_model_path = BASE_V2 / "models/phytoguarddl_stress_defense_production_ensemble.pkl"
print(f"Loading Stress & Defense 5-Model 496-D Ensemble from: {prod_model_path}")

MODEL_LOAD_ERROR: Optional[str] = None
try:
    prod_data = load_compatible_model(prod_model_path)
    mlp_model = prod_data["phase1_mlp"]
    scaler = prod_data["phase1_scaler"]
    xgb_model = prod_data["phase1_xgb"]
    _xgb_cfg = json.loads(xgb_model.get_booster().save_config())
    _xgb_bs = _parse_xgb_base_score(_xgb_cfg["learner"]["learner_model_param"]["base_score"])
    xgb_margin_shift = math.log(0.5) if abs(_xgb_bs - 0.5) < 1e-6 else 0.0
    hgb_model = prod_data["phase1_hgb"]
    et_model = prod_data["phase1_et"]
    rf_model = prod_data["phase1_rf"]
    meta_lr_model = prod_data["phase1_meta_lr"]
    p2_axis_model = prod_data["phase2_multiclass_hgb"]
    deploy_threshold = float(prod_data.get("deploy_threshold", 0.3731))
    print(f"  Successfully loaded 5-Model 496-D Stress & Defense Ensemble. Threshold: {deploy_threshold:.4f} (XGB base_score={_xgb_bs:.4f})")
except Exception as e:
    MODEL_LOAD_ERROR = str(e)
    print(f"ERROR: Production ensemble failed to load ({e}). Prediction endpoints will return HTTP 503.")
    mlp_model = scaler = xgb_model = hgb_model = et_model = rf_model = meta_lr_model = p2_axis_model = None
    xgb_margin_shift = 0.0
    deploy_threshold = 0.3731


def _predict_xgb_prob_batch(X_mat):
    if xgb_margin_shift == 0.0:
        return xgb_model.predict_proba(X_mat)[:, 1]
    import xgboost as _xgb
    margins = xgb_model.get_booster().predict(_xgb.DMatrix(X_mat), output_margin=True)
    return 1.0 / (1.0 + np.exp(-(margins + xgb_margin_shift)))


def _predict_xgb_prob(vec2d):
    return float(_predict_xgb_prob_batch(vec2d)[0])

import joblib
from scipy.special import expit as _sp_expit, logit as _sp_logit

# Companion CPU Remote-Homolog Engine (CD-HIT 40% 1,156-D + PCA-RBF-SVM, 9.0 MB)
_AA_LIST = getattr(_feat496_mod, "AA_LIST", "ACDEFGHIKLMNPQRSTVWY")
_AA_TO_IDX = getattr(_feat496_mod, "AA_TO_IDX", {a: i for i, a in enumerate(_AA_LIST)})
_RED7_GROUPS = ["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]
_RED7_MAP = {ch: gi for gi, grp in enumerate(_RED7_GROUPS) for ch in grp}
_CTD_PROPS = [
    ("RKEDQN", "GASTPHY", "CLVIMFW"),
    ("GASTPDC", "NVEQIL", "MHKFRYW"),
    ("LIFWCMVY", "PATGS", "HQRKNED"),
    ("GASDT", "CPNVEQIL", "KMHFRYW"),
    ("KR", "ANCQGHILMFPSTWYV", "DE"),
    ("EALMQKRH", "VIYCWFT", "GNPSD"),
    ("ALFCGIVW", "RKQEND", "MPSTHY"),
]
_CTD_LUT = np.zeros((7, 20), dtype=np.int32)
for _pi, (_g0, _g1, _g2) in enumerate(_CTD_PROPS):
    for _ch in _g0: _CTD_LUT[_pi, _AA_TO_IDX[_ch]] = 0
    for _ch in _g1: _CTD_LUT[_pi, _AA_TO_IDX[_ch]] = 1
    for _ch in _g2: _CTD_LUT[_pi, _AA_TO_IDX[_ch]] = 2

cdhit40_model_path = BASE_V2 / "models/phytoguarddl_cdhit40_deepfeat_1156d.pkl"
cdhit40_bundle = joblib.load(cdhit40_model_path) if cdhit40_model_path.exists() else None
if cdhit40_bundle is not None:
    print(f"  Loaded CD-HIT 40% Remote-Homolog Engine (1,156-D + RBF-SVM). 10-Fold AUROC: {cdhit40_bundle['cv_metrics']['auroc']:.4f}")


def extract_1156d_vector(seq: str, base496: Optional[np.ndarray] = None) -> np.ndarray:
    if base496 is None:
        base496 = extract_496d_vector(seq)
    idxs = np.array([_AA_TO_IDX[c] for c in seq if c in _AA_TO_IDX], dtype=np.int32)
    L = max(1, len(idxs))
    img1 = np.zeros((20, 20), dtype=np.float32)
    img2 = np.zeros((20, 20), dtype=np.float32)
    if L > 2:
        np.add.at(img1, (idxs[:-2], idxs[2:]), 1.0)
        img1 /= float(L - 2)
    if L > 4:
        np.add.at(img2, (idxs[:-4], idxs[4:]), 1.0)
        img2 /= float(L - 4)
    nmb = np.zeros(120, dtype=np.float32)
    norm_scales = cdhit40_bundle["norm_scales"] if cdhit40_bundle is not None else np.zeros((8, 20), dtype=np.float32)
    if L > 16:
        S = norm_scales[:, idxs]
        for lag in range(1, 16):
            nmb[(lag - 1) * 8 : lag * 8] = (S[:, :-lag] * S[:, lag:]).mean(axis=1)
    tpc = np.zeros(343, dtype=np.float32)
    if L >= 3:
        r7 = np.array([_RED7_MAP.get(_AA_LIST[i], 0) for i in idxs], dtype=np.int32)
        codes = r7[:-2] * 49 + r7[1:-1] * 7 + r7[2:]
        tpc = np.bincount(codes, minlength=343).astype(np.float32) / float(L - 2)
    ctd = np.zeros(147, dtype=np.float32)
    off = 0
    for pi in range(7):
        g = _CTD_LUT[pi, idxs]
        for c in range(3):
            ctd[off + c] = float((g == c).sum()) / L
        off += 3
        if L > 1:
            g1, g2 = g[:-1], g[1:]
            denom = float(L - 1)
            ctd[off + 0] = float((((g1 == 0) & (g2 == 1)) | ((g1 == 1) & (g2 == 0))).sum()) / denom
            ctd[off + 1] = float((((g1 == 0) & (g2 == 2)) | ((g1 == 2) & (g2 == 0))).sum()) / denom
            ctd[off + 2] = float((((g1 == 1) & (g2 == 2)) | ((g1 == 2) & (g2 == 1))).sum()) / denom
        off += 3
        for c in range(3):
            pos = np.where(g == c)[0]
            m = len(pos)
            if m > 0:
                q_idx = [0, max(0, int(0.25 * m) - 1), max(0, int(0.50 * m) - 1), max(0, int(0.75 * m) - 1), m - 1]
                for qi, idx_pos in enumerate(q_idx):
                    ctd[off + qi] = float(pos[idx_pos] + 1) / L
            off += 5
    ck_sum = np.concatenate([np.diag(img1), np.diag(img2), img1.sum(axis=1)[:5], img2.sum(axis=1)[:5]]).astype(np.float32)
    return np.concatenate([base496.astype(np.float32), nmb, tpc, ctd, ck_sum]).astype(np.float32)



# --- Optional Internal NVIDIA A100 ESM-2 650M GPU Worker Offload ---
import urllib.request as _urlreq
import urllib.error as _urlerr

GPU_WORKER_URL = os.environ.get("PHYTOGUARD_GPU_URL", "").rstrip("/")
GPU_WORKER_TOKEN = os.environ.get("PHYTOGUARD_GPU_TOKEN", "")
GPU_MAX_BATCH = 50000
_gpu_status_cache = {"ts": 0.0, "data": {"online": False, "engine": "esm2_650m_gpu", "gpu": "offline", "threshold": 0.6000}}

def _get_gpu_worker_status(force: bool = False):
    now = time.time()
    if not force and (now - _gpu_status_cache["ts"]) < 30.0:
        return _gpu_status_cache["data"]
    if not GPU_WORKER_URL or not GPU_WORKER_TOKEN:
        data = {"online": False, "engine": "esm2_650m_gpu", "gpu": "unconfigured", "threshold": 0.6000}
        _gpu_status_cache["ts"] = now
        _gpu_status_cache["data"] = data
        return data
    try:
        req = _urlreq.Request(
            f"{GPU_WORKER_URL}/health",
            headers={"X-PhytoGuard-Token": GPU_WORKER_TOKEN, "Accept": "application/json"},
            method="GET",
        )
        with _urlreq.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = {
            "online": payload.get("status") == "ok",
            "engine": "esm2_650m_gpu",
            "backbone": payload.get("backbone", "esm2_t33_650M_UR50D"),
            "embedding_dim": payload.get("embedding_dim", 5120),
            "gpu": payload.get("gpu", "NVIDIA A100-SXM4-40GB"),
            "vram_used_mb": payload.get("vram_used_mb", 0.0),
            "threshold": float(payload.get("threshold", 0.6000)),
            "cv_metrics": payload.get("cv_metrics", {}),
        }
    except Exception:
        data = {"online": False, "engine": "esm2_650m_gpu", "gpu": "offline (auto-CPU fallback)", "threshold": 0.6000}
    _gpu_status_cache["ts"] = now
    _gpu_status_cache["data"] = data
    return data

def _call_gpu_worker_infer(seq_pairs):
    """Send [(name, seq_clean), ...] to internal A100 ESM-2 650M worker in chunks of 100."""
    if not GPU_WORKER_URL or not GPU_WORKER_TOKEN:
        raise RuntimeError("GPU worker not configured")
    all_ens, all_mlp, all_xgb, all_hgb, all_et, all_rf, all_p2 = [], [], [], [], [], [], []
    gpu_name = "NVIDIA A100-SXM4-40GB"
    gpu_thresh = 0.6000
    total_ms = 0.0
    chunk_sz = 100
    for i in range(0, len(seq_pairs), chunk_sz):
        chunk = seq_pairs[i:i + chunk_sz]
        body = json.dumps({"sequences": [{"name": n, "sequence": s} for n, s in chunk]}).encode("utf-8")
        req = _urlreq.Request(
            f"{GPU_WORKER_URL}/infer",
            data=body,
            headers={"Content-Type": "application/json", "X-PhytoGuard-Token": GPU_WORKER_TOKEN},
            method="POST",
        )
        with _urlreq.urlopen(req, timeout=120.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        all_ens.extend(res["p_ens"])
        all_mlp.extend(res["p_mlp"])
        all_xgb.extend(res["p_xgb"])
        all_hgb.extend(res["p_hgb"])
        all_et.extend(res["p_et"])
        all_rf.extend(res["p_rf"])
        all_p2.extend(res["p2_probs"])
        gpu_name = res.get("gpu", gpu_name)
        gpu_thresh = float(res.get("threshold", gpu_thresh))
        total_ms += float(res.get("elapsed_ms", 0.0))
    return (
        np.array(all_ens, dtype=np.float32),
        np.array(all_mlp, dtype=np.float32),
        np.array(all_xgb, dtype=np.float32),
        np.array(all_hgb, dtype=np.float32),
        np.array(all_et, dtype=np.float32),
        np.array(all_rf, dtype=np.float32),
        np.array(all_p2, dtype=np.float32),
        gpu_thresh,
        gpu_name,
        round(total_ms, 2),
    )


def _score_cdhit40_1156d_batch(X1156: np.ndarray):
    ms = cdhit40_bundle["models"]
    p_xgb = ms["xgb"].predict_proba(X1156)[:, 1]
    p_hgb = ms["hgb"].predict_proba(X1156)[:, 1]
    p_et = ms["et"].predict_proba(X1156)[:, 1]
    p_svm = ms["svm"].predict_proba(X1156)[:, 1]
    meta_X = np.column_stack([p_xgb, p_hgb, p_et, p_svm]).astype(np.float64)
    p_raw = np.clip(cdhit40_bundle["meta_lr"].predict_proba(meta_X)[:, 1], 1e-6, 1.0 - 1e-6)
    shift = float(cdhit40_bundle.get("prior_shift", 0.0))
    p_ens = _sp_expit(_sp_logit(p_raw) + shift)
    return p_ens, p_xgb, p_hgb, p_et, p_svm


# Amino Acid & Physicochemical Constants
MW = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "Q": 146.15, "E": 147.13, "G": 75.03,  "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
    "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
    "Y": -1.3, "V": 4.2,
}
STD_AA = list("ACDEFGHIKLMNPQRSTVWY")
AA_MAP = {"J": "L", "B": "N", "Z": "Q", "O": "K", "U": "C", "X": "A"}
VALID = set("ACDEFGHIKLMNPQRSTVWY")

_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
_REV_COMP = str.maketrans("ATCGN", "TAGCN")


def clean_seq(seq):
    return "".join(AA_MAP.get(c, c) for c in seq.upper() if c in VALID or c in AA_MAP)


def is_dna_sequence(seq):
    raw_alpha = "".join(c for c in seq.upper() if c.isalpha())
    if len(raw_alpha) < 45:
        return False
    distinct_nt = len(set(raw_alpha) & set("ATCGU"))
    if distinct_nt < 3:
        return False
    nt_count = sum(raw_alpha.count(b) for b in "ATCGUN")
    return (nt_count / len(raw_alpha)) >= 0.85


def translate_nucleotide_to_protein(seq):
    """Translate intact CDS (Frame +1) or longest 6-frame ORF (>=30 aa) from DNA/mRNA."""
    nt = "".join(c for c in seq.upper().replace("U", "T") if c in "ATCGN")
    if len(nt) < 90:
        raise ValueError(f"Nucleotide sequence too short ({len(nt)} bp). At least 90 bp coding region (>=30 aa) is required.")

    def _tr(dna_str):
        return "".join(_CODON_TABLE.get(dna_str[i : i + 3], "X") for i in range(0, len(dna_str) - (len(dna_str) % 3), 3))

    # Prefer intact ATG-initiated Frame +1 CDS if free of internal stop codons
    f1 = _tr(nt).rstrip("*")
    if nt.startswith("ATG") and "*" not in f1 and len(f1) >= 30:
        return f1, {"frame": "+1 (Direct CDS)", "nucleotide_bp": len(nt), "orf_start_nt": 1, "orf_end_nt": len(nt), "translated_aa": len(f1)}

    # Scan all 6 reading frames for the longest uninterrupted ORF (preferring ATG-initiated ORFs)
    rev = nt.translate(_REV_COMP)[::-1]
    best_atg = ("", "+1", 1, len(nt))
    best_any = ("", "+1", 1, len(nt))
    for strand_lbl, s_nt in [("+", nt), ("-", rev)]:
        L = len(s_nt)
        for off in range(3):
            aa_full = _tr(s_nt[off:])
            pos = 0
            for seg in aa_full.split("*"):
                atg = seg.find("M")
                if atg != -1 and len(seg) - atg >= 30:
                    cand_m = seg[atg:]
                    if len(cand_m) > len(best_atg[0]):
                        s_idx = off + (pos + atg) * 3 + 1
                        e_idx = min(L, s_idx + len(cand_m) * 3 - 1)
                        best_atg = (cand_m, f"{strand_lbl}{off + 1}", s_idx, e_idx)
                if len(seg) >= 30 and len(seg) > len(best_any[0]):
                    s_idx = off + pos * 3 + 1
                    e_idx = min(L, s_idx + len(seg) * 3 - 1)
                    best_any = (seg, f"{strand_lbl}{off + 1}", s_idx, e_idx)
                pos += len(seg) + 1

    if len(best_atg[0]) >= 30:
        return best_atg[0], {"frame": f"{best_atg[1]} (Longest ATG ORF)", "nucleotide_bp": len(nt), "orf_start_nt": best_atg[2], "orf_end_nt": best_atg[3], "translated_aa": len(best_atg[0])}
    if "*" not in f1 and len(f1) >= 30:
        return f1, {"frame": "+1 (Partial CDS)", "nucleotide_bp": len(nt), "orf_start_nt": 1, "orf_end_nt": len(nt), "translated_aa": len(f1)}
    if len(best_any[0]) >= 30:
        return best_any[0], {"frame": f"{best_any[1]} (Longest Partial ORF)", "nucleotide_bp": len(nt), "orf_start_nt": best_any[2], "orf_end_nt": best_any[3], "translated_aa": len(best_any[0])}
    raise ValueError(f"No valid ORF >= 30 aa found across 6 reading frames in {len(nt)} bp nucleotide sequence.")


def _exact_pi(seq):
    n_k, n_r, n_h = seq.count("K"), seq.count("R"), seq.count("H")
    n_d, n_e, n_c, n_y = seq.count("D"), seq.count("E"), seq.count("C"), seq.count("Y")
    lo, hi = 0.0, 14.0
    for _ in range(18):
        ph = 0.5 * (lo + hi)
        pos = (1.0 / (1.0 + 10.0 ** (ph - 8.6))) + n_k / (1.0 + 10.0 ** (ph - 10.8)) + n_r / (1.0 + 10.0 ** (ph - 12.5)) + n_h / (1.0 + 10.0 ** (ph - 6.5))
        neg = (1.0 / (1.0 + 10.0 ** (3.6 - ph))) + n_d / (1.0 + 10.0 ** (3.9 - ph)) + n_e / (1.0 + 10.0 ** (4.1 - ph)) + n_c / (1.0 + 10.0 ** (8.5 - ph)) + n_y / (1.0 + 10.0 ** (10.1 - ph))
        if pos - neg > 0:
            lo = ph
        else:
            hi = ph
    return round(0.5 * (lo + hi), 2)


def compute_physchem_and_secondary_struct(seq):
    seq = clean_seq(seq)
    n = max(len(seq), 1)
    mw = sum(MW.get(a, 110.0) for a in seq) - 18.02 * (n - 1)
    fwy = sum(seq.count(a) for a in "FWY") / n
    de = sum(seq.count(a) for a in "DE")
    kr_net = sum(seq.count(a) for a in "KR")
    charge = kr_net - de
    gravy = sum(KD.get(a, 0.0) for a in seq) / n

    n_w, n_y, n_c = seq.count("W"), seq.count("Y"), seq.count("C")
    ext_red = n_w * 5500 + n_y * 1490
    ext_ox = ext_red + (n_c // 2) * 125

    u_hyd = sum((KD.get(a, 0.0) + 4.5) / 9.0 for a in seq) / n
    u_chg = abs(charge) / n
    u_bound = 2.785 * u_hyd - 1.151
    disorder_status = "Intrinsically Disordered (IDR)" if u_chg > u_bound else "Ordered / Globular Fold"

    helix_count = sum(seq.count(a) for a in "EALMQKR")
    sheet_count = sum(seq.count(a) for a in "VIYFWT")
    coil_pct = round(100.0 - (helix_count / n) * 100 - (sheet_count / n) * 100, 1)

    return {
        "length": len(seq),
        "mw_kda": round(mw / 1000.0, 2),
        "pi_est": _exact_pi(seq),
        "gravy": round(gravy, 4),
        "charge_ph7": round(charge, 2),
        "aromaticity": round(fwy, 4),
        "ext_coeff_reduced": ext_red,
        "ext_coeff_oxidized": ext_ox,
        "uversky_hydropathy": round(u_hyd, 4),
        "uversky_charge": round(u_chg, 4),
        "disorder_status": disorder_status,
        "secondary_structure": {
            "alpha_helix_pct": round((helix_count / n) * 100, 1),
            "beta_sheet_pct": round((sheet_count / n) * 100, 1),
            "random_coil_pct": max(0.0, coil_pct),
        },
    }


def _detect_tm_helices_kd(seq_clean: str, win: int = 19, cutoff: float = 1.6) -> List[tuple]:
    """Identify non-overlapping putative transmembrane helices (mean KD >= 1.6 over 19 aa, after aa 25)."""
    n = len(seq_clean)
    if n < 25 + win:
        return []
    peaks = []
    i = 25
    while i <= n - win:
        seg = seq_clean[i : i + win]
        mean_kd = sum(KD.get(a, 0.0) for a in seg) / win
        if mean_kd >= cutoff:
            start = i + 1
            end = i + win
            # Extend contiguous peak
            j = i + 1
            while j <= n - win:
                if sum(KD.get(a, 0.0) for a in seq_clean[j : j + win]) / win >= cutoff:
                    end = j + win
                    j += 1
                else:
                    break
            peaks.append((start, end))
            i = end
        else:
            i += 1
    return peaks[:12]


def _detect_signal_peptide_kd(seq_clean: str) -> bool:
    """Putative N-terminal signal peptide proxy: starts with M and has a 15-aa hydrophobic core (KD >= 1.5) in aa 1-30."""
    if not seq_clean.startswith("M") or len(seq_clean) < 25:
        return False
    n30 = seq_clean[:30]
    for i in range(0, len(n30) - 14):
        if sum(KD.get(a, 0.0) for a in n30[i : i + 15]) / 15.0 >= 1.5:
            return True
    return False


def predict_phase2_functional_class(seq):
    """Evidence-based motif, topology, and functional class annotation (curated sequence signatures + KD windows)."""
    seq_clean = clean_seq(seq)

    # 1. Kyte-Doolittle Sliding-Window Signal Peptide & TM Helix Proxies
    has_signal_peptide = _detect_signal_peptide_kd(seq_clean)
    tm_intervals = _detect_tm_helices_kd(seq_clean)
    tm_count = len(tm_intervals)

    # 2. Strict Curated Sequence Motif Scanning (aligned with STRESS_DEFENSE_MOTIFS; zero gene-name or 3-mer regexes)
    raw_locs = []
    for s_tm, e_tm in tm_intervals:
        raw_locs.append(("Putative Transmembrane Helix (KD >= 1.6)", s_tm, e_tm))

    motif_rules = [
        ("Leucine-Rich Repeat (LRR)", r"L[A-Z]{2}L[A-Z]L[A-Z]{2}N[A-Z]L"),
        ("Protein Kinase Catalytic Domain", r"[LIVMFYC][A-Z][HY][A-Z]D[LIVMFY]K[A-Z]{2}N|DFG[A-Z]{2}[SA]|[LIV]G[A-Z]G[A-Z]{2}G[A-Z]V"),
        ("NB-ARC / Walker A-B Domain", r"G[A-Z]{2}G[A-Z]GK[ST]|[LIVMFY]{4}DD[LIVMFYW]|G[LIVM]PL[A-Z]{2}[LIVM]|MHD[LIVMFY][LIVM]"),
        ("TIR Domain Motif", r"[FY]D[A-Z]F[LIVM]S[FY]|G[A-Z]D[A-Z]{2}L[A-Z]{2}W"),
        ("Coiled-Coil EDVID Motif", r"ED[LIVM]{2}D"),
        ("RPW8 Resistance Motif", r"R[A-Z]{2}W[A-Z]{2}[LIVM]{2}[DE]"),
        ("LysM Receptor Motif", r"Y[A-Z]{2}[LIVM]P[A-Z]{2}[ST]G"),
        ("WAK / EGF-Like Motif", r"C[A-Z]{3,5}C[A-Z]{4,6}C[A-Z]{3,5}C"),
        ("Lectin Domain Motif", r"[FYW][A-Z]{2}D[A-Z]G[A-Z]{2}[LIVM]"),
        ("WRKY DNA-Binding Domain", r"WRKYG[QK]K"),
        ("AP2 / DREB Cold-Drought Motif", r"PK[KR]PAGR[KT]KFRETRHP|RG[A-Z]{2}R[A-Z]{2}GKW"),
        ("NAC DNA-Binding Motif", r"WKATG[A-Z]DK"),
        ("bZIP TGA Motif", r"N[A-Z]{2}AA[A-Z]{2}[RK]R"),
        ("PR-1 CAP Motif", r"GHYTQ[LIVM]VW"),
        ("Plant Defensin Cysteine Motif", r"C[A-Z]{3,10}C[A-Z]{3,6}C[A-Z]{3}C[A-Z]{6,10}C"),
        ("Thaumatin-Like (PR-5) Motif", r"G[A-Z]G[A-Z]C[A-Z]TGDC"),
        ("Beta-1,3-Glucanase (PR-2) Motif", r"[LIVM]E[LIVM]GNE"),
        ("Chitinase (PR-3/4) Motif", r"C[A-Z]{4,5}FY[ST][A-Z]{3}[FY][A-Z]{5}C"),
        ("NADPH Oxidase / RBOH Motif", r"G[A-Z]G[A-Z]{2}PF[A-Z]{3}P"),
        ("Class III Peroxidase Heme Motif", r"[DE][LIVM]V[A-Z]L[SA]G[A-Z]HT"),
        ("HSP70 Chaperone Motif", r"[LIVM]DLGTT[NS]S|[LIVMFY][LIVM]VGG[ST]TR"),
        ("HSP20 Alpha-Crystallin Motif", r"[LIVM][A-Z]L[A-Z]GVL[ST][LIVM]"),
        ("HSF DNA-Binding Motif", r"W[A-Z]{2}N[A-Z]{2}SF[LIVM]V"),
        ("Dehydrin / LEA Motif", r"EKKGIM[DE]KIKEKLPG|[DE]EYGNP"),
        ("Aquaporin NPA Motif", r"NPA[LIVM][ST]"),
        ("Na+/H+ Antiporter (NHX/SOS1) Motif", r"FF[LIVM]Y[LIVM]LPP[LIVM]{2}F"),
        ("Superoxide Dismutase (SOD) Motif", r"G[FY]H[LIVM]H[A-Z][FY]GD|DVWEHAYY"),
        ("Catalase Active Motif", r"R[LIVM]FSY[A-Z]DTQ"),
        ("PP2C ABA Core Phosphatase Motif", r"DG[A-Z]G[A-Z]{2}G[A-Z]{2}[AV]"),
    ]
    for dname, pat in motif_rules:
        for m in re.finditer(pat, seq_clean):
            raw_locs.append((dname, m.start() + 1, m.end()))

    domain_summary = []
    if raw_locs:
        by_type = {}
        for dname, start, end in raw_locs:
            by_type.setdefault(dname, []).append((start, end))
        for dname, locs in by_type.items():
            domain_summary.append({
                "domain_name": dname,
                "start_res": min(l[0] for l in locs),
                "end_res": max(l[1] for l in locs),
                "count": len(locs),
            })

    dnames = {d["domain_name"] for d in domain_summary}
    has_lrr = "Leucine-Rich Repeat (LRR)" in dnames
    has_kinase = "Protein Kinase Catalytic Domain" in dnames
    has_nbs = "NB-ARC / Walker A-B Domain" in dnames
    has_tir = "TIR Domain Motif" in dnames
    has_cc = "Coiled-Coil EDVID Motif" in dnames
    has_rpw8 = "RPW8 Resistance Motif" in dnames
    has_lysm = "LysM Receptor Motif" in dnames
    has_wak = "WAK / EGF-Like Motif" in dnames
    has_lectin = "Lectin Domain Motif" in dnames
    has_tf = bool(dnames & {"WRKY DNA-Binding Domain", "AP2 / DREB Cold-Drought Motif", "NAC DNA-Binding Motif", "bZIP TGA Motif", "HSF DNA-Binding Motif"})
    has_pr = bool(dnames & {"PR-1 CAP Motif", "Plant Defensin Cysteine Motif", "Thaumatin-Like (PR-5) Motif", "Beta-1,3-Glucanase (PR-2) Motif", "Chitinase (PR-3/4) Motif"})
    has_ros = bool(dnames & {"NADPH Oxidase / RBOH Motif", "Class III Peroxidase Heme Motif", "Superoxide Dismutase (SOD) Motif", "Catalase Active Motif"})
    has_hsp = bool(dnames & {"HSP70 Chaperone Motif", "HSP20 Alpha-Crystallin Motif"})
    has_transporter = bool(dnames & {"Aquaporin NPA Motif", "Na+/H+ Antiporter (NHX/SOS1) Motif"})

    # Evidence-based Functional Class Resolution
    if has_nbs:
        best_class = "NLR_NBS_LRR"
        if has_tir:
            class_title = "Intracellular TIR-NLR Resistance Protein (TNL)"
        elif has_rpw8:
            class_title = "Intracellular RPW8-NLR Resistance Protein (RNL)"
        elif has_cc:
            class_title = "Intracellular CC-NLR Resistance Protein (CNL)"
        else:
            class_title = "Intracellular NB-ARC / NLR Resistance Protein"
    elif has_kinase and (tm_count >= 1 or has_lrr or has_lysm or has_wak or has_lectin):
        best_class = "PRR_RLK"
        if has_lysm:
            class_title = "LysM Receptor-Like Kinase (LysM-RLK)"
        elif has_wak:
            class_title = "Wall-Associated Receptor Kinase (WAK-RLK)"
        elif has_lectin:
            class_title = "Lectin Receptor-Like Kinase (LecRLK)"
        else:
            class_title = "Surface Receptor-Like Kinase (PRR / RLK)"
    elif has_kinase:
        best_class = "SIGNALING_KINASE"
        class_title = "Intracellular Signaling Protein Kinase (MAPK / CDPK / SnRK)"
    elif has_tf:
        best_class = "STRESS_DEFENSE_TF"
        class_title = "Stress / Defense Transcription Factor (WRKY / AP2-DREB / NAC / bZIP / HSF)"
    elif has_hsp:
        best_class = "CHAPERONE_HSP"
        class_title = "Heat-Shock & Protein-Folding Chaperone (HSP)"
    elif has_transporter:
        best_class = "MEMBRANE_TRANSPORTER"
        class_title = "Osmotic / Ion Homeostasis Membrane Transporter (NHX / Aquaporin)"
    elif has_ros:
        best_class = "ENZYME_ROS"
        class_title = "ROS Signaling & Antioxidant Defense Enzyme (RBOH / Peroxidase / SOD / Catalase)"
    elif has_pr:
        best_class = "PR_PROTEIN"
        class_title = "Pathogenesis-Related (PR) & Antimicrobial Defense Protein"
    elif has_lrr and tm_count >= 1:
        best_class = "PRR_RLP"
        class_title = "Surface Receptor-Like Protein (PRR / RLP)"
    else:
        best_class = "STRESS_DEFENSE_REGULATOR"
        class_title = "Stress & Defense-Associated Regulator (Sequence-Inferred)"

    # Evidence-based Subcellular Localization Proxy
    if best_class == "STRESS_DEFENSE_TF":
        subcell_loc = "Nucleus (Inferred from DNA-Binding Motif)"
        phyto_pathway = "Transcriptional Stress / Defense Reprogramming (SA / JA / ABA)"
    elif best_class in {"PRR_RLK", "PRR_RLP", "MEMBRANE_TRANSPORTER"} or tm_count >= 1:
        subcell_loc = "Plasma Membrane / Endomembrane (Inferred from TM Helix)"
        phyto_pathway = "Surface Sensing / Ion Transport Signaling"
    elif best_class == "PR_PROTEIN" and has_signal_peptide:
        subcell_loc = "Apoplast / Extracellular Secretion (Signal Peptide Proxy)"
        phyto_pathway = "Salicylic Acid (SA) / Systemic Acquired Resistance (SAR)"
    elif best_class == "NLR_NBS_LRR":
        subcell_loc = "Cytoplasm / Nucleus (Intracellular Recognition)"
        phyto_pathway = "Effector-Triggered Immunity (ETI) / Hypersensitive Response (HR)"
    elif best_class == "SIGNALING_KINASE":
        subcell_loc = "Cytoplasm / Nucleus (Intracellular Relay)"
        phyto_pathway = "MAPK / Hormone Signal Transduction Cascade"
    elif has_signal_peptide:
        subcell_loc = "Secretory / Apoplast (Putative Signal Peptide Proxy)"
        phyto_pathway = "Extracellular Stress / Defense Signaling"
    else:
        subcell_loc = "Cytoplasm / Intracellular (No TM or Signal Peptide Detected)"
        phyto_pathway = "Intracellular Stress & Defense Signaling"

    return {
        "phase2_class": best_class,
        "phase2_class_title": class_title,
        "phase2_description": f"Curated motif- and topology-informed functional annotation ({class_title}).",
        "subcellular_localization": subcell_loc,
        "signal_peptide": "Putative N-Terminal Signal Peptide (KD proxy; verify with SignalP 6.0)" if has_signal_peptide else "No N-Terminal Signal Peptide Detected (KD proxy)",
        "tm_helices": f"{tm_count} Putative Transmembrane Helix(es) (19-aa KD >= +1.6)",
        "phytohormone_pathway": phyto_pathway,
        "domain_locations": domain_summary,
        "go_terms": [],
        "kegg_pathways": [],
        "pfam_domains": [],
    }


def _compute_attribution_and_motifs(vec496_2d, full_score):
    motifs_spec = getattr(_feat496_mod, "STRESS_DEFENSE_MOTIFS", [])
    biotic_hits, abiotic_hits = [], []
    v = vec496_2d[0]
    for i, (m_name, _) in enumerate(motifs_spec[:52]):
        val = float(v[420 + i])
        if val > 0.0:
            entry = {"name": m_name, "hits": max(1, int(round(math.expm1(val))))}
            if i < 31:
                biotic_hits.append(entry)
            else:
                abiotic_hits.append(entry)

    blocks = [
        ("Dipeptide Order (400-D)", 20, 420),
        ("Biotic Pfam Channels (31-D)", 420, 451),
        ("Abiotic Pfam Channels (21-D)", 451, 472),
        ("Biophysics & Structure (24-D)", 472, 496),
        ("Amino Acid Comp (20-D)", 0, 20),
    ]
    attribution = []
    if meta_lr_model is not None:
        X_mask = np.repeat(vec496_2d.astype(np.float32), len(blocks), axis=0)
        for idx, (_, lo, hi) in enumerate(blocks):
            X_mask[idx, lo:hi] = 0.0
        p_mlp = mlp_model.predict_proba(scaler.transform(X_mask))[:, 1]
        p_xgb = _predict_xgb_prob_batch(X_mask)
        p_hgb = hgb_model.predict_proba(X_mask)[:, 1]
        p_et = et_model.predict_proba(X_mask)[:, 1]
        p_rf = rf_model.predict_proba(X_mask)[:, 1]
        meta_X = np.column_stack([p_mlp, p_xgb, p_hgb, p_et, p_rf]).astype(np.float32)
        p_ens_m = meta_lr_model.predict_proba(meta_X)[:, 1]
        for idx, (label, _, _) in enumerate(blocks):
            attribution.append({
                "group": label,
                "delta_p": round(float(full_score - p_ens_m[idx]), 4),
                "masked_score": round(float(p_ens_m[idx]), 4),
            })
    return attribution, {"biotic": biotic_hits, "abiotic": abiotic_hits}


def _build_prediction_record(name, seq_clean, ens_score, score_mlp, score_xgb, score_hgb, score_et, score_rf, p2_axis_probs, thresh_override=None, mode="full", attribution=None, active_motifs=None):
    warning = None
    if len(seq_clean) < 100:
        warning = f"Short sequence ({len(seq_clean)} aa) — full-length canonical protein sequences yield optimal accuracy."

    eff_thr = float(thresh_override) if (thresh_override is not None and 0.05 <= float(thresh_override) <= 0.95) else float(deploy_threshold)

    props = compute_physchem_and_secondary_struct(seq_clean)
    axis_names = ["Biotic Defense", "Abiotic Stress", "Dual Crosstalk (Biotic + Abiotic)"]
    pred_axis = axis_names[int(np.argmax(p2_axis_probs))]

    is_positive = ens_score >= eff_thr
    conf_diff = abs(ens_score - eff_thr)
    confidence = "HIGH" if conf_diff > 0.25 else "MEDIUM" if conf_diff > 0.10 else "LOW"

    phase2_annotation = None
    if is_positive and str(mode).lower() != "phase1":
        phase2_annotation = predict_phase2_functional_class(seq_clean)
        phase2_annotation["biological_axis"] = pred_axis
        phase2_annotation["axis_probabilities"] = {
            "Biotic Defense": round(float(p2_axis_probs[0]), 4),
            "Abiotic Stress": round(float(p2_axis_probs[1]), 4),
            "Dual Crosstalk": round(float(p2_axis_probs[2]), 4),
        }
        go_terms = []
        kegg_pathways = []
        pfam_domains = []

        extra_pfam_rules = [
            (r"G[A-Z]{2}G[A-Z]GK[ST]|[LIVMFY]{4}DD[LIVMFYW]", "PF00931: NB-ARC Domain", "Biotic"),
            (r"[FY]D[A-Z]F[LIVM]S[FY]", "PF01582: TIR Domain", "Biotic"),
            (r"ED[LIVM]{2}D", "PF18052: Coiled-Coil (CC) Domain", "Biotic"),
            (r"L[A-Z]{2}L[A-Z]L[A-Z]{2}N[A-Z]L", "PF13855: Leucine-Rich Repeat (LRR)", "Biotic"),
            (r"[LIVMFYC][A-Z][HY][A-Z]D[LIVMFY]K[A-Z]{2}N", "PF00069: Protein Kinase Domain", "Biotic"),
            (r"Y[A-Z]{2}[LIVM]P[A-Z]{2}[ST]G", "PF01476: LysM Receptor Domain", "Biotic"),
            (r"GHYTQ[LIVM]VW", "PF00188: PR-1 CAP Domain", "Biotic"),
            (r"PK[KR]PAGR[KT]KFRETRHP", "PF00847: AP2 / DREB Cold-Drought Domain", "Drought/Cold"),
            (r"RG[A-Z]{2}R[A-Z]{2}GKW", "PF00847: AP2/ERF Domain", "TF"),
            (r"WRKYG[QK]K", "PF03106: WRKY DNA-Binding Domain", "TF"),
            (r"[LIVM]DLGTT[NS]S", "PF00012: HSP70 Chaperone Domain", "Heat"),
            (r"[LIVM][A-Z]L[A-Z]GVL[ST][LIVM]", "PF00011: HSP20 Alpha-Crystallin", "Heat"),
            (r"W[A-Z]{2}N[A-Z]{2}SF[LIVM]V", "PF00447: HSF DNA-Binding Domain", "Heat"),
            (r"EKKGIM[DE]KIKEKLPG", "PF00257: Dehydrin / LEA Domain", "Drought/Cold"),
            (r"NPA[LIVM][ST]", "PF00230: Major Intrinsic Protein (Aquaporin)", "Drought/Cold"),
            (r"FF[LIVM]Y[LIVM]LPP[LIVM]{2}F", "PF00999: Na+/H+ Exchanger (NHX/SOS1)", "Salinity"),
            (r"G[FY]H[LIVM]H[A-Z][FY]GD", "PF00080: Cu/Zn Superoxide Dismutase", "Oxidative"),
            (r"DVWEHAYY", "PF02777: Mn/Fe Superoxide Dismutase", "Oxidative"),
            (r"R[LIVM]FSY[A-Z]DTQ", "PF00199: Catalase Active Domain", "Oxidative"),
            (r"DG[A-Z]G[A-Z]{2}G[A-Z]{2}[AV]", "PF00481: PP2C ABA Core Phosphatase", "Drought/Cold"),
            (r"^MCGG[AV]I", "PF00847: ERF-VII Hypoxia N-Degron", "Hypoxia"),
            (r"G[A-Z]G[A-Z]{2}PF[A-Z]{3}P", "PF08414: RBOH NADPH Oxidase", "Oxidative"),
        ]
        hit_tags = set()
        for pat, pf_label, tag in extra_pfam_rules:
            if re.search(pat, seq_clean):
                if pf_label not in pfam_domains:
                    pfam_domains.append(pf_label)
                hit_tags.add(tag)

        if "Biotic" in pred_axis or "Crosstalk" in pred_axis:
            go_terms.extend([
                "GO:0006952 (defense response)",
                "GO:0009607 (response to biotic stimulus)",
                "GO:0045087 (innate immune response)",
            ])
            kegg_pathways.extend([
                "map04626: Plant-pathogen interaction",
                "map04016: MAPK signaling pathway - plant",
                "map04075: Plant hormone signal transduction",
            ])
        if "Abiotic" in pred_axis or "Crosstalk" in pred_axis:
            go_terms.append("GO:0009628 (response to abiotic stimulus)")
            if "map04075: Plant hormone signal transduction" not in kegg_pathways:
                kegg_pathways.append("map04075: Plant hormone signal transduction")
            if "map04016: MAPK signaling pathway - plant" not in kegg_pathways:
                kegg_pathways.append("map04016: MAPK signaling pathway - plant")
            if "Drought/Cold" in hit_tags:
                go_terms.extend(["GO:0009414 (response to water deprivation)", "GO:0009409 (response to cold)", "GO:0009737 (response to abscisic acid)"])
                phase2_annotation["phase2_class"] = f"{pred_axis}: Drought / Cold / Osmotic Regulator (DREB/LEA/Aquaporin)"
                phase2_annotation["phytohormone_pathway"] = "Abscisic Acid (ABA) & Osmotic Signaling"
                phase2_annotation["recommended_assay"] = "Dehydration / PEG-6000 osmotic / 4C cold-tolerance phenotyping & ABA stomatal assay"
            elif "Heat" in hit_tags:
                go_terms.extend(["GO:0009408 (response to heat)", "GO:0006457 (protein folding)", "GO:0051082 (unfolded protein binding)"])
                kegg_pathways.append("map04141: Protein processing in endoplasmic reticulum")
                phase2_annotation["phase2_class"] = f"{pred_axis}: Heat & Thermotolerance Chaperone (HSP/HSF)"
                phase2_annotation["phytohormone_pathway"] = "Heat Shock Response & Abscisic Acid (ABA)"
                phase2_annotation["recommended_assay"] = "Basal & acquired thermotolerance assay (37C-45C) & HSF/HSP chaperone expression qRT-PCR"
            elif "Salinity" in hit_tags or "Oxidative" in hit_tags or "Hypoxia" in hit_tags:
                go_terms.extend(["GO:0009651 (response to salt stress)", "GO:0006979 (response to oxidative stress)"])
                if "Hypoxia" in hit_tags:
                    go_terms.append("GO:0001666 (response to hypoxia)")
                phase2_annotation["phase2_class"] = f"{pred_axis}: Salinity / ROS / Hypoxia Tolerance Factor"
                phase2_annotation["phytohormone_pathway"] = "ABA / Ethylene / ROS Homeostasis"
                phase2_annotation["recommended_assay"] = "NaCl ion-homeostasis (Na+/K+ ratio) or H2O2 / DAB ROS-scavenging assay"
            else:
                go_terms.extend(["GO:0006970 (response to osmotic stress)", "GO:0009737 (response to abscisic acid)"])
                phase2_annotation["phase2_class"] = f"{pred_axis} — {phase2_annotation['phase2_class_title']}"
                phase2_annotation["recommended_assay"] = "Multi-stress phenotyping (drought, salinity, heat) & ATTED-II/STRING co-expression prioritization"
        else:
            phase2_annotation["phase2_class"] = f"{pred_axis} — {phase2_annotation['phase2_class_title']}"
            phase2_annotation["recommended_assay"] = "Pathogen challenge (Pst DC3000 / B. cinerea), PAMP-triggered ROS burst, or transient Nicotiana HR assay"

        if "TF" in hit_tags:
            go_terms.append("GO:0003700 (DNA-binding transcription factor activity)")
            go_terms.append("GO:0005634 (nucleus)")

        phase2_annotation["go_terms"] = list(dict.fromkeys(go_terms))
        phase2_annotation["kegg_pathways"] = list(dict.fromkeys(kegg_pathways))
        phase2_annotation["pfam_domains"] = list(dict.fromkeys(pfam_domains))

    is_phase1_only = (str(mode).lower() == "phase1")
    if is_phase1_only:
        pred_label = "STRESS / DEFENSE GENE (PHASE I)" if is_positive else "BASAL / NON-STRESS-DEFENSE"
    else:
        pred_label = f"{pred_axis.upper()} GENE" if is_positive else "BASAL / NON-STRESS-DEFENSE"

    win = 19 if len(seq_clean) >= 35 else max(5, len(seq_clean) // 3)
    half_w = win // 2
    step = max(1, (len(seq_clean) - win) // 85)
    hydropathy_profile = []
    charge_profile = []
    for pos in range(0, max(1, len(seq_clean) - win + 1), step):
        seg = seq_clean[pos : pos + win]
        val = sum(KD.get(c, 0.0) for c in seg) / max(1, len(seg))
        chg = (seg.count("K") + seg.count("R") - seg.count("D") - seg.count("E")) / max(1, len(seg))
        hydropathy_profile.append({"pos": pos + half_w + 1, "val": round(val, 3)})
        charge_profile.append({"pos": pos + half_w + 1, "val": round(chg, 3)})

    aa_composition = {aa: round((seq_clean.count(aa) / max(1, len(seq_clean))) * 100.0, 2) for aa in STD_AA}

    L_aa = max(1, len(seq_clean))
    aliph_idx = round((seq_clean.count("A") + 2.9 * seq_clean.count("V") + 3.9 * (seq_clean.count("I") + seq_clean.count("L"))) * 100.0 / L_aa, 1)
    cys_pct = round(seq_clean.count("C") * 100.0 / L_aa, 2)
    props["aliphatic_index"] = aliph_idx
    props["cys_pct"] = cys_pct

    base_scores = [float(score_mlp), float(score_xgb), float(score_hgb), float(score_et), float(score_rf)]
    consensus_votes = sum(1 for s in base_scores if s >= eff_thr)
    model_mean = float(np.mean(base_scores))
    model_sd = float(np.std(base_scores, ddof=1))
    se = model_sd / math.sqrt(5.0)
    p_clip = min(0.9999, max(0.0001, float(ens_score)))
    llr_bits = math.log2((p_clip / (1.0 - p_clip)) / 0.5)
    ap = np.asarray(p2_axis_probs, dtype=float)
    ap = ap / max(1e-12, float(ap.sum()))
    axis_entropy = -sum(float(p) * math.log2(float(p)) for p in ap if p > 1e-12) / math.log2(3.0)

    stats = {
        "consensus_votes": consensus_votes,
        "total_models": 5,
        "model_mean": round(model_mean, 4),
        "model_sd": round(model_sd, 4),
        "ci95_low": round(max(0.0, model_mean - 1.96 * se), 4),
        "ci95_high": round(min(1.0, model_mean + 1.96 * se), 4),
        "margin": round(float(ens_score - eff_thr), 4),
        "llr_bits": round(llr_bits, 2),
        "axis_entropy": None if is_phase1_only else round(axis_entropy, 3),
    }

    return {
        "name": name,
        "length": len(seq_clean),
        "sequence": seq_clean,
        "prediction": pred_label,
        "biological_axis": ("Phase I Binary Screen" if is_phase1_only else pred_axis) if is_positive else "Basal Control",
        "confidence": confidence,
        "ensemble_score": round(float(ens_score), 4),
        "extratrees_score": round(float(score_et), 4),
        "mlp_score": round(float(score_mlp), 4),
        "xgboost_score": round(float(score_xgb), 4),
        "hgb_score": round(float(score_hgb), 4),
        "rf_score": round(float(score_rf), 4),
        "threshold": round(eff_thr, 4),
        "mode": mode,
        "warning": warning,
        "stats": stats,
        "properties": props,
        "aa_composition": aa_composition,
        "hydropathy_profile": hydropathy_profile,
        "charge_profile": charge_profile,
        "feature_attribution": attribution or [],
        "active_motifs": active_motifs or {"biotic": [], "abiotic": []},
        "phase2": phase2_annotation,
    }


def _score_496d_single(vec496):
    s_mlp = float(mlp_model.predict_proba(scaler.transform(vec496))[0, 1])
    s_xgb = _predict_xgb_prob(vec496)
    s_hgb = float(hgb_model.predict_proba(vec496)[0, 1])
    s_et = float(et_model.predict_proba(vec496)[0, 1])
    s_rf = float(rf_model.predict_proba(vec496)[0, 1])
    bv = np.array([[s_mlp, s_xgb, s_hgb, s_et, s_rf]], dtype=np.float32)
    return float(meta_lr_model.predict_proba(bv)[0, 1])


def predict_sequence(seq, name="query", threshold=None, mode="full", input_type="auto", engine="fast_496d"):
    _t0_single = time.time()
    if meta_lr_model is None:
        raise HTTPException(503, f"Production model unavailable: {MODEL_LOAD_ERROR or 'not loaded'}")

    trans_info = None
    if is_dna_sequence(seq):
        if input_type == "protein":
            raise ValueError(
                f"Sequence '{name}' appears to be a nucleotide sequence (DNA / CDS / RNA) under strict protein-only mode. "
                f"Switch input mode to Auto/CDS to translate longest ORF automatically."
            )
        seq, trans_info = translate_nucleotide_to_protein(seq)

    seq_clean = clean_seq(seq)
    if len(seq_clean) < 30:
        raise ValueError(f"Sequence too short ({len(seq_clean)} aa). Minimum required protein length is 30 aa.")

    vec496 = extract_496d_vector(seq_clean).reshape(1, -1)
    req_eng = str(engine or "fast_496d").lower()
    gpu_node_used = None
    gpu_elapsed_ms = None
    gpu_fallback = False

    if req_eng == "esm2_650m_gpu":
        try:
            p_ens, p_mlp, p_xgb, p_hgb, p_et, p_rf, p2_arr, gpu_thresh, gpu_node_used, gpu_elapsed_ms = _call_gpu_worker_infer([(name, seq_clean)])
            eff_engine = "esm2_650m_gpu"
            eff_thresh = threshold if threshold is not None else gpu_thresh
            ens_score = float(p_ens[0])
            score_mlp, score_xgb, score_hgb, score_et, score_rf = float(p_mlp[0]), float(p_xgb[0]), float(p_hgb[0]), float(p_et[0]), float(p_rf[0])
            p2_axis_probs = p2_arr[0]
        except Exception:
            gpu_fallback = True
            eff_engine = "fast_496d"
            eff_thresh = threshold
            score_mlp = float(mlp_model.predict_proba(scaler.transform(vec496))[0, 1])
            score_xgb = _predict_xgb_prob(vec496)
            score_hgb = float(hgb_model.predict_proba(vec496)[0, 1])
            score_et = float(et_model.predict_proba(vec496)[0, 1])
            score_rf = float(rf_model.predict_proba(vec496)[0, 1])
            base_vec = np.array([[score_mlp, score_xgb, score_hgb, score_et, score_rf]], dtype=np.float32)
            ens_score = float(meta_lr_model.predict_proba(base_vec)[0, 1])
            p2_axis_probs = p2_axis_model.predict_proba(vec496)[0]
    elif req_eng == "cdhit40_1156d" and cdhit40_bundle is not None:
        eff_engine = "cdhit40_1156d"
        eff_thresh = threshold if threshold is not None else 0.6000
        X1156 = extract_1156d_vector(seq_clean, base496=vec496[0]).reshape(1, -1)
        p_ens, p_xgb, p_hgb, p_et, p_svm = _score_cdhit40_1156d_batch(X1156)
        ens_score = float(p_ens[0])
        score_xgb, score_hgb, score_et = float(p_xgb[0]), float(p_hgb[0]), float(p_et[0])
        score_mlp = float(p_svm[0])
        score_rf = score_et
        p2_axis_probs = p2_axis_model.predict_proba(vec496)[0]
    else:
        eff_engine = "fast_496d"
        eff_thresh = threshold
        score_mlp = float(mlp_model.predict_proba(scaler.transform(vec496))[0, 1])
        score_xgb = _predict_xgb_prob(vec496)
        score_hgb = float(hgb_model.predict_proba(vec496)[0, 1])
        score_et = float(et_model.predict_proba(vec496)[0, 1])
        score_rf = float(rf_model.predict_proba(vec496)[0, 1])
        base_vec = np.array([[score_mlp, score_xgb, score_hgb, score_et, score_rf]], dtype=np.float32)
        ens_score = float(meta_lr_model.predict_proba(base_vec)[0, 1])
        p2_axis_probs = p2_axis_model.predict_proba(vec496)[0]

    att_base = ens_score if eff_engine == "fast_496d" else _score_496d_single(vec496)
    attribution, active_motifs = _compute_attribution_and_motifs(vec496, att_base)
    rec = _build_prediction_record(name, seq_clean, ens_score, score_mlp, score_xgb, score_hgb, score_et, score_rf, p2_axis_probs, thresh_override=eff_thresh, mode=mode, attribution=attribution, active_motifs=active_motifs)
    rec["engine"] = eff_engine
    if eff_engine != "fast_496d":
        rec["attribution_basis"] = f"Auxiliary 496-D biological channel ablation (ΔP relative to 496-D baseline P={att_base:.4f})"
    if gpu_node_used:
        rec["gpu_node"] = f"{gpu_node_used} (ESM-2 650M · 5,120-D · Bayes 1:2)"
        rec["gpu_elapsed_ms"] = gpu_elapsed_ms
    if gpu_fallback:
        rec["gpu_fallback"] = True
        fb_msg = "NVIDIA A100 GPU worker is temporarily unavailable; automatically executed on the Fast 496-D CPU engine."
        rec["warning"] = f"{rec['warning']} | {fb_msg}" if rec.get("warning") else fb_msg
    rec["input_molecule"] = "Nucleotide (CDS/mRNA Auto-Translated)" if trans_info else "Protein"
    if trans_info:
        rec["translation_info"] = trans_info
    rec["elapsed_ms"] = round((time.time() - _t0_single) * 1000.0, 2)
    rec["completed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return rec


def predict_sequence_batch(records, threshold=None, mode="full", input_type="auto", progress_cb=None, engine="fast_496d"):
    """Vectorized batch inference for fast multi-FASTA and 50,000-sequence whole-proteome screening."""
    if meta_lr_model is None:
        raise HTTPException(503, f"Production model unavailable: {MODEL_LOAD_ERROR or 'not loaded'}")
    results = [None] * len(records)
    errors = []
    valid_indices, valid_names, valid_seqs, valid_trans = [], [], [], []

    for idx, (name, raw_seq) in enumerate(records):
        s_raw = re.sub(r"\s+", "", raw_seq)
        if not s_raw:
            results[idx] = {"name": name, "error": "Empty sequence.", "prediction": "INVALID INPUT"}
            continue
        t_info = None
        if is_dna_sequence(s_raw):
            if input_type == "protein":
                err = f"Sequence '{name}' appears to be nucleotide under strict protein-only mode."
                errors.append(err)
                results[idx] = {"name": name, "error": err, "prediction": "INVALID INPUT"}
                continue
            try:
                s_raw, t_info = translate_nucleotide_to_protein(s_raw)
            except ValueError as ve:
                errors.append(str(ve))
                results[idx] = {"name": name, "error": str(ve), "prediction": "INVALID INPUT"}
                continue
        seq_clean = clean_seq(s_raw)
        if len(seq_clean) < 30:
            err = f"Sequence too short ({len(seq_clean)} aa). Minimum required protein length is 30 aa."
            errors.append(err)
            results[idx] = {"name": name, "error": err, "prediction": "INVALID INPUT"}
            continue
        valid_indices.append(idx)
        valid_names.append(name)
        valid_seqs.append(seq_clean)
        valid_trans.append(t_info)

    if valid_seqs:
        chunk_size = 200 if str(engine or "").lower() == "esm2_650m_gpu" else 1000
        for start in range(0, len(valid_seqs), chunk_size):
            end = min(len(valid_seqs), start + chunk_size)
            req_eng = str(engine or "fast_496d").lower()
            gpu_node_blk = None
            gpu_fb_blk = False
            gpu_limit_blk = (req_eng == "esm2_650m_gpu" and len(valid_seqs) > GPU_MAX_BATCH)
            X_blk = np.vstack([extract_496d_vector(s) for s in valid_seqs[start:end]]).astype(np.float32)
            if req_eng == "esm2_650m_gpu" and len(valid_seqs) <= GPU_MAX_BATCH:
                try:
                    pairs_blk = list(zip(valid_names[start:end], valid_seqs[start:end]))
                    p_ens, p_mlp, p_xgb, p_hgb, p_et, p_rf, p2_probs, gpu_thresh, gpu_node_blk, _ = _call_gpu_worker_infer(pairs_blk)
                    eff_engine = "esm2_650m_gpu"
                    eff_thresh = threshold if threshold is not None else gpu_thresh
                except Exception:
                    gpu_fb_blk = True
                    eff_engine = "fast_496d"
                    eff_thresh = threshold
                    p_mlp = mlp_model.predict_proba(scaler.transform(X_blk))[:, 1]
                    p_xgb = _predict_xgb_prob_batch(X_blk)
                    p_hgb = hgb_model.predict_proba(X_blk)[:, 1]
                    p_et = et_model.predict_proba(X_blk)[:, 1]
                    p_rf = rf_model.predict_proba(X_blk)[:, 1]
                    meta_X = np.column_stack([p_mlp, p_xgb, p_hgb, p_et, p_rf]).astype(np.float32)
                    p_ens = meta_lr_model.predict_proba(meta_X)[:, 1]
                    p2_probs = p2_axis_model.predict_proba(X_blk)
            elif req_eng == "cdhit40_1156d" and cdhit40_bundle is not None:
                eff_engine = "cdhit40_1156d"
                eff_thresh = threshold if threshold is not None else 0.6000
                X1156_blk = np.vstack([extract_1156d_vector(valid_seqs[start + k], base496=X_blk[k]) for k in range(end - start)]).astype(np.float32)
                p_ens, p_xgb, p_hgb, p_et, p_svm = _score_cdhit40_1156d_batch(X1156_blk)
                p_mlp = p_svm
                p_rf = p_et
                p2_probs = p2_axis_model.predict_proba(X_blk)
            elif meta_lr_model is not None:
                eff_engine = "fast_496d"
                eff_thresh = threshold
                p_mlp = mlp_model.predict_proba(scaler.transform(X_blk))[:, 1]
                p_xgb = _predict_xgb_prob_batch(X_blk)
                p_hgb = hgb_model.predict_proba(X_blk)[:, 1]
                p_et = et_model.predict_proba(X_blk)[:, 1]
                p_rf = rf_model.predict_proba(X_blk)[:, 1]
                meta_X = np.column_stack([p_mlp, p_xgb, p_hgb, p_et, p_rf]).astype(np.float32)
                p_ens = meta_lr_model.predict_proba(meta_X)[:, 1]
                p2_probs = p2_axis_model.predict_proba(X_blk)
            else:
                m_len = end - start
                p_ens = p_mlp = p_xgb = p_hgb = p_et = p_rf = np.full(m_len, 0.5)
                p2_probs = np.tile([0.34, 0.33, 0.33], (m_len, 1))

            for k in range(end - start):
                orig_idx = valid_indices[start + k]
                att_k, mot_k = (None, None)
                if len(valid_seqs) <= 15:
                    att_base_k = float(p_ens[k]) if eff_engine == "fast_496d" else _score_496d_single(X_blk[k : k + 1])
                    att_k, mot_k = _compute_attribution_and_motifs(X_blk[k : k + 1], att_base_k)
                rec_k = _build_prediction_record(
                    valid_names[start + k], valid_seqs[start + k],
                    float(p_ens[k]), float(p_mlp[k]), float(p_xgb[k]),
                    float(p_hgb[k]), float(p_et[k]), float(p_rf[k]), p2_probs[k],
                    thresh_override=eff_thresh, mode=mode,
                    attribution=att_k, active_motifs=mot_k,
                )
                rec_k["engine"] = eff_engine
                if eff_engine != "fast_496d":
                    rec_k["attribution_basis"] = "Auxiliary 496-D biological channel ablation"
                if gpu_node_blk:
                    rec_k["gpu_node"] = f"{gpu_node_blk} (ESM-2 650M · 5,120-D · Bayes 1:2)"
                if gpu_fb_blk:
                    rec_k["gpu_fallback"] = True
                    fb_msg = "NVIDIA A100 GPU worker unavailable; automatically executed on Fast 496-D CPU engine."
                    rec_k["warning"] = f"{rec_k['warning']} | {fb_msg}" if rec_k.get("warning") else fb_msg
                elif gpu_limit_blk:
                    rec_k["gpu_fallback"] = True
                    lim_msg = f"Batch ({len(valid_seqs):,} seqs) exceeds {GPU_MAX_BATCH:,}-sequence GPU limit; executed on Fast 496-D CPU engine."
                    rec_k["warning"] = f"{rec_k['warning']} | {lim_msg}" if rec_k.get("warning") else lim_msg
                tr_k = valid_trans[start + k]
                rec_k["input_molecule"] = "Nucleotide (CDS/mRNA Auto-Translated)" if tr_k else "Protein"
                if tr_k:
                    rec_k["translation_info"] = tr_k
                results[orig_idx] = rec_k
            if progress_cb:
                progress_cb(end, len(valid_seqs))

    results = [r for r in results if r is not None]
    return results, errors


# FastAPI Application
app = FastAPI(
    title="PhytoGuardDL REST API",
    description="Open-access REST API for two-phase plant biotic defense, abiotic stress, and dual crosstalk gene discovery (Fast 496-D CPU, Remote-Homolog CD-HIT 40% 1,156-D CPU, and Live NVIDIA A100 ESM-2 650M GPU).",
    version="1.0",
    docs_url=None,
    redoc_url=None,
    openapi_tags=[
        {"name": "Prediction", "description": "Single-sequence, multi-FASTA cohort, async job status, and accession resolution endpoints."},
        {"name": "Reports & Downloads", "description": "Publication-ready Vector PDF/HTML report generation, Python CLI client, and sample FASTA downloads."},
        {"name": "Server & Support", "description": "Health checks, server metadata, and user support endpoints."},
    ],
)


@app.get("/docs", include_in_schema=False)
def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="PhytoGuardDL · REST API Documentation",
        swagger_favicon_url="/favicon.ico",
    )


@app.get("/redoc", include_in_schema=False)
def custom_redoc_html():
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title="PhytoGuardDL · REST API Reference",
        redoc_favicon_url="/favicon.ico",
    )

_CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "https://phytoguarddl.cdfd.org.in,http://127.0.0.1:8000,http://localhost:8000",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

_MAX_BATCH_BYTES = 25 * 1024 * 1024  # 25 MB for whole-proteome FASTA batch
_MAX_DEFAULT_POST_BYTES = 2 * 1024 * 1024  # 2 MB for single/contact/report POSTs


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    if request.method == "POST":
        cl = request.headers.get("content-length")
        if cl and cl.isdigit():
            limit = _MAX_BATCH_BYTES if request.url.path in ("/api/batch", "/batch") else _MAX_DEFAULT_POST_BYTES
            if int(cl) > limit:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request payload too large (limit {limit // (1024 * 1024)} MB)."},
                )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.headers.get("x-forwarded-proto", "").lower() == "https" or request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    if request.url.path not in ("/docs", "/redoc"):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' https://alphafold.ebi.ac.uk; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'self'",
        )
    return response


class PredictRequest(BaseModel):
    sequence: str
    name: Optional[str] = "query"
    email: Optional[str] = ""
    threshold: Optional[float] = None
    mode: Optional[str] = "full"
    input_type: Optional[str] = "auto"
    engine: Optional[str] = "fast_496d"


class BatchRequest(BaseModel):
    fasta: str
    email: Optional[str] = ""
    threshold: Optional[float] = None
    mode: Optional[str] = "full"
    input_type: Optional[str] = "auto"
    engine: Optional[str] = "fast_496d"
    async_mode: Optional[bool] = False


class FetchAccessionsRequest(BaseModel):
    accessions: List[str]


class SendResultsRequest(BaseModel):
    email: str
    job_id: Optional[str] = None
    results: Optional[List[Dict[str, Any]]] = None
    sequences: Optional[Dict[str, str]] = {}


class ContactRequest(BaseModel):
    first_name: str
    last_name: Optional[str] = ""
    email: str
    institution: Optional[str] = ""
    affiliation: Optional[str] = ""
    subject: str
    message: str


def parse_fasta_text(text):
    records, header, parts = [], None, []
    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header:
                records.append((header, "".join(parts)))
            header = line[1:].split()[0] or f"Query_{len(records)+1}"
            parts = []
        elif line:
            parts.append(line)
    if header:
        records.append((header, "".join(parts)))
    elif parts:
        records.append(("Query_1", "".join(parts)))
    return records


def send_smtp_email(to_email, subject, html_body, attachment_path=None):
    try:
        clean_to = _clean_header_value(to_email, 254)
        clean_subj = _clean_header_value(subject, 240)
        if not _EMAIL_RE.match(clean_to):
            print(f"  ⚠️ Refused invalid recipient email: {clean_to!r}")
            return False
        msg = MIMEMultipart("alternative")
        msg["From"] = f"PhytoGuardDL Portal <{GMAIL_SENDER}>"
        msg["To"] = clean_to
        msg["Subject"] = clean_subj

        msg.attach(MIMEText(html_body, "html"))

        if attachment_path and Path(attachment_path).exists():
            with open(attachment_path, "rb") as f:
                part = MIMEApplication(f.read(), Name=Path(attachment_path).name)
                part['Content-Disposition'] = f'attachment; filename="{Path(attachment_path).name}"'
                msg.attach(part)

        try:
            server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15)
            server.login(GMAIL_SENDER, GMAIL_PASSWORD)
            server.send_message(msg)
            server.quit()
            print(f"  ✓ Email successfully sent to {to_email} via Gmail SMTP (SSL Port 465)")
            return True
        except Exception as e_ssl:
            print(f"  ⚠️ SSL Port 465 failed ({e_ssl}), falling back to TLS Port 587...")
            server = smtplib.SMTP("smtp.gmail.com", 587, timeout=15)
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(GMAIL_SENDER, GMAIL_PASSWORD)
            server.send_message(msg)
            server.quit()
            print(f"  ✓ Email successfully sent to {to_email} via Gmail SMTP (TLS Port 587)")
            return True
    except Exception as e:
        print(f"  ❌ Gmail SMTP send error to {to_email}: {e}")
        return False


@app.get("/health", tags=["Server & Support"], summary="Server health & benchmark status")
def health():
    if meta_lr_model is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "error": f"Production ensemble failed to load: {MODEL_LOAD_ERROR}",
            },
        )
    return {
        "status": "online",
        "version": "1.0",
        "live_server_engine": "PhytoGuardDL Tri-Engine (Fast 496-D CPU + CD-HIT 40% 1,156-D CPU + Live A100 ESM-2 650M GPU)",
        "esm2_gpu_benchmark": "Live A100 ESM-2 650M (Bayes 1:2, t=0.60; Strict CD-HIT 40% 5-Fold AUROC 0.8757 / AUPRC 0.9120; Unseen 2024-2026 Clean-HK AUROC 0.9876, <70% 0.9813, <40% 0.9524)",
        "threshold": round(deploy_threshold, 4),
        "heldout_auroc": 0.9708,
        "heldout_auprc": 0.9587,
        "heldout_ece": 0.0056,
        "stratified_5fold_auroc": 0.9610,
        "stratified_5fold_accuracy": 0.9239,
        "stratified_5fold_mcc": 0.8268,
        "cdhit40_hybrid_auroc": 0.8740,
        "loso_13species_mean_auroc": 0.7990,
        "groupkfold_orthogroup_auroc": 0.6597,
        "groupkfold_phase2_axis_accuracy": 0.4866,
        "groupkfold_phase2_axis_f1": 0.4362,
        "qrtpcr_150_zero_at_loso_accuracy": 0.8600,
        "qrtpcr_150_in_distribution_accuracy": 0.9933,
        "max_batch_sequences": 50000,
        "async_queue_threshold": 1000,
        "cds_auto_translation": True,
        "gpu_worker": _get_gpu_worker_status(),
        **get_usage_metrics(),
    }


@app.get("/api/metrics", tags=["Server & Support"], summary="Live server sequence & visitor telemetry")
def metrics_endpoint():
    return get_usage_metrics()


@app.post("/api/metrics/visit", tags=["Server & Support"], summary="Record anonymous cookie-free site visit")
def metrics_visit_endpoint(request: Request):
    _check_rate_limit(_get_client_ip(request), "site_visit", max_calls=30, window_s=600)
    return record_site_visit()


LOGO_FILE = BASE_V2 / "webserver/cdfd-logo.png"
CDFD_JPEG = BASE_V2 / "webserver/cdfd.jpeg"

@app.get("/cdfd-logo.png", include_in_schema=False)
def serve_logo():
    if LOGO_FILE.exists():
        return FileResponse(str(LOGO_FILE), media_type="image/png")
    raise HTTPException(404, "Logo file not found")

@app.get("/cdfd.jpeg", include_in_schema=False)
def serve_cdfd_jpeg():
    if CDFD_JPEG.exists():
        return FileResponse(str(CDFD_JPEG), media_type="image/jpeg")
    raise HTTPException(404, "cdfd.jpeg not found")

@app.get("/examples/sample_proteins.fasta", include_in_schema=False)
def serve_sample_fasta_direct():
    if SAMPLE_FASTA_FILE.exists():
        return FileResponse(
            str(SAMPLE_FASTA_FILE),
            media_type="text/plain; charset=utf-8",
            filename="sample_proteins.fasta",
        )
    raise HTTPException(404, "sample_proteins.fasta not found")


@app.get("/examples/sample_cds_dreb1a.fasta", include_in_schema=False)
@app.get("/download/sample-cds", tags=["Reports & Downloads"], summary="Download curated DREB1A coding DNA (CDS) sample FASTA")
def serve_sample_cds_direct():
    if SAMPLE_CDS_FILE.exists():
        return FileResponse(
            str(SAMPLE_CDS_FILE),
            media_type="text/plain; charset=utf-8",
            filename="sample_cds_dreb1a.fasta",
        )
    raise HTTPException(404, "sample_cds_dreb1a.fasta not found")


@app.get("/phytoguarddl_client.py", include_in_schema=False)
def serve_python_client_direct():
    if CLIENT_PY_FILE.exists():
        return FileResponse(
            str(CLIENT_PY_FILE),
            media_type="text/x-python; charset=utf-8",
            filename="phytoguarddl_client.py",
        )
    raise HTTPException(404, "phytoguarddl_client.py not found")


@app.get("/robots.txt", include_in_schema=False)
def serve_robots_txt():
    body = (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        "Disallow: /job/\n"
        "Sitemap: https://phytoguarddl.cdfd.org.in/sitemap.xml\n"
    )
    return Response(content=body, media_type="text/plain; charset=utf-8")


@app.get("/sitemap.xml", include_in_schema=False)
def serve_sitemap_xml():
    urls = ["/", "/prediction", "/methods", "/validation", "/guide", "/standalone", "/contact"]
    items = "\n".join(
        f"  <url><loc>https://phytoguarddl.cdfd.org.in{u}</loc><changefreq>monthly</changefreq></url>"
        for u in urls
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{items}\n"
        "</urlset>\n"
    )
    return Response(content=xml, media_type="application/xml; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect width="24" height="24" rx="6" fill="#881337"/><path d="M5.5 18.5C5.5 11.2 10.2 5.2 18.5 4.8C18.2 13.0 13.0 18.5 5.5 18.5Z" fill="rgba(255,255,255,0.18)" stroke="#fff" stroke-width="1.7" stroke-linejoin="round"/><path d="M5.5 18.5L14.5 9.5M10.2 13.8L9.6 9.8M12.3 11.7L16.0 12.2" stroke="#fff" stroke-width="1.4" stroke-linecap="round"/><circle cx="14.7" cy="9.3" r="1.4" fill="#fff"/><circle cx="9.6" cy="9.6" r="1.2" fill="#fff"/><circle cx="16.2" cy="12.2" r="1.2" fill="#fff"/></svg>'
    return Response(content=svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/prediction", response_class=HTMLResponse, include_in_schema=False)
@app.get("/compare", response_class=HTMLResponse, include_in_schema=False)
@app.get("/methods", response_class=HTMLResponse, include_in_schema=False)
@app.get("/overview", response_class=HTMLResponse, include_in_schema=False)
@app.get("/validation", response_class=HTMLResponse, include_in_schema=False)
@app.get("/standalone", response_class=HTMLResponse, include_in_schema=False)
@app.get("/guide", response_class=HTMLResponse, include_in_schema=False)
@app.get("/contact", response_class=HTMLResponse, include_in_schema=False)
def serve_portal():
    if HTML_FILE.exists():
        return HTMLResponse(
            content=HTML_FILE.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    return "<h1>PhytoGuardDL Server Online</h1><p>Visit <a href='/docs'>/docs</a> for OpenAPI Documentation.</p>"


@app.get("/download/sample-fasta", tags=["Reports & Downloads"], summary="Download curated 5-gene sample FASTA")
def download_sample_fasta():
    if SAMPLE_FASTA_FILE.exists():
        return FileResponse(
            str(SAMPLE_FASTA_FILE),
            media_type="text/plain",
            headers={"Content-Disposition": "attachment; filename=PhytoGuardDL_sample_5genes.fasta"},
        )
    raise HTTPException(404, "Sample FASTA file not found")


@app.post("/api/predict", tags=["Prediction"], summary="Predict a single protein or CDS sequence")
@app.post("/predict", include_in_schema=False)
def predict_endpoint(req: PredictRequest, request: Request, background_tasks: BackgroundTasks):
    client_ip = _get_client_ip(request)
    _check_rate_limit(client_ip, "predict", max_calls=60, window_s=60)
    seq = re.sub(r"\s+", "", req.sequence)
    if not seq:
        raise HTTPException(400, "Empty sequence provided.")
    email_val = _clean_header_value(req.email, 254) if req.email and req.email.strip() else ""
    if email_val:
        if not _EMAIL_RE.match(email_val):
            raise HTTPException(400, "Please provide a valid email address.")
        _check_rate_limit(client_ip, "email_dispatch", max_calls=5, window_s=600)
    try:
        res = predict_sequence(
            seq,
            req.name or "query",
            threshold=req.threshold,
            mode=req.mode or "full",
            input_type=req.input_type or "auto",
            engine=req.engine or "fast_496d",
        )
        record_sequence_telemetry(1, 1)
        if email_val:
            background_tasks.add_task(send_results_email_task, email_val, [res])
        return res
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        print(f"  ❌ Prediction error: {e}")
        raise HTTPException(500, "Internal prediction error while processing sequence.")


def _atomic_write_json(path: Path, obj: Dict[str, Any]):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
        f.flush()
    os.replace(tmp, path)


def _finalize_batch_job_payload(job_id: str, results: List[Dict[str, Any]], elapsed_s: float):
    defense_count = sum(
        1 for r in results
        if r.get("prediction")
        and "NON-" not in str(r.get("prediction")).upper()
        and "BASAL" not in str(r.get("prediction")).upper()
        and "INVALID" not in str(r.get("prediction")).upper()
        and "ERROR" not in str(r.get("prediction")).upper()
    )
    eff_eng = results[0].get("engine", "fast_496d") if results else "fast_496d"
    gpu_nd = results[0].get("gpu_node") if results else None
    seq_s = round(len(results) / max(elapsed_s, 0.001), 1)
    return {
        "job_id": job_id,
        "status": "finished",
        "engine": eff_eng,
        "gpu_node": gpu_nd,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed_s, 3),
        "throughput_seq_s": seq_s,
        "total": len(results),
        "processed": len(results),
        "defense": defense_count,
        "non_defense": len(results) - defense_count,
        "results": results,
    }


def _run_async_batch_job(job_id: str, records, threshold, mode, input_type, email, engine="fast_496d"):
    t0 = time.time()
    job_file = JOBS_DIR / f"{job_id}.json"

    def _on_progress(done_n, tot_n):
        try:
            _atomic_write_json(job_file, {
                "job_id": job_id, "status": "running", "engine": engine,
                "processed": done_n, "total": tot_n,
                "elapsed_seconds": round(time.time() - t0, 2),
            })
        except Exception:
            pass

    try:
        with _ASYNC_JOB_SEMAPHORE:
            results, _ = predict_sequence_batch(records, threshold=threshold, mode=mode, input_type=input_type, progress_cb=_on_progress, engine=engine)
            job_data = _finalize_batch_job_payload(job_id, results, time.time() - t0)
    except Exception as exc:
        print(f"  ❌ Async batch job {job_id} failed: {exc}")
        job_data = {"job_id": job_id, "status": "failed", "error": "Batch screening failed due to an internal processing error.", "total": len(records), "processed": 0, "results": []}
    _atomic_write_json(job_file, job_data)
    if job_data.get("status") == "finished":
        record_sequence_telemetry(job_data.get("total", 0), 1)
    if email and job_data.get("status") == "finished":
        send_results_email_task(email, job_data.get("results", []))


@app.post("/api/batch", tags=["Prediction"], summary="Batch FASTA screening (up to 50,000 sequences)")
@app.post("/batch", include_in_schema=False)
def batch_predict_endpoint(req: BatchRequest, request: Request, background_tasks: BackgroundTasks):
    client_ip = _get_client_ip(request)
    _check_rate_limit(client_ip, "batch", max_calls=15, window_s=600)
    if meta_lr_model is None:
        raise HTTPException(503, "Production model is currently unavailable.")
    _prune_old_jobs(max_age_days=7, max_files=250)
    records = parse_fasta_text(req.fasta)
    if not records:
        raise HTTPException(400, "No valid FASTA records found in input.")
    if len(records) > 50000:
        raise HTTPException(400, "Maximum batch size exceeded (50,000 max).")

    job_id = f"pg_job_{uuid.uuid4().hex[:16]}"
    job_file = JOBS_DIR / f"{job_id}.json"
    in_type = req.input_type or "auto"
    mode_val = req.mode or "full"
    email_val = _clean_header_value(req.email, 254) if req.email and req.email.strip() else ""
    if email_val:
        if not _EMAIL_RE.match(email_val):
            raise HTTPException(400, "Please provide a valid email address.")
        _check_rate_limit(client_ip, "email_dispatch", max_calls=5, window_s=600)

    if bool(req.async_mode) or len(records) > 1000:
        _atomic_write_json(job_file, {"job_id": job_id, "status": "running", "engine": req.engine or "fast_496d", "processed": 0, "total": len(records), "elapsed_seconds": 0.0})
        background_tasks.add_task(_run_async_batch_job, job_id, records, req.threshold, mode_val, in_type, email_val, req.engine or "fast_496d")
        return {
            "job_id": job_id,
            "status": "running",
            "processed": 0,
            "total": len(records),
            "poll_url": f"/api/job/{job_id}",
            "bookmark_url": f"/?job={job_id}",
        }

    t0 = time.time()
    results, errors = predict_sequence_batch(records, threshold=req.threshold, mode=mode_val, input_type=in_type, engine=req.engine or "fast_496d")
    if len(errors) == len(records) and len(records) > 0:
        raise HTTPException(400, errors[0])

    job_data = _finalize_batch_job_payload(job_id, results, time.time() - t0)
    _atomic_write_json(job_file, job_data)
    record_sequence_telemetry(job_data.get("total", 0), 1)

    if email_val:
        background_tasks.add_task(send_results_email_task, email_val, results)

    return {
        "job_id": job_id,
        "status": "finished",
        "elapsed_seconds": job_data["elapsed_seconds"],
        "results": results,
        "total": len(results),
        "defense": job_data["defense"],
        "non_defense": job_data["non_defense"],
        "bookmark_url": f"/?job={job_id}",
    }


def send_results_email_task(email: str, results: List[Dict[str, Any]]):
    if not email or "@" not in email:
        return
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_email = re.sub(r"[^\w@.-]", "_", email)
        out_csv = EMAIL_DIR / f"results_{clean_email}_{timestamp}.csv"

        def _is_pos(r):
            p = str(r.get("prediction") or "").upper()
            return bool(p) and ("NON-" not in p) and ("BASAL" not in p)

        def _is_tier1(r):
            sc = float(r.get("ensemble_score") or 0.0)
            thr = float(r.get("threshold") or deploy_threshold)
            if sc < 0.85 or not _is_pos(r):
                return False
            mscores = [
                float(r.get("mlp_score") or 0.0),
                float(r.get("xgboost_score") or 0.0),
                float(r.get("hgb_score") if r.get("hgb_score") is not None else (r.get("xgboost_score") or 0.0)),
                float((r.get("extratrees_score") if r.get("extratrees_score") is not None else r.get("esm2_score")) or 0.0),
                float(r.get("rf_score") or 0.0),
            ]
            return all(v >= thr for v in mscores)

        export_cols = [
            "name", "length", "prediction", "biological_axis", "tier1_breeding_priority",
            "confidence", "ensemble_score", "threshold",
            "mlp_score", "xgboost_score", "hgb_score", "extratrees_score", "rf_score",
            "prob_biotic_defense", "prob_abiotic_stress", "prob_dual_crosstalk",
            "phase2_functional_class", "subcellular_localization", "signal_peptide", "tm_helices",
            "phytohormone_pathway", "locus_domain_coordinates", "go_terms", "kegg_pathways",
            "pfam_domains", "recommended_validation_assay",
            "mw_kda", "theoretical_pi", "gravy", "charge_ph7", "aliphatic_index", "aromaticity", "cys_pct",
        ]

        with open(out_csv, "w", encoding="utf-8") as f:
            f.write(",".join(export_cols) + "\n")
            for r in results:
                if "ensemble_score" not in r:
                    continue
                p2 = r.get("phase2") or {}
                axp = p2.get("axis_probabilities") or {}
                props = r.get("properties") or {}
                doms = "; ".join(f"{d.get('domain_name')}({d.get('start_res')}-{d.get('end_res')})" for d in (p2.get("domain_locations") or []))
                vals = [
                    r.get("name") or "query",
                    r.get("length") or 0,
                    r.get("prediction") or "N/A",
                    r.get("biological_axis") or p2.get("biological_axis") or "Basal Control",
                    "Tier-1 (5/5)" if _is_tier1(r) else "Standard",
                    r.get("confidence") or "N/A",
                    f"{float(r.get('ensemble_score') or 0.0):.4f}",
                    f"{float(r.get('threshold') or deploy_threshold):.4f}",
                    f"{float(r.get('mlp_score') or 0.0):.4f}",
                    f"{float(r.get('xgboost_score') or 0.0):.4f}",
                    f"{float(r.get('hgb_score') if r.get('hgb_score') is not None else (r.get('xgboost_score') or 0.0)):.4f}",
                    f"{float((r.get('extratrees_score') if r.get('extratrees_score') is not None else r.get('esm2_score')) or 0.0):.4f}",
                    f"{float(r.get('rf_score') or 0.0):.4f}",
                    f"{float(axp.get('Biotic Defense') or 0.0):.4f}",
                    f"{float(axp.get('Abiotic Stress') or 0.0):.4f}",
                    f"{float(axp.get('Dual Crosstalk') or 0.0):.4f}",
                    p2.get("phase2_class") or "Basal / Housekeeping",
                    p2.get("subcellular_localization") or "N/A",
                    p2.get("signal_peptide") or "None",
                    p2.get("tm_helices") or "0 TM",
                    p2.get("phytohormone_pathway") or "N/A",
                    doms or "None",
                    "; ".join(p2.get("go_terms") or []) or "None",
                    "; ".join(p2.get("kegg_pathways") or []) or "None",
                    "; ".join(p2.get("pfam_domains") or []) or "None",
                    p2.get("recommended_assay") or "N/A",
                    props.get("mw_kda", "N/A"),
                    props.get("pi_est", "N/A"),
                    props.get("gravy", "N/A"),
                    props.get("charge_ph7", "N/A"),
                    props.get("aliphatic_index", "N/A"),
                    props.get("aromaticity", "N/A"),
                    props.get("cys_pct", "N/A"),
                ]
                esc = ['"' + str(v).replace('"', '""') + '"' for v in vals]
                f.write(",".join(esc) + "\n")

        total = len(results)
        pos_count = sum(1 for r in results if _is_pos(r))
        tier1_count = sum(1 for r in results if _is_tier1(r))
        basal_count = total - pos_count

        rows_html = ""
        for r in results[:20]:
            pos = _is_pos(r)
            t1 = _is_tier1(r)
            p2 = r.get("phase2") or {}
            ax = r.get("biological_axis") or p2.get("biological_axis") or ("Stress/Defense" if pos else "Basal Control")
            if not pos:
                badge_style = "background:#f1f5f9;color:#475569;"
            elif "Crosstalk" in ax:
                badge_style = "background:#f3e8ff;color:#6b21a8;"
            elif "Abiotic" in ax:
                badge_style = "background:#e0f2fe;color:#075985;"
            else:
                badge_style = "background:#d4edda;color:#155724;"
            score_val = float(r.get("ensemble_score") or 0.0)
            p2_cls = p2.get("phase2_class", "Basal / Housekeeping") if pos else "Basal Control"
            loc = p2.get("subcellular_localization", "—") if pos else "—"
            t1_tag = '<span style="background:#fef3c7;color:#92400e;border:1px solid #f59e0b;padding:2px 6px;border-radius:10px;font-size:10px;font-weight:700;">TIER-1</span>' if t1 else "—"
            rows_html += f"""
            <tr>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;"><strong>{html.escape(str(r.get('name', '')))}</strong></td>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;">{int(r.get('length') or 0)} aa</td>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;font-family:monospace;font-weight:700;">{score_val:.4f}</td>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;"><span style="{badge_style}padding:3px 8px;border-radius:12px;font-weight:600;font-size:11px;">{html.escape(str(ax))}</span></td>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;font-size:12px;">{html.escape(str(p2_cls))}<br/><span style="color:#64748b;font-size:11px;">{html.escape(str(loc))}</span></td>
              <td style="padding:8px 10px;border:1px solid #ddd8cf;text-align:center;">{t1_tag}</td>
            </tr>"""

        html_email = f"""
        <!DOCTYPE html>
        <html>
        <head><meta charset="utf-8"/></head>
        <body style="font-family:'DM Sans',Segoe UI,Arial,sans-serif;background-color:#fafaf7;color:#1c1b18;margin:0;padding:20px;">
        <div style="max-width:720px;margin:0 auto;background:#ffffff;border:1px solid #ddd8cf;border-radius:12px;overflow:hidden;">
          <div style="background:#0a3d2e;color:#ffffff;padding:24px 32px;text-align:center;">
            <h1 style="font-size:21px;margin:0;font-weight:700;">PhytoGuardDL Phase I &amp; Phase II Prediction Results</h1>
            <p style="color:#a7f3d0;font-size:13px;margin:5px 0 0 0;">Laboratory of Genome Informatics · BRIC-CDFD, Hyderabad, India</p>
          </div>
          <div style="padding:28px 32px;line-height:1.68;">
            <p>Dear Researcher,</p>
            <p>Your unified plant biotic defense, abiotic stress, and dual crosstalk analysis on <strong>PhytoGuardDL</strong> is complete. Phase I ensemble scores and Phase II functional annotations are summarized below:</p>

            <table style="width:100%;margin:18px 0;border-collapse:separate;border-spacing:8px;">
              <tr>
                <td style="background:#f2ede4;border:1px solid #ddd8cf;border-radius:8px;padding:12px;text-align:center;width:25%;">
                  <div style="font-size:20px;font-weight:700;color:#0a3d2e;">{total}</div>
                  <div style="font-size:11px;color:#5c5852;text-transform:uppercase;">Total Analyzed</div>
                </td>
                <td style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;padding:12px;text-align:center;width:25%;">
                  <div style="font-size:20px;font-weight:700;color:#0F6E56;">{pos_count}</div>
                  <div style="font-size:11px;color:#166534;text-transform:uppercase;">Stress &amp; Defense</div>
                </td>
                <td style="background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:12px;text-align:center;width:25%;">
                  <div style="font-size:20px;font-weight:700;color:#b45309;">{tier1_count}</div>
                  <div style="font-size:11px;color:#92400e;text-transform:uppercase;">Tier-1 (5/5)</div>
                </td>
                <td style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;text-align:center;width:25%;">
                  <div style="font-size:20px;font-weight:700;color:#64748b;">{basal_count}</div>
                  <div style="font-size:11px;color:#475569;text-transform:uppercase;">Basal / Control</div>
                </td>
              </tr>
            </table>

            <p><strong>Phase I &amp; Phase II Functional Decoding Summary:</strong></p>
            <table style="width:100%;border-collapse:collapse;margin-top:12px;font-size:12px;">
              <thead>
                <tr style="background:#e8f5ee;color:#0a3d2e;">
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:left;">Sequence</th>
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:left;">Length</th>
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:left;">Score</th>
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:left;">Biological Axis</th>
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:left;">Phase II Class &amp; Localization</th>
                  <th style="padding:8px 10px;border:1px solid #ddd8cf;text-align:center;">Priority</th>
                </tr>
              </thead>
              <tbody>
                {rows_html}
              </tbody>
            </table>
            {'<p style="font-size:12px;color:#7a7570;margin-top:8px;"><em>Showing top 20 of ' + str(total) + ' sequences. The complete 33-column dataset is attached in CSV format.</em></p>' if total > 20 else ''}

            <p style="margin-top:18px;font-size:13px;color:#4a4740;">The attached 33-column CSV contains all Phase I base-model probabilities, Tier-1 (5/5) priority flags, Phase II 3-axis probabilities, functional class, subcellular localization, signal peptide/TM topology, hormone pathways, locus domain coordinates, verified Pfam/GO/KEGG annotations, recommended validation assays, and 8 biophysical descriptors.</p>
          </div>
          <div style="background:#f2ede4;border-top:1px solid #ddd8cf;padding:16px 32px;font-size:12px;color:#7a7570;text-align:center;">
            <p style="margin:0;"><strong>PhytoGuardDL Web Server</strong> &copy; 2026 BRIC-CDFD · MIT License<br/>Laboratory of Genome Informatics, Inner Ring Road, Uppal, Hyderabad – 500039, Telangana, India<br/>Contact: <a href="mailto:akmlgi2021@gmail.com" style="color:#1a6b4a;">akmlgi2021@gmail.com</a></p>
          </div>
        </div>
        </body>
        </html>
        """

        subject = f"PhytoGuardDL Results: {pos_count}/{total} Stress & Defense Genes ({tier1_count} Tier-1 Priority)"
        send_smtp_email(email, subject, html_email, out_csv)
    except Exception as err:
        print(f"  Background email dispatch error for {email}: {err}")


@app.post("/api/send-results", tags=["Server & Support"], summary="Email CSV report for a completed job")
def send_results_endpoint(req: SendResultsRequest, request: Request, background_tasks: BackgroundTasks):
    client_ip = _get_client_ip(request)
    _check_rate_limit(client_ip, "send_results", max_calls=5, window_s=600)
    email = _clean_header_value(req.email, 254)
    if not _EMAIL_RE.match(email):
        raise HTTPException(400, "Please provide a valid email address.")
    if not req.job_id or not _JOB_ID_RE.match(req.job_id):
        raise HTTPException(400, "A valid server-generated job_id is required to email results (prevents open SMTP relay).")
    job_file = JOBS_DIR / f"{req.job_id}.json"
    if not job_file.exists():
        raise HTTPException(404, f"Job '{req.job_id}' not found or expired.")
    with open(job_file, "r", encoding="utf-8") as jf:
        job_data = json.load(jf)
    results = job_data.get("results") or []
    if not results:
        raise HTTPException(400, "No prediction results available for this job.")
    background_tasks.add_task(send_results_email_task, email, results)
    return {
        "status": "success",
        "message": f"Email processing queued for {email}.",
        "email_sent": True,
    }


@app.post("/api/contact", tags=["Server & Support"], summary="Submit a user inquiry to LGI, BRIC-CDFD")
def contact_endpoint(req: ContactRequest, request: Request, background_tasks: BackgroundTasks):
    client_ip = _get_client_ip(request)
    _check_rate_limit(client_ip, "contact", max_calls=5, window_s=600)
    email = _clean_header_value(req.email, 254)
    if not _EMAIL_RE.match(email):
        raise HTTPException(400, "Please provide a valid email address.")
    first_name = _clean_header_value(req.first_name, 80)
    last_name = _clean_header_value(req.last_name, 80)
    institution = _clean_header_value(req.institution or req.affiliation or "", 160)
    subject = _clean_header_value(req.subject or "PhytoGuardDL Inquiry", 200) or "PhytoGuardDL Inquiry"
    message = (req.message or "").strip()[:5000]
    if not first_name or not message:
        raise HTTPException(400, "First name and message are required.")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_email = re.sub(r"[^\w@.-]", "_", email)
    out_file = CONTACT_DIR / f"message_{timestamp}_{clean_email}.json"

    record = {
        "first_name": first_name,
        "last_name": last_name,
        "email": email,
        "institution": institution,
        "subject": subject,
        "message": message,
        "timestamp": timestamp,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    ef, el, em, ei, es, emsg = map(html.escape, (first_name, last_name, email, institution or "N/A", subject, message))
    admin_html = f"""
    <!DOCTYPE html>
    <html>
    <body style="font-family:sans-serif;padding:20px;line-height:1.6;">
      <h2 style="color:#881337;">PhytoGuardDL Web Inquiry</h2>
      <p><strong>From:</strong> {ef} {el} (&lt;<a href="mailto:{em}">{em}</a>&gt;)</p>
      <p><strong>Institution:</strong> {ei}</p>
      <p><strong>Subject:</strong> {es}</p>
      <hr style="border:none;border-top:1px solid #ccc;"/>
      <p><strong>Message:</strong></p>
      <div style="background:#faf8f8;padding:16px;border-left:4px solid #881337;border-radius:6px;white-space:pre-wrap;">{emsg}</div>
    </body>
    </html>
    """
    user_receipt_html = f"""
    <!DOCTYPE html>
    <html>
    <body style="font-family:sans-serif;padding:20px;line-height:1.6;color:#1c1b18;">
      <div style="max-width:600px;margin:0 auto;background:#fff;border:1px solid #e8dadc;border-radius:10px;padding:24px;">
        <h2 style="color:#881337;margin-top:0;">Thank you for contacting PhytoGuardDL</h2>
        <p>Dear {ef},</p>
        <p>We have received your message regarding <strong>&ldquo;{es}&rdquo;</strong>. A team member from the Laboratory of Genome Informatics (BRIC-CDFD) will review your query and get back to you shortly.</p>
        <hr style="border:none;border-top:1px solid #eee;margin:20px 0;"/>
        <p style="font-size:12px;color:#64748b;">Laboratory of Genome Informatics · BRIC-CDFD, Inner Ring Road, Uppal, Hyderabad – 500039, Telangana, India<br/>Email: <a href="mailto:{html.escape(GMAIL_SENDER)}" style="color:#881337;">{html.escape(GMAIL_SENDER)}</a></p>
      </div>
    </body>
    </html>
    """
    if GMAIL_PASSWORD:
        background_tasks.add_task(send_smtp_email, GMAIL_SENDER, f"PhytoGuardDL Contact: {subject} ({first_name} {last_name})", admin_html)
        background_tasks.add_task(send_smtp_email, email, f"PhytoGuardDL Inquiry Received: {subject}", user_receipt_html)

    return {"status": "success", "message": f"Inquiry submitted successfully. Confirmation sent to {email}." if GMAIL_PASSWORD else "Inquiry submitted successfully.", "email_enabled": bool(GMAIL_PASSWORD)}


@app.get("/api/job/{job_id}", tags=["Prediction"], summary="Retrieve status or results of a batch job")
def get_job_endpoint(job_id: str):
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(400, "Invalid job_id format.")
    job_file = (JOBS_DIR / f"{job_id}.json").resolve()
    if job_file.parent != JOBS_DIR.resolve() or not job_file.exists():
        raise HTTPException(404, f"Job '{job_id}' not found or expired.")
    try:
        with open(job_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"job_id": job_id, "status": "running", "processed": 0, "total": 0}
    data.setdefault("status", "finished")
    return data


_CURATED_BENCHMARK_FASTAS = {
    "FLS2": ("FLS2_AT5G46330_Biotic_PRR_RLK", "MKLLSKTFLILTLTFFFFGIALAKQSFEPEIEALKSFKNGISNDPLGVLSDWTIIGSLRHCNWTGITCDSTGHVVSVSLLEKQLEGVLSPAIANLTYLQVLDLTSNSFTGKIPAEIGKLTELNQLILYLNYFSGSIPSGIWELKNIFYLDLRNNLLSGDVPEEICKTSSLVLIGFDYNNLTGKIPECLGDLVHLQMFVAAGNHLTGSIPVSIGTLANLTDLDLSGNQLTGKIPRDFGNLLNLQSLVLTENLLEGDIPAEIGNCSSLVQLELYDNQLTGKIPAELGNLVQLQALRIYKNKLTSSIPSSLFRLTQLTHLGLSENHLVGPISEEIGFLESLEVLTLHSNNFTGEFPQSITNLRNLTVLTVGFNNISGELPADLGLLTNLRNLSAHDNLLTGPIPSSISNCTGLKLLDLSHNQMTGEIPRGFGRMNLTFISIGRNHFTGEIPDDIFNCSNLETLSVADNNLTGTLKPLIGKLQKLRILQVSYNSLTGPIPREIGNLKDLNILYLHSNGFTGRIPREMSNLTLLQGLRMYSNDLEGPIPEEMFDMKLLSVLDLSNNKFSGQIPALFSKLESLTYLSLQGNKFNGSIPASLKSLSLLNTFDISDNLLTGTIPGELLASLKNMQLYLNFSNNLLTGTIPKELGKLEMVQEIDLSNNLFSGSIPRSLQACKNVFTLDFSQNNLSGHIPDEVFQGMDMIISLNLSRNSFSGEIPQSFGNMTHLVSLDLSSNNLTGEIPESLANLSTLKHLKLASNNLKGHVPESGVFKNINASDLMGNTDLCGSKKPLKPCTIKQKSSHFSKRTRVILIILGSAAALLLVLLLVLILTCCKKKEKKIENSSESSLPDLDSALKLKRFEPKELEQATDSFNSANIIGSSSLSTVYKGQLEDGTVIAVKVLNLKEFSAESDKWFYTEAKTLSQLKHRNLVKILGFAWESGKTKALVLPFMENGNLEDTIHGSAAPIGSLLEKIDLCVHIASGIDYLHSGYGFPIVHCDLKPANILLDSDRVAHVSDFGTARILGFREDGSTTASTSAFEGTIGYLAPEFAYMRKVTTKADVFSFGIIMMELMTKQRPTSLNDEDSQDMTLRQLVEKSIGNGRKGMVRVLDMELGDSIVSLKQEEAIEDFLKLCLFCTSSRPEDRPDMNEILTHLMKLRGKANSFREDRNEDREV"),
    "DREB1A": ("DREB1A_AT4G25480_Abiotic_ColdDrought_TF", "MNSFSAFSEMFGSDYESSVSSGGDYIPTLASSCPKKPAGRKKFRETRHPIYRGVRRRNSGKWVCEVREPNKKTRIWLGTFQTAEMAARAHDVAALALRGRSACLNFADSAWRLRIPESTCAKDIQKAAAEAALAFQDEMCDATTDHGFDMEETLVEAIYTAEQSENAFYMHDEAMFEMPSLLANMAEGMLLPLPSVQWNHNHEVDGDDDDVSLWSY"),
    "MPK6": ("MPK6_AT2G43790_Dual_Crosstalk_MAPK", "MDGGSGQPAADTEMTEAPGGFPAAAPSPQMPGIENIPATLSHGGRFIQYNIFGNIFEVTAKYKPPIMPIGKGAYGIVCSAMNSETNESVAIKKIANAFDNKIDAKRTLREIKLLRHMDHENIVAIRDIIPPPLRNAFNDVYIAYELMDTDLHQIIRSNQALSEEHCQYFLYQILRGLKYIHSANVLHRDLKPSNLLLNANCDLKICDFGLARVTSETDFMTEYVVTRWYRAPELLLNSSDYTAAIDVWSVGCIFMELMDRKPLFPGRDHVHQLRLLMELIGTPSEEELEFLNENAKRYIRQLPPYPRQSITDKFPTVHPLAIDLIEKMLTFDPRRRITVLDALAHPYLNSLHDISDEPECTIPFNFDFENHALSEEQMKELIYREALAFNPEYQQ"),
    "RPM1": ("RPM1_AT3G07040_Biotic_CNL_NLR", "MASATVDFGIGRILSVLENETLLLSGVHGEIDKMKKELLIMKSFLEDTHKHGGNGSTTTTTQLFQTFVANTRDLAYQIEDILDEFGYHIHGYRSCAKIWRAFHFPRYMWARHSIAQKLGMVNVMIQSISDSMKRYYHSENYQAALLPPIDDGDAKWVNNISESSLFFSENSLVGIDAPKGKLIGRLLSPEPQRIVVAVVGMGGSGKTTLSANIFKSQSVRRHFESYAWVTISKSYVIEDVFRTMIKEFYKEADTQIPAELYSLGYRELVEKLVEYLQSKRYIVVLDDVWTTGLWREISIALPDGIYGSRVMMTTRDMNVASFPYGIGSTKHEIELLKEDEAWVLFSNKAFPASLEQCRTQNLEPIARKLVERCQGLPLAIASLGSMMSTKKFESEWKKVYSTLNWELNNNHELKIVRSIMFLSFNDLPYPLKRCFLYCSLFPVNYRMKRKRLIRMWMAQRFVEPIRGVKAEEVADSYLNELVYRNMLQVILWNPFGRPKAFKMHDVIWEIALSVSKLERFCDVYNDDSDGDDAAETMENYGSRHLCIQKEMTPDSIRATNLHSLLVCSSAKHKMELLPSLNLLRALDLEDSSISKLPDCLVTMFNLKYLNLSKTQVKELPKNFHKLVNLETLNTKHSKIEELPLGMWKLKKLRYLITFRRNEGHDSNWNYVLGTRVVPKIWQLKDLQVMDCFNAEDELIKNLGCMTQLTRISLVMVRREHGRDLCDSLNKIKRIRFLSLTSIDEEEPLEIDDLIATASIEKLFLAGKLERVPSWFNTLQNLTYLGLRGSQLQENAILSIQTLPRLVWLSFYNAYMGPRLRFAQGFQNLKILEIVQMKHLTEVVIEDGAMFELQKLYVRACRGLEYVPRGIENLINLQELHLIHVSNQLVERIRGEGSVDRSRVKHIPAIKHYFRTDNGSFYVSLSS"),
    "WRKY33": ("WRKY33_AT2G38470_Dual_Crosstalk_WRKY", "MAASFLTMDNSRTRQNMNGSANWSQQSGRTSTSSLEDLEIPKFRSFAPSSISISPSLVSPSTCFSPSLFLDSPAFVSSSANVLASPTTGALITNVTNQKGINEGDKSNNNNFNLFDFSFHTQSSGVSAPTTTTTTTTTTTTTNSSIFQSQEQQKKNQSEQWSQTETRPNNQAVSYNGREQRKGEDGYNWRKYGQKQVKGSENPRSYYKCTFPNCPTKKKVERSLEGQITEIVYKGSHNHPKPQSTRRSSSSSSTFHSAVYNASLDHNRQASSDQPNSNNSFHQSDSFGMQQEDNTTSDSVGDDEFEQGSSIVSRDEEDCGSEPEAKRWKGDNETNGGNGGGSKTVREPRIVVQTTSDIDILDDGYRWRKYGQKVVKGNPNPRSYYKCTTIGCPVRKHVERASHDMRAVITTYEGKHNHDVPAARGSGYATNRAPQDSSSVPIRPAAIAGHSNYTTSSQAPYTLQMLHNNNTNTGPFGYAMNNNNNNSNLQTQQNFVGGGFSRAKEEPNEETSFFDSFMP"),
    "HSP70": ("HSP70_AT3G12580_Abiotic_Chaperone", "MAGKGEGPAIGIDLGTTYSCVGVWQHDRVEIIANDQGNRTTPSYVAFTDSERLIGDAAKNQVAMNPTNTVFDAKRLIGRRYSDPSVQADKSHWPFKVVSGPGEKPMIVVNHKGEEKQFSAEEISSMVLIKMREIAEAFLGSPVKNAVVTVPAYFNDSQRQATKDAGVISGLNVMRIINEPTAAAIAYGLDKKASSVGEKNVLIFDLGGGTFDVSLLTIEEGIFEVKATAGDTHLGGEDFDNRMVNHFVQEFKRKNKKDITGNPRALRRLRTACERAKRTLSSTAQTTIEIDSLFEGIDFYTTITRARFEELNMDLFRKCMEPVEKCLRDAKMDKSSVHDVVLVGGSTRIPKVQQLLQDFFNGKELCKSINPDEAVAYGAAVQAAILSGEGNEKVQDLLLLDVTPLSLGLETAGGVMTVLIPRNTTIPTKKEQIFSTYSDNQPGVLIQVYEGERARTKDNNLLGKFELSGIPPAPRGVPQITVCFDIDANGILNVSAEDKTTGQKNKITITNDKGRLSKEEIEKMVQEAEKYKAEDEEHKKKVDAKNALENYAYNMRNTIKDEKIASKLDAADKKKIEDAIDQAIEWLDGNQLAEADEFEDKMKELESLCNPIIARMYQGAGPDMGGAGGMDDDTPAGGSGGAGPKIEEVD"),
    "SOS1": ("SOS1_AT2G01980_Abiotic_Salinity_Exchanger", "MTTVIDATMAYRFLEEATDSSSSSSSSKLESSPVDAVLFVGMSLVLGIASRHLLRGTRVPYTVALLVIGIALGSLEYGAKHNLGKIGHGIRIWNEIDPELLLAVFLPALLFESSFSMEVHQIKRCLGQMVLLAVPGVLISTACLGSLVKVTFPYEWDWKTSLLLGGLLSATDPVAVVALLKELGASKKLSTIIEGESLMNDGTAIVVFQLFLKMAMGQNSDWSSIIKFLLKVALGAVGIGLAFGIASVIWLKFIFNDTVIEITLTIAVSYFAYYTAQEWAGASGVLTVMTLGMFYAAFARTAFKGDSQKSLHHFWEMVAYIANTLIFILSGVVIAEGILDSDKIAYQGNSWRFLFLLYVYIQLSRVVVVGVLYPLLCRFGYGLDWKESIILVWSGLRGAVALALSLSVKQSSGNSHISKETGTLFLFFTGGIVFLTLIVNGSTTQFVLRLLRMDILPAPKKRILEYTKYEMLNKALRAFQDLGDDEELGPADWPTVESYISSLKGSEGELVHHPHNGSKIGSLDPKSLKDIRMRFLNGVQATYWEMLDEGRISEVTANILMQSVDEALDQVSTTLCDWRGLKPHVNFPNYYNFLHSKVVPRKLVTYFAVERLESACYISAAFLRAHTIARQQLYDFLGESNIGSIVINESEKEGEEAKKFLEKVRSSFPQVLRVVKTKQVTYSVLNHLLGYIENLEKVGLLEEKEIAHLHDAVQTGLKKLLRNPPIVKLPKLSDMITSHPLSVALPPAFCEPLKHSKKEPMKLRGVTLYKEGSKPTGVWLIFDGIVKWKSKILSNNHSLHPTFSHGSTLGLYEVLTGKPYLCDLITDSMVLCFFIDSEKILSLQSDSTIDDFLWQESALVLLKLLRPQIFESVAMQELRALVSTESSKLTTYVTGESIEIDCNSIGLLLEGFVKPVGIKEELISSPAALSPSNGNQSFHNSSEASGIMRVSFSQQATQYIVETRARAIIFNIGAFGADRTLHRRPSSLTPPRSSSSDQLQRSFRKEHRGLMSWPENIYAKQQQEINKTTLSLSERAMQLSIFGSMVNVYRRSVSFGGIYNNKLQDNLLYKKLPLNPAQGLVSAKSESSIVTKKQLETRKHACQLPLKGESSTRQNTMVESSDEEDEDEGIVVRIDSPSKIVFRNDL"),
    "RBOHD": ("RBOHD_AT5G47910_ROS_Oxidative_Burst", "MKMRRGNSSNDHELGILRGANSDTNSDTESIASDRGAFSGPLGRPKRASKKNARFADDLPKRSNSVAGGRGDDDEYVEITLDIRDDSVAVHSVQQAAGGGGHLEDPELALLTKKTLESSLNNTTSLSFFRSTSSRIKNASRELRRVFSRRPSPAVRRFDRTSSAAIHALKGLKFIATKTAAWPAVDQRFDKLSADSNGLLLSAKFWECLGMNKESKDFADQLFRALARRNNVSGDAITKEQLRIFWEQISDESFDAKLQVFFDMVDKDEDGRVTEEEVAEIISLSASANKLSNIQKQAKEYAALIMEELDPDNAGFIMIENLEMLLLQAPNQSVRMGDSRILSQMLSQKLRPAKESNPLVRWSEKIKYFILDNWQRLWIMMLWLGICGGLFTYKFIQYKNKAAYGVMGYCVCVAKGGAETLKFNMALILLPVCRNTITWLRNKTKLGTVVPFDDSLNFHKVIASGIVVGVLLHAGAHLTCDFPRLIAADEDTYEPMEKYFGDQPTSYWWFVKGVEGWTGIVMVVLMAIAFTLATPWFRRNKLNLPNFLKKLTGFNAFWYTHHLFIIVYALLIVHGIKLYLTKIWYQKTTWMYLAVPILLYASERLLRAFRSSIKPVKMIKVAVYPGNVLSLHMTKPQGFKYKSGQFMLVNCRAVSPFEWHPFSITSAPGDDYLSVHIRTLGDWTRKLRTVFSEVCKPPTAGKSGLLRADGGDGNLPFPKVLIDGPYGAPAQDYKKYDVVLLVGLGIGATPMISILKDIINNMKGPDRDSDIENNNSNNNSKGFKTRKAYFYWVTREQGSFEWFKGIMDEISELDEEGIIELHNYCTSVYEEGDARVALIAMLQSLQHAKNGVDVVSGTRVKSHFAKPNWRQVYKKIAVQHPGKRIGVFYCGMPGMIKELKNLALDFSRKTTTKFDFHKENF"),
    "PR1": ("PR1_AT2G14610_Biotic_Apoplastic_PRProtein", "MNFTGYSRFLIVFVALVGALVLPSKAQDSPQDYLRVHNQARGAVGVGPMQWDERVAAYARSYAEQLRGNCRLIHSGGPYGENLAWGSGDLSGVSAVNMWVSEKANYNYAANTCNGVCGHYTQVVWRKSVRLGCAKVRCNNGGTIISCNYDPRGNYVNEKPY"),
    "RPS8A": ("RPS8A_AT5G20290_Basal_Housekeeping_Control", "MGISRDSIHKRRATGGKQKQWRKKRKYEMGRQPANTKLSSNKTVRRIRVRGGNVKWRALRLDTGNYSWGSEATTRKTRVLDVVYNASNNELVRTKTLVKSAIVQVDAAPFKQWYLSHYGVELGRKKKSASSTKKDGEEGEEAAVAAPEEVKKSNHLLRKIASRQEGRSLDSHIEDQFASGRLLACISSRPGQCGRADGYILEGKELEFYMKKIQKKKGKGAA"),
}
_ACCESSION_ALIASES = {
    "FLS2": "FLS2", "AT5G46330": "FLS2", "Q9FL28": "FLS2",
    "DREB1A": "DREB1A", "AT4G25480": "DREB1A", "Q9M0L0": "DREB1A", "CBF3": "DREB1A",
    "MPK6": "MPK6", "AT2G43790": "MPK6", "Q39026": "MPK6",
    "RPM1": "RPM1", "AT3G07040": "RPM1", "Q39214": "RPM1",
    "WRKY33": "WRKY33", "AT2G38470": "WRKY33", "Q8S8P5": "WRKY33",
    "HSP70": "HSP70", "AT3G12580": "HSP70", "Q9LHA8": "HSP70",
    "SOS1": "SOS1", "AT2G01980": "SOS1", "Q9LKW9": "SOS1",
    "RBOHD": "RBOHD", "AT5G47910": "RBOHD", "Q9FIJ0": "RBOHD",
    "PR1": "PR1", "AT2G14610": "PR1", "P33154": "PR1",
    "RPS8A": "RPS8A", "AT5G20290": "RPS8A", "Q93VG5": "RPS8A",
}


@app.post("/api/fetch-accessions", tags=["Prediction"], summary="Resolve TAIR, UniProtKB, or NCBI protein accessions to FASTA")
def fetch_accessions_endpoint(req: FetchAccessionsRequest, request: Request):
    _check_rate_limit(_get_client_ip(request), "fetch_accessions", max_calls=20, window_s=600)
    import urllib.request, urllib.parse
    raw_ids = [re.sub(r"[^A-Za-z0-9_.-]", "", x.strip()) for x in (req.accessions or []) if x and x.strip()]
    raw_ids = list(dict.fromkeys([x for x in raw_ids if len(x) >= 2]))[:50]
    if not raw_ids:
        raise HTTPException(400, "Please provide at least one UniProt, TAIR, or NCBI protein accession ID.")

    fasta_chunks, resolved, not_found = [], [], []
    for acc in raw_ids:
        up = acc.upper().split(".")[0]
        if up in _ACCESSION_ALIASES:
            hdr, seq = _CURATED_BENCHMARK_FASTAS[_ACCESSION_ALIASES[up]]
            fasta_chunks.append(f">{hdr}\n{seq}")
            resolved.append({"id": acc, "header": hdr, "length": len(seq), "source": "PhytoGuardDL Curated Cache"})
            continue

        fetched_txt = None
        src_name = None
        q_acc = urllib.parse.quote(acc)
        q_base = urllib.parse.quote(up)
        candidate_urls = []
        # 1. TAIR AGI locus (e.g., AT4G33430, AT1G01010.1) -> live UniProtKB Arabidopsis search
        if re.match(r"^AT[1-5MC]G\d{5}$", up):
            candidate_urls.extend([
                (f"https://rest.uniprot.org/uniprotkb/search?query=gene_orf:{q_base}+AND+organism_id:3702+AND+reviewed:true&format=fasta&size=1", "UniProtKB / TAIR (Reviewed)"),
                (f"https://rest.uniprot.org/uniprotkb/search?query={q_base}+AND+organism_id:3702&format=fasta&size=1", "UniProtKB / TAIR"),
            ])
        # 2. Direct UniProtKB accession (e.g., Q94F62, P04776, A0A1234567)
        if re.match(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$", up):
            candidate_urls.append((f"https://rest.uniprot.org/uniprotkb/{q_base}.fasta", "UniProtKB"))
        # 3. NCBI RefSeq / GenBank mRNA or Nucleotide CDS (NM_, XM_, NC_)
        if re.match(r"^(NM|XM|NR|XR|NC)_", up):
            candidate_urls.append((f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={q_acc}&rettype=fasta&retmode=text", "NCBI Nucleotide"))
        # 4. NCBI Protein (NP_, XP_, WP_, CAA..., KAF...)
        candidate_urls.append((f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={q_acc}&rettype=fasta&retmode=text", "NCBI Protein"))
        # 5. Live Plant Gene Symbol search in UniProtKB (Viridiplantae taxonomy_id:33090)
        if not re.match(r"^AT[1-5MC]G\d{5}$", up):
            candidate_urls.extend([
                (f"https://rest.uniprot.org/uniprotkb/search?query=gene_exact:{q_acc}+AND+taxonomy_id:33090+AND+reviewed:true&format=fasta&size=1", "UniProtKB Viridiplantae (Reviewed)"),
                (f"https://rest.uniprot.org/uniprotkb/search?query=gene_exact:{q_acc}+AND+taxonomy_id:33090&format=fasta&size=1", "UniProtKB Viridiplantae"),
            ])

        for url, label in candidate_urls:
            try:
                rq = urllib.request.Request(url, headers={"User-Agent": "PhytoGuardDL/2.0 (https://phytoguarddl.cdfd.org.in)"})
                with urllib.request.urlopen(rq, timeout=7) as resp:
                    body = resp.read().decode("utf-8", errors="ignore").strip()
                    if body.startswith(">") and len(body.splitlines()) >= 2:
                        fetched_txt = body
                        src_name = label
                        break
            except Exception:
                continue

        if fetched_txt:
            recs = parse_fasta_text(fetched_txt)
            if recs:
                hdr, seq = recs[0]
                fasta_chunks.append(f">{hdr}\n{seq}")
                resolved.append({"id": acc, "header": hdr, "length": len(seq), "source": src_name})
                continue
        not_found.append(acc)

    return {
        "fasta": "\n".join(fasta_chunks),
        "resolved": resolved,
        "not_found": not_found,
    }


@app.get("/download/python-client", tags=["Reports & Downloads"], summary="Download standalone Python REST API client")
def download_python_client():
    if CLIENT_PY_FILE.exists():
        return FileResponse(
            str(CLIENT_PY_FILE),
            media_type="text/x-python",
            headers={"Content-Disposition": "attachment; filename=phytoguarddl_client.py"},
        )
    raise HTTPException(404, "phytoguarddl_client.py not found")


class ReportExportRequest(BaseModel):
    result: Optional[Dict[str, Any]] = None
    results: Optional[List[Dict[str, Any]]] = None
    threshold: Optional[float] = 0.3731
    filename: Optional[str] = "phytoguarddl_report"


@app.post("/api/report/pdf", tags=["Reports & Downloads"], summary="Generate Vector PDF analysis dossier")
def export_pdf_report_endpoint(req: ReportExportRequest, request: Request):
    _check_rate_limit(_get_client_ip(request), "report_export", max_calls=30, window_s=600)
    payload = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    if not payload.get("result") and not payload.get("results"):
        raise HTTPException(400, "Provide a single 'result' or cohort 'results' payload.")
    if isinstance(payload.get("results"), list) and len(payload["results"]) > 5000:
        payload["results"] = payload["results"][:5000]
    try:
        pdf_bytes = generate_pdf_report_bytes(payload)
    except Exception as exc:
        print(f"  ❌ PDF generation failed: {exc}")
        raise HTTPException(500, "Failed to generate PDF report.")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", req.filename or "phytoguarddl_report")[:100]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.pdf"'},
    )


@app.post("/api/report/html", tags=["Reports & Downloads"], summary="Generate standalone printable HTML dossier")
def export_html_report_endpoint(req: ReportExportRequest, request: Request):
    _check_rate_limit(_get_client_ip(request), "report_export", max_calls=30, window_s=600)
    payload = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    if not payload.get("result") and not payload.get("results"):
        raise HTTPException(400, "Provide a single 'result' or cohort 'results' payload.")
    if isinstance(payload.get("results"), list) and len(payload["results"]) > 5000:
        payload["results"] = payload["results"][:5000]
    try:
        html_doc = generate_html_report(payload)
    except Exception as exc:
        print(f"  ❌ HTML report generation failed: {exc}")
        raise HTTPException(500, "Failed to generate HTML report.")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", req.filename or "phytoguarddl_report")[:100]
    return Response(
        content=html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.html"'},
    )


@app.get("/api/server-info", tags=["Server & Support"], summary="Server capabilities and compliance metadata")
def server_info_endpoint():
    return {
        "server": "PhytoGuardDL Open-Access Plant Stress, Immunity & Crosstalk Web Server",
        "status": "Active",
        "live_engine": "Production 5-Model 496-D Stacking Ensemble (t = 0.3731, held-out AUROC = 0.9708)",
        "offline_benchmark_tier": "ESM-2 (650M) Hybrid (AUROC = 0.9911) & CD-HIT 40% Hybrid (AUROC = 0.8740)",
        "capabilities": {
            "public_url": "https://phytoguarddl.cdfd.org.in",
            "https_standard_port": 443,
            "cookie_policy": "Zero tracking or third-party cookies set.",
            "privacy_guarantee": "All user-submitted sequences are processed privately and not visible to other users.",
            "cds_nucleotide_support": "Auto-translates coding DNA/mRNA (Frame +1 or longest 6-frame ORF >= 30 aa) when submitted.",
            "sample_data_buttons": "1-Click Single Example, Pairwise Comparison (A vs B), and Multi-Axis 5-Gene Demo Batch.",
            "help_and_tutorial": "Full English tutorial with interactive sample output and result interpretation guide.",
            "job_bookmarking": "Async proteome queueing (>1,000 seqs, max 50,000) with progress polling & bookmark URL (/?job=pg_job_xxx).",
            "optional_registration": "No login, guest login, or registration required; email notification is strictly optional.",
            "open_source_license": "MIT License — free and open-source for academic and commercial use.",
            "python_web_service_template": "Prominent home-page link to working Python client at /download/python-client.",
            "container_support": "Standalone Docker/Podman container provided at https://github.com/lgi-cdfd/PhytoGuardDL.",
            "rich_visualizations": "Interactive vector SVG figures with live cutoff updates, 600 DPI exports, and HTML/PDF dossiers.",
        }
    }




@app.get("/assets/3Dmol-min.js")
async def serve_3dmol_js():
    p = BASE / "webserver/assets/3Dmol-min.js"
    if not p.exists():
        raise HTTPException(status_code=404, detail="3Dmol-min.js not found")
    return FileResponse(str(p), media_type="application/javascript")


@app.get("/download/sample/{kind}")
async def download_sample_kind(kind: str):
    k = kind.lower().strip()
    if k in ("cds", "dna", "mrna"):
        return FileResponse(str(SAMPLE_CDS_FILE), filename="sample_cds_dreb1a.fasta", media_type="text/plain")
    return FileResponse(str(SAMPLE_FASTA_FILE), filename="sample_proteins.fasta", media_type="text/plain")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("=" * 70)
    print("PhytoGuardDL Web Portal & OpenAPI REST Server")
    print("=" * 70)
    print(f"Listening on  : http://{args.host}:{args.port}")
    print(f"OpenAPI Docs  : http://{args.host}:{args.port}/docs")
    print("=" * 70)

    uvicorn.run(app, host=args.host, port=args.port, server_header=False)
