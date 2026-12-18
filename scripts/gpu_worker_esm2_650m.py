#!/usr/bin/env python3
"""
PhytoGuardDL Internal NVIDIA A100 GPU Inference Worker (ESM-2 650M · 5,120-D)
Configurable via PHYTOGUARD_GPU_DIR, PHYTOGUARD_GPU_ALLOWED_IPS, and PHYTOGUARD_GPU_TOKEN.
Accepts authenticated LAN requests only from allowlisted CPU portal hosts.
Zero user data is saved on the GPU node; all jobs & reports remain on the CPU portal.
"""
import os
import time
import secrets
import threading
from typing import List
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path(os.environ.get("PHYTOGUARD_GPU_DIR", ".")) / "torch_cache"))
os.environ.setdefault("HF_HOME", str(Path(os.environ.get("PHYTOGUARD_GPU_DIR", ".")) / "hf_cache"))
os.environ.setdefault("TMPDIR", str(Path(os.environ.get("PHYTOGUARD_GPU_DIR", ".")) / "tmp"))

import joblib
import numpy as np
import torch
import esm
from fastapi import FastAPI, HTTPException, Request, Header
from pydantic import BaseModel, Field

BASE = Path(os.environ.get("PHYTOGUARD_GPU_DIR", "."))
MODEL_PATH = BASE / "models" / "esm2_650m_gpu_ensemble.pkl"
ALLOWED_IPS = set(x.strip() for x in os.environ.get("PHYTOGUARD_GPU_ALLOWED_IPS", "127.0.0.1,::1").split(",") if x.strip())
API_TOKEN = os.environ.get("PHYTOGUARD_GPU_TOKEN", "")
MAX_BATCH = 250

app = FastAPI(title="PhytoGuardDL Internal ESM-2 650M GPU Worker", docs_url=None, redoc_url=None, openapi_url=None)

_gpu_lock = threading.Lock()
_esm_model = None
_batch_converter = None
_repr_layer = 33
_bundle = None
_device = None
_gpu_name = "CPU"
_started_at = time.time()
_total_inferred = 0


class SeqItem(BaseModel):
    name: str = "query"
    sequence: str = Field(..., min_length=30, max_length=25000)


class InferRequest(BaseModel):
    sequences: List[SeqItem] = Field(..., min_length=1, max_length=MAX_BATCH)


def _clean_seq(seq: str) -> str:
    s = "".join(c if c in "ACDEFGHIKLMNPQRSTVWY" else "X" for c in seq.upper())
    if len(s) > 1022:
        s = s[:511] + s[-511:]
    return s


@app.on_event("startup")
def _load_models():
    global _esm_model, _batch_converter, _repr_layer, _bundle, _device, _gpu_name
    _device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[GPU Worker] Loading esm2_t33_650M_UR50D on {_device} ({_gpu_name})...", flush=True)
    m, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    m = m.to(_device).eval()
    if _device.type == "cuda":
        m = m.half()
    _esm_model = m
    _batch_converter = alphabet.get_batch_converter()
    _repr_layer = m.num_layers
    if MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
        print(f"[GPU Worker] Loaded ensemble {MODEL_PATH.name} | threshold={_bundle['threshold']} | CV={_bundle['cv_metrics']}", flush=True)
    else:
        raise RuntimeError(f"Missing trained ESM-2 ensemble at {MODEL_PATH}")


def _verify_client(request: Request, token: str):
    client_ip = request.client.host if request.client else ""
    if client_ip not in ALLOWED_IPS:
        raise HTTPException(status_code=403, detail="Forbidden host")
    if not API_TOKEN or not token or not secrets.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health(request: Request, x_phytoguard_token: str = Header(default="")):
    _verify_client(request, x_phytoguard_token)
    vram_used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return {
        "status": "ok" if (_esm_model is not None and _bundle is not None) else "loading",
        "engine": "esm2_650m_gpu",
        "backbone": "esm2_t33_650M_UR50D",
        "embedding_dim": 5120,
        "gpu": _gpu_name,
        "vram_used_mb": vram_used_mb,
        "vram_total_mb": vram_total_mb,
        "threshold": _bundle["threshold"] if _bundle else 0.5,
        "cv_metrics": _bundle["cv_metrics"] if _bundle else {},
        "total_inferred": _total_inferred,
        "uptime_s": round(time.time() - _started_at, 1),
    }


@app.post("/infer")
def infer(req: InferRequest, request: Request, x_phytoguard_token: str = Header(default="")):
    global _total_inferred
    _verify_client(request, x_phytoguard_token)
    if _esm_model is None or _bundle is None:
        raise HTTPException(status_code=503, detail="GPU model still loading")

    t0 = time.time()
    cleaned = [(item.name, _clean_seq(item.sequence)) for item in req.sequences]
    n = len(cleaned)
    X_emb = np.zeros((n, 5120), dtype=np.float32)

    with _gpu_lock:
        with torch.no_grad():
            bs = 16
            for start in range(0, n, bs):
                chunk = cleaned[start:start + bs]
                _, _, toks = _batch_converter(chunk)
                toks = toks.to(_device, non_blocking=True)
                reps = _esm_model(toks, repr_layers=[_repr_layer], return_contacts=False)["representations"][_repr_layer].float()
                for j, (_, cseq) in enumerate(chunk):
                    L = len(cseq)
                    r = reps[j, 1:L + 1, :]
                    mean_p = r.mean(dim=0)
                    max_p = r.max(dim=0).values
                    std_p = r.std(dim=0) if L > 1 else torch.zeros_like(mean_p)
                    min_p = r.min(dim=0).values
                    X_emb[start + j] = torch.cat([mean_p, max_p, std_p, min_p], dim=0).cpu().numpy()

    X_pca = _bundle["pca"].transform(_bundle["scaler"].transform(X_emb)).astype(np.float32)
    p_mlp = _bundle["mlp"].predict_proba(X_pca)[:, 1]
    p_xgb = _bundle["xgb"].predict_proba(X_pca)[:, 1]
    p_hgb = _bundle["hgb"].predict_proba(X_pca)[:, 1]
    p_et = _bundle["et"].predict_proba(X_pca)[:, 1]
    p_rf = _bundle["rf"].predict_proba(X_pca)[:, 1]
    meta_X = np.column_stack([p_mlp, p_xgb, p_hgb, p_et, p_rf]).astype(np.float32)
    p_raw = np.clip(_bundle["meta_lr"].predict_proba(meta_X)[:, 1], 1e-6, 1.0 - 1e-6)
    prior_shift = float(_bundle.get("prior_shift", 0.0))
    if prior_shift != 0.0:
        logits = np.log(p_raw / (1.0 - p_raw)) + prior_shift
        p_ens = 1.0 / (1.0 + np.exp(-logits))
    else:
        p_ens = p_raw
    p2_probs = _bundle["p2_axis"].predict_proba(X_pca)

    _total_inferred += n
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    return {
        "engine": "esm2_650m_gpu",
        "gpu": _gpu_name,
        "threshold": float(_bundle["threshold"]),
        "elapsed_ms": elapsed_ms,
        "p_ens": [float(v) for v in p_ens],
        "p_mlp": [float(v) for v in p_mlp],
        "p_xgb": [float(v) for v in p_xgb],
        "p_hgb": [float(v) for v in p_hgb],
        "p_et": [float(v) for v in p_et],
        "p_rf": [float(v) for v in p_rf],
        "p2_probs": [[float(x) for x in row] for row in p2_probs],
    }
