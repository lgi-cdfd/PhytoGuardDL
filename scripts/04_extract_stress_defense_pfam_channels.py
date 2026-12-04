#!/usr/bin/env python3
"""
04_extract_stress_defense_pfam_channels.py

PhytoGuardDL — Multi-Scale 496-D Sequence, Domain & Biophysical Feature Extractor
(Parallelized across all CPU cores)
=================================================================================
Extracts a unified 496-dimensional biological representation per protein:
  - 20-D  Amino Acid Composition (AAC)
  - 400-D Dipeptide Composition (DPC, captures local secondary-structure & motif transitions)
  - 52-D  Plant Biotic Defense (31) & Abiotic Stress (21) Pfam/Motif Channels
  - 24-D  Physicochemical & Biophysical Properties (MW, pI, GRAVY, charge, TM/SignalP proxies)

Designed to run standalone (496-D) on CPU or fuse seamlessly with 5,120-D ESM-2
Multi-Pooling PLM embeddings on NVIDIA DGX A100 (total 5,616-D).
"""

import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

BASE_V2 = Path(os.getenv("PHYTOGUARDDL_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE_V2 / "data/expanded_13species"
OUT_DIR = BASE_V2 / "data/features_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}

STRESS_DEFENSE_MOTIFS = [
    # 31 Biotic Defense Channels
    ("DEF_NLR_Ploop", r"G[A-Z]{2}G[A-Z]GK[ST]"),
    ("DEF_NLR_Kinase2", r"[LIVMFY]{4}DD[LIVMFYW]"),
    ("DEF_NLR_GLPL", r"G[LIVM]PL[A-Z]{2}[LIVM]"),
    ("DEF_NLR_MHD", r"MHD[LIVMFY][LIVM]"),
    ("DEF_TIR_Box1", r"[FY]D[A-Z]F[LIVM]S[FY]"),
    ("DEF_TIR_Box2", r"G[A-Z]D[A-Z]{2}L[A-Z]{2}W"),
    ("DEF_CC_EDVID", r"ED[LIVM]{2}D"),
    ("DEF_RPW8_Core", r"R[A-Z]{2}W[A-Z]{2}[LIVM]{2}[DE]"),
    ("DEF_LRR_Repeat", r"L[A-Z]{2}L[A-Z]L[A-Z]{2}N[A-Z]L"),
    ("DEF_Kinase_ATP", r"[LIV]G[A-Z]G[A-Z]{2}G[A-Z]V"),
    ("DEF_Kinase_Active", r"[LIVMFYC][A-Z][HY][A-Z]D[LIVMFY]K[A-Z]{2}N"),
    ("DEF_Kinase_DFG", r"DFG[A-Z]{2}[SA]"),
    ("DEF_LysM_Motif", r"Y[A-Z]{2}[LIVM]P[A-Z]{2}[ST]G"),
    ("DEF_WAK_EGF", r"C[A-Z]{3,5}C[A-Z]{4,6}C[A-Z]{3,5}C"),
    ("DEF_Lectin_Core", r"[FYW][A-Z]{2}D[A-Z]G[A-Z]{2}[LIVM]"),
    ("DEF_WRKY_GQK", r"WRKYG[QK]K"),
    ("DEF_AP2_ERF", r"RG[A-Z]{2}R[A-Z]{2}GKW"),
    ("DEF_bZIP_TGA", r"N[A-Z]{2}AA[A-Z]{2}[RK]R"),
    ("DEF_MYB_Repeat", r"W[A-Z]{18,20}W[A-Z]{18,20}W"),
    ("DEF_NAC_Domain", r"WKATG[A-Z]DK"),
    ("DEF_PR1_CAP", r"GHYTQ[LIVM]VW"),
    ("DEF_PR2_Glucanase", r"[LIVM]E[LIVM]GNE"),
    ("DEF_PR3_Chitinase", r"C[A-Z]{4,5}FY[ST][A-Z]{3}[FY][A-Z]{5}C"),
    ("DEF_PR5_Thaumatin", r"G[A-Z]G[A-Z]C[A-Z]TGDC"),
    ("DEF_PR10_P_Loop", r"G[A-Z]GG[A-Z]G[ST]"),
    ("DEF_Defensin_Cys", r"C[A-Z]{3,10}C[A-Z]{3,6}C[A-Z]{3}C[A-Z]{6,10}C"),
    ("DEF_LTP_8Cys", r"C[A-Z]{7,10}C[A-Z]{11,16}CC"),
    ("DEF_RBOH_NADPH", r"G[A-Z]G[A-Z]{2}PF[A-Z]{3}P"),
    ("DEF_Peroxidase_Heme", r"[DE][LIVM]V[A-Z]L[SA]G[A-Z]HT"),
    ("DEF_GST_Core", r"[LIVM][A-Z]ES[A-Z]{2}I[A-Z]RY"),
    ("DEF_Metacaspase", r"[HY][A-Z]G[A-Z]{2}[DE]C[HY]S"),
    # 21 Abiotic Stress Channels
    ("STR_HSP20_AlphaCryst", r"[LIVM][A-Z]L[A-Z]GVL[ST][LIVM]"),
    ("STR_HSP70_Sig1", r"[LIVM]DLGTT[NS]S"),
    ("STR_HSP70_Sig2", r"[LIVMFY][LIVM]VGG[ST]TR"),
    ("STR_HSP90_ATPase", r"N[A-Z]{2}L[A-Z]I[A-Z]G[A-Z]G[A-Z]G"),
    ("STR_HSF_DBD", r"W[A-Z]{2}N[A-Z]{2}SF[LIVM]V"),
    ("STR_LEA_Dehydrin_K", r"EKKGIM[DE]KIKEKLPG"),
    ("STR_LEA_Dehydrin_Y", r"[DE]EYGNP"),
    ("STR_LEA_Group3", r"[AT][AK][DE][AK][AT][A-Z]{2}[AK][AT]"),
    ("STR_DREB_CBF_PKR", r"PK[KR]PAGR[KT]KFRETRHP"),
    ("STR_Aquaporin_NPA", r"NPA[LIVM][ST]"),
    ("STR_NHX_SOS1_Antiport", r"FF[LIVM]Y[LIVM]LPP[LIVM]{2}F"),
    ("STR_HKT_Selectivity", r"G[A-Z]G[A-Z]{2}G[A-Z]{2}S"),
    ("STR_P5CS_Proline", r"G[A-Z]{2}G[A-Z]{2}G[A-Z]{2}V[A-Z]{2}L[A-Z]{2}A"),
    ("STR_SOD_CuZn", r"G[FY]H[LIVM]H[A-Z][FY]GD"),
    ("STR_SOD_MnFe", r"DVWEHAYY"),
    ("STR_Catalase_Active", r"R[LIVM]FSY[A-Z]DTQ"),
    ("STR_APX_Ascorbate", r"A[A-Z]{2}L[A-Z]G[A-Z]HT[LIVM]G"),
    ("STR_Metallothionein", r"C[A-Z]C[A-Z]{2,4}C[A-Z]C"),
    ("STR_SnRK2_ABA_Box", r"[DE]{4,}[A-Z]{0,3}[DE]{2,}"),
    ("STR_PP2C_ABA_Core", r"DG[A-Z]G[A-Z]{2}G[A-Z]{2}[AV]"),
    ("STR_ERFVII_Hypoxia_N", r"^MCGG[AV]I"),
]

KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
AA_MW = {
    "A": 89.1, "R": 174.2, "N": 132.1, "D": 133.1, "C": 121.2,
    "Q": 146.2, "E": 147.1, "G": 75.1, "H": 155.2, "I": 131.2,
    "L": 131.2, "K": 146.2, "M": 149.2, "F": 165.2, "P": 115.1,
    "S": 105.1, "T": 119.1, "W": 204.2, "Y": 181.2, "V": 117.1,
}

COMPILED_MOTIFS = [(name, re.compile(pat)) for name, pat in STRESS_DEFENSE_MOTIFS]


def extract_496d_vector(seq: str) -> np.ndarray:
    L = max(1, len(seq))
    vec = np.zeros(496, dtype=np.float32)

    # 1. 20-D AAC + 400-D DPC (offsets 0..419)
    idxs = [AA_TO_IDX[c] for c in seq if c in AA_TO_IDX]
    n_aa = max(1, len(idxs))
    for i in idxs:
        vec[i] += 1.0
    vec[:20] /= n_aa

    if n_aa > 1:
        inv_dp = 1.0 / (n_aa - 1)
        prev = idxs[0]
        for cur in idxs[1:]:
            vec[20 + prev * 20 + cur] += inv_dp
            prev = cur

    # 2. 52 Stress & Defense Motif Channels (offsets 420..471)
    for m_i, (_, rx) in enumerate(COMPILED_MOTIFS):
        hits = len(rx.findall(seq))
        if hits:
            vec[420 + m_i] = math.log1p(hits)

    # 3. 24 Physicochemical Properties (offsets 472..495)
    aa_counts = {AA_LIST[i]: vec[i] * n_aa for i in range(20)}
    gravy = sum(KD_SCALE[a] * c for a, c in aa_counts.items()) / L
    mw = (sum(AA_MW[a] * c for a, c in aa_counts.items()) - 18.015 * (L - 1)) / 1000.0
    pos_c = (aa_counts["K"] + aa_counts["R"] + 0.1 * aa_counts["H"]) / L
    neg_c = (aa_counts["D"] + aa_counts["E"]) / L
    net_charge = (aa_counts["K"] + aa_counts["R"] - aa_counts["D"] - aa_counts["E"]) / L
    arom = (aa_counts["F"] + aa_counts["W"] + aa_counts["Y"]) / L
    aliph = (aa_counts["A"] + 2.9 * aa_counts["V"] + 3.9 * (aa_counts["I"] + aa_counts["L"])) * 100.0 / L
    cys, pro, gly = aa_counts["C"] / L, aa_counts["P"] / L, aa_counts["G"] / L
    polar = sum(aa_counts[a] for a in "STNQ") / L
    hydrophob = sum(aa_counts[a] for a in "AILMFWV") / L
    charged = pos_c + neg_c
    pi_approx = 7.0 + 3.5 * (pos_c - neg_c) / max(0.01, pos_c + neg_c)
    helix = sum(aa_counts[a] for a in "AELM") / L
    sheet = sum(aa_counts[a] for a in "VIYFW") / L
    turn = sum(aa_counts[a] for a in "GPNSD") / L
    n25 = seq[:25]
    n25_hyd = sum(KD_SCALE.get(c, 0.0) for c in n25) / max(1, len(n25))
    max_tm = max(
        (sum(KD_SCALE.get(c, 0.0) for c in seq[i : i + 20]) / 20.0 for i in range(0, max(1, L - 19), 5)),
        default=gravy,
    )
    b_slice, a_slice = vec[420:451], vec[451:472]
    vec[472:496] = [
        math.log1p(L), mw, gravy, pi_approx, net_charge, pos_c, neg_c,
        arom, aliph / 100.0, cys, pro, gly, polar, hydrophob, charged,
        helix, sheet, turn, n25_hyd, max_tm,
        float(b_slice.sum()), float(a_slice.sum()),
        float((b_slice > 0).sum()), float((a_slice > 0).sum()),
    ]
    return vec


def _worker_chunk(seqs_chunk):
    out = np.zeros((len(seqs_chunk), 496), dtype=np.float32)
    for i, s in enumerate(seqs_chunk):
        out[i] = extract_496d_vector(s)
    return out


def main():
    t0 = time.time()
    fasta_path = DATA_DIR / "all_sequences_v2.faa"
    print("=" * 75)
    print("PhytoGuardDL — Extracting 496-D Multi-Scale Features (24 CPU Parallel)")
    print("=" * 75)

    seqs, ids = [], []
    hdr, parts = None, []
    with open(fasta_path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if hdr is not None:
                    ids.append(hdr.split("|")[0])
                    seqs.append("".join(parts))
                hdr, parts = line[1:], []
            elif line:
                parts.append(line)
        if hdr is not None:
            ids.append(hdr.split("|")[0])
            seqs.append("".join(parts))

    n_workers = min(20, os.cpu_count() or 8)
    chunk_size = math.ceil(len(seqs) / n_workers)
    chunks = [seqs[i : i + chunk_size] for i in range(0, len(seqs), chunk_size)]
    print(f"Processing {len(seqs):,} sequences across {n_workers} CPU workers...")

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        mats = list(ex.map(_worker_chunk, chunks))
    X = np.vstack(mats)

    out_npy = OUT_DIR / "features_496d_aac_dpc_pfam52_phys24.npy"
    np.save(out_npy, X.astype(np.float32))
    np.save(OUT_DIR / "seq_ids_496d.npy", np.array(ids))
    print(f"Saved {X.shape} matrix to {out_npy} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
