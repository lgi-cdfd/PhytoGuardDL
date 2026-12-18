# PhytoGuardDL: Unified Deep Learning & Stacking Web Server for Plant Biotic Defense, Abiotic Stress, and Crosstalk Discovery

[![Live Portal](https://img.shields.io/badge/Web%20Server-phytoguarddl.cdfd.org.in-7A1629)](https://phytoguarddl.cdfd.org.in)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25237769.svg)](https://doi.org/10.5281/zenodo.25237769)
[![Release](https://img.shields.io/badge/Release-v1.0.5-0F766E)](https://github.com/lgi-cdfd/PhytoGuardDL/releases/tag/v1.0.5)
[![License: MIT](https://img.shields.io/badge/License-MIT-0284C7.svg)](LICENSE)

**Live Open-Access Web Server (HTTPS, login-free, cookie-free):** https://phytoguarddl.cdfd.org.in  
**Permanent Zenodo Archive (Concept DOI):** https://doi.org/10.5281/zenodo.25237769  
**Laboratory of Genome Informatics**, BRIC-Centre for DNA Fingerprinting and Diagnostics (CDFD), Hyderabad 500039, India  
**Correspondence:** Dr. Ajay Kumar Mahato (`akmahato@cdfd.org.in`) | **Portal Support:** `akmlgi2021@gmail.com`

---

## 1. Overview & Live Tri-Engine Architecture (Dual CPU + Live NVIDIA A100 GPU)

**PhytoGuardDL** jointly screens and decodes plant **Biotic Defense** (PRR/RLK, NLR, WRKY, SA/JA immunity), **Abiotic Stress** (7 subtypes: drought, salinity, heat, cold, oxidative, osmotic, hypoxia), and **Dual Crosstalk** genes across land plant proteomes (~500 Myr, 13 genomes, `369,639` paralog-audited sequences).

The live production portal (`https://phytoguarddl.cdfd.org.in`) runs **three selectable inference engines** under one URL—combining two zero-queue CPU engines with a live internal NVIDIA A100 GPU protein language model worker (with automatic CPU failover and centralized CPU-node storage):

| Engine | Features & Architecture | Default Cutoff | Benchmark Highlight |
|---|---|---|---|
| **Fast Proteome (`fast_496d`)** *(default, CPU)* | `496-D` (`20` AAC + `400` DPC + `52` Pfam channels + `24` Biophysics) → 5-Model Stack (`MLP 256→128`, `XGBoost d=6/350`, `HistGBM d=8/300`, `ExtraTrees d=26/200`, `RF d=26/200`) + `LogisticRegression (C=1.0)` | `t = 0.3731` | `0.9708` held-out AUROC (`N = 73,928`), `0.9587` AUPRC, `0.0056` ECE, `~228.1 seq/s` |
| **Remote-Homolog (`cdhit40_1156d`)** *(CPU)* | `1,156-D` (`496-D` + NMBroto `120-D` + CTD `147-D` + Reduced-Alphabet TPC `343-D` + CKSAAP `50-D`) → `PCA-RBF-SVM` + 3 Tree Learners (`8.97 MB`) | `t = 0.6000` | Lifts unseen `<70%` 2024–2026 Clean-HK proteins from `0.8686` → **`0.9361 AUROC`** (DeLong `P = 0.0218`) |
| **ESM-2 650M PLM (`esm2_650m_gpu`)** *(Live A100 GPU)* | `5,120-D` multi-pool (`Mean+Max+SD+Min` layer 33 of `esm2_t33_650M_UR50D`) → `PCA(256)` + 5-Model Stack on internal NVIDIA A100-SXM4-40GB (`auto-CPU fallback`) | `t = 0.6000` *(Bayes 1:2)* | **`0.9876` unseen 2024–2026 AUROC** (`0.9813` `<70%`, `0.9524` `<40%`; strict CD-HIT 40% 5-fold `0.8757` AUROC) |

### Key Web Portal Features
- **Flexible Inputs:** Single protein FASTA (`>=30 aa`), automatic 6-frame ATG ORF translation for coding nucleotide CDS/mRNA (`>=90 bp`), direct TAIR/UniProtKB/NCBI accession resolver, Pairwise `A vs B` comparator (`/compare`), and asynchronous whole-proteome screening up to `50,000` sequences (`/?job=pg_job_xxxx`, 7-day bookmarks).
- **5-Tab Interactive Studio:** 5-model consensus & sensitivity sweep, Paralog Sub-functionalization Advisory (`H >= 0.60`), counterfactual `ΔP` & 52 `PFxxxxx` InterPro links, interactive domain track + inline sequence highlighter + self-hosted `3Dmol.js` AlphaFold viewer, All-Plant External DB routing (Ensembl Plants 8 crops, EBI Ensembl Genomes, TAIR, UniProtKB, NCBI Plant BLASTp `txid33090`, NCBI CDD, UniProt BLAST, InterProScan, Gramene Plants BLAST, Foldseek 3D), Kyte–Doolittle hydropathy & Uversky Charge–Hydropathy disorder plane.
- **Publication Exports & Security:** Clean 33-column CSV/TSV, Positive FASTA, JSON, Vector PDF/HTML dossiers, 600 DPI SVG Studio, OpenAPI `/docs`, Python CLI (`phytoguarddl_client.py --engine`), zero cookies/login, and `6/6` HTTPS security headers.

---

## 2. Quick Start (Local CPU Server, Docker, or Split CPU + GPU)

### Step 1: Clone Repository
```bash
git clone https://github.com/lgi-cdfd/PhytoGuardDL.git
cd PhytoGuardDL
```

### Step 2: Download Trained Model Checkpoints & Benchmarks
Download the trained checkpoints from the permanent Zenodo archive (https://doi.org/10.5281/zenodo.25237769) or GitHub Releases into `models/`:
- `models/phytoguarddl_stress_defense_production_ensemble.pkl` (`1.70 GiB` / `1,737 MB`, Fast `496-D` engine)
- `models/phytoguarddl_cdhit40_deepfeat_1156d.pkl` (`8.97 MB`, Remote-Homolog `CD-HIT 40%` engine)
- `PhytoGuardDL_Supplementary_35_Benchmarks.zip` (all 35 supplementary benchmark & audit tables)

Verify integrity with `sha256sum -c CHECKSUMS.sha256`.

### Step 3: Run Locally or via Docker
```bash
# Native Python (CPU-only, ~4 GB RAM)
pip install -r requirements.txt
PORT=8000 ./start_server.sh

# Or Docker
docker build -t phytoguarddl:latest .
docker run -p 8000:8000 -v $(pwd)/models:/app/models phytoguarddl:latest
```

### Step 4: Programmatic Python CLI (All 3 Live Engines)
```bash
# 1. Default Fast 496-D CPU engine
python3 phytoguarddl_client.py --url https://phytoguarddl.cdfd.org.in --fasta examples/sample_proteins.fasta --out predictions_496d.tsv

# 2. Remote-Homolog CD-HIT 40% 1,156-D CPU engine (<70% divergent non-model crops)
python3 phytoguarddl_client.py --url https://phytoguarddl.cdfd.org.in --fasta examples/sample_proteins.fasta --engine cdhit40_1156d --threshold 0.60 --out predictions_cdhit40.tsv

# 3. Live NVIDIA A100 ESM-2 650M GPU engine (5,120-D multi-pool)
python3 phytoguarddl_client.py --url https://phytoguarddl.cdfd.org.in --fasta examples/sample_proteins.fasta --engine esm2_650m_gpu --threshold 0.60 --out predictions_esm2_gpu.tsv
```

---

## 3. Split-Node GPU Worker & Standalone ESM-2 Scripts (650M & 35M)

Institutions with an internal CUDA GPU node can optionally deploy the authenticated ESM-2 650M worker (`scripts/gpu_worker_esm2_650m.py`) and connect it to the public CPU web server via `PHYTOGUARD_GPU_URL` and `PHYTOGUARD_GPU_TOKEN` (with automatic CPU failover), or run standalone PLM benchmarks directly:

```bash
# Requires CUDA GPU (e.g., NVIDIA A100 / V100 / T4) + PyTorch + fair-esm
pip install torch fair-esm

# 1. Extract ESM-2 650M 5,120-D (Mean+Max+SD+Min) embeddings
python3 scripts/03_compute_multipool_esm2.py

# 2. Run CD-HIT 90%->40% ESM-2 (35M) + Conv2D + Multi-Feature 5-Fold/10-Fold CV benchmark
python3 scripts/17_esm2_conv2d_multifeature_cdhit_5fold_10fold.py
```

---

## 4. Citation & License

Released under the **MIT License** (`LICENSE`).  
If you use **PhytoGuardDL** in your research, please cite:

> Eerapagula R, Mahato AK (2026) *PhytoGuardDL: A Unified Two-Phase Deep Learning and Stacking Web Server for Plant Biotic Defense, Abiotic Stress, and Dual Crosstalk Gene Discovery.* Nucleic Acids Research (Web Server Issue, submitted). Permanent software & benchmark archive: https://doi.org/10.5281/zenodo.25237769.

```bibtex
@software{Eerapagula2026_PhytoGuardDL,
  author    = {Eerapagula, Ramesh and Mahato, Ajay Kumar},
  title     = {PhytoGuardDL: Unified Two-Phase Deep Learning and Ensemble Stacking Web Server for Plant Stress, Immunity, and Crosstalk Gene Discovery},
  year      = {2026},
  version   = {1.0.5},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25237769},
  url       = {https://doi.org/10.5281/zenodo.25237769}
}
```
