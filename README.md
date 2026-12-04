<div align="center">

# PhytoGuardDL

**Unified Two-Phase Deep Learning & Stacking Web Server for Plant Biotic Defense, Abiotic Stress & Dual Crosstalk Gene Discovery**

[![Web Server](https://img.shields.io/badge/Web%20Server-phytoguarddl.cdfd.org.in-581322?style=for-the-badge)](https://phytoguarddl.cdfd.org.in)
[![License: MIT](https://img.shields.io/badge/License-MIT-881337?style=for-the-badge)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-0284C7?style=for-the-badge)](https://www.python.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Container%20Ready-0F766E?style=for-the-badge)](Dockerfile)
[![REST API](https://img.shields.io/badge/REST%20API-FastAPI-6D28D9?style=for-the-badge)](phytoguarddl_client.py)
[![BRIC-CDFD](https://img.shields.io/badge/LGI-BRIC--CDFD%20Hyderabad-334155?style=for-the-badge)](https://www.cdfd.org.in)

</div>

---

## Overview

**PhytoGuardDL** ([https://phytoguarddl.cdfd.org.in](https://phytoguarddl.cdfd.org.in)) is a freely accessible, open-source two-phase deep learning and stacking ensemble web server, REST API, and containerized standalone tool for genome-wide prediction and functional decoding of **plant biotic defense**, **abiotic stress**, and **dual stress-defense crosstalk** genes across land plants.

- **No Login, No Registration, Zero Tracking Cookies** — Free for academic and non-commercial use under the [MIT License](LICENSE).
- **Two-Phase Architecture:**
  - **Phase I:** Calibrated 5-model stacking meta-ensemble (Deep MLP `256 -> 128`, XGBoost, HistGBM, ExtraTrees, Random Forest; L2 Logistic Meta-LR at locked decision threshold `t = 0.3731`, AUROC `0.9708`, AUPRC `0.9587`, ECE `0.0056`) operating on deterministic 496-D multi-scale sequence, 52 curated biotic/abiotic motif channel, and 24 biophysical descriptors.
  - **Phase II:** 3-axis biological decoding (`Biotic Defense`, `Abiotic Stress`, `Dual Crosstalk`), domain coordinate mapping, 19-aa Kyte-Doolittle hydropathy and Uversky charge-hydropathy profiling, counterfactual feature attribution, and publication-ready vector SVG / 600 DPI figure exports.

---

## Quick Start

### 1. Web Server (No Installation Required)
Access the interactive web portal directly at **[https://phytoguarddl.cdfd.org.in](https://phytoguarddl.cdfd.org.in)**:
- **Single Sequence & Pairwise Comparison (`A vs B`)** with live interactive 4-tab workbench and Vector PDF/HTML reports
- **Live Accession Resolver** supporting UniProtKB, TAIR AGI loci, plant gene symbols, and NCBI Protein/Nucleotide IDs (with automatic 6-frame ATG ORF translation for CDS/mRNA)
- **Batch FASTA & Whole-Proteome Upload** (up to 50,000 sequences with async job queue and bookmarkable URLs) exporting 33-column CSV/TSV, Tier-1 Priority TSV, FASTA, and JSON

### 2. Automated Python REST API Client
Run predictions programmatically from any machine without external dependencies (Python standard library only):
```bash
# Check server status
python phytoguarddl_client.py --health

# Predict a single protein sequence
python phytoguarddl_client.py --sequence "MNSFSAFSEMFGSDYEPQGGDYCPTLATSCPKKPAGRKKFRETRHPIYRGVRQRNSGKWVSEVREPNKKTRIWLGTFQTAEMAARAHDVAALALRGRSACLNFADSAWRLRIPESTCAKDIQKAAAEAALAFQDEMCDATTDHGFDMEETLVEAIYTAEQSENAFYMHDEAMFEMPSLLANMAEGMLLPLPSVQWNHNHEVDGDDDDVSLWSY" --name "DREB1A_AT4G25480"

# Batch predict from sample multi-FASTA and save parsed TSV
python phytoguarddl_client.py --fasta examples/sample_proteins.fasta --out predictions.tsv
```

### 3. Standalone Docker / Podman Container (Cross-Platform)
```bash
git clone https://github.com/lgi-cdfd/PhytoGuardDL.git
cd PhytoGuardDL

# Place production model weights (phytoguarddl_stress_defense_production_ensemble.pkl) in models/
docker build -t phytoguarddl .
docker run -p 8000:8000 phytoguarddl
```

### 4. Native Python Installation
```bash
pip install -r requirements.txt
python webserver/server_phytoguarddl.py --host 0.0.0.0 --port 8000
```

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `webserver/server_phytoguarddl.py` | FastAPI production web server, OpenAPI REST API, live accession resolver, and security middleware |
| `webserver/PhytoGuardDL.html` | Interactive web portal, 4-tab prediction workbench, interactive Benchmarks & Documentation, and 600 DPI SVG studio |
| `webserver/report_builder.py` | Vector PDF and standalone HTML report generator |
| `webserver/phytoguarddl_story.gif` | High-definition mechanistic overview animation |
| `scripts/04_extract_stress_defense_pfam_channels.py` | Deterministic 496-D sequence, motif channel, and biophysical feature extractor |
| `phytoguarddl_client.py` | Zero-dependency Python REST API command-line client |
| `examples/sample_proteins.fasta` | Curated multi-axis sample FASTA (Biotic, Abiotic, Dual Crosstalk, Control) |
| `Dockerfile` & `requirements.txt` | Cross-platform container and Python dependency specification |
| `CITATION.cff` & `LICENSE` | Machine-readable citation metadata and MIT open-source license |

---

## Research Team & Contact

**Research Team:** **Ramesh Eerapagula** (Research Scholar) & **Dr. Ajay Kumar Mahato** (Staff Scientist & Group Head)  
**Laboratory of Genome Informatics (LGI)**, BRIC – Centre for DNA Fingerprinting and Diagnostics (CDFD), Hyderabad 500039, Telangana, India.

For technical inquiries or collaborations, contact: `akmlgi2021@gmail.com`
