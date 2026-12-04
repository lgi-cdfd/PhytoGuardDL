# PhytoGuardDL — Plant Stress, Immunity & Crosstalk Web Server

**Two-Phase Deep Learning and Ensemble Stacking Web Server for Plant Biotic Defense, Abiotic Stress, and Dual Crosstalk Gene Discovery**

Prepared for *Nucleic Acids Research* (Web Server Issue) publication in a sober **Scientific Light Maroon** palette.

## Quick Launch
```bash
cd application
PORT=8000 ./start_server.sh
```
Open `http://localhost:8000` (OpenAPI Swagger docs at `http://localhost:8000/docs`).

## Key Features & Navigation Pages
- **Overview (`/`):** Maroon-accented scientific daylight hero, dual interactive visualizer (`3-Axis Map` | `Mechanism GIF`), animated mechanistic workflow figure (`/phytoguarddl_story.gif`, `/phytoguarddl_logo.gif`), 496-D feature taxonomy, and plant subcellular signaling cutaway.
- **Predict (`/prediction`):** Calibrated 5-model stacking ensemble (`Deep MLP`, `XGBoost`, `HistGBM`, `ExtraTrees`, `Random Forest` + Logistic Meta-Learner; default `t = 0.3731`), live cutoff dock, counterfactual `ΔP` ablation, ProtParam biophysics, Uversky (2000) disorder classification, and up to 50,000-protein cohort screening.
- **Compare (`/compare`):** Side-by-side Pairwise Mechanistic Comparator (`A vs B`) with overlaid 5-model consensus radar, Phase II axis divergence bars, and quantitative delta table (`Δ(A−B)`).
- **Methods (`/methods`):** Explicit separation of the Live 496-D CPU Server Engine vs. Offline GPU ESM-2 650M Hybrid & CD-HIT 90%→40% CNN+SVM+DIAMOND pipelines and OrthoFinder crosstalk rules.
- **Benchmarks (`/validation`):** Multi-tier evaluation covering 5-fold CV (`0.9610`), held-out 20% test (`0.9777` / `0.9708` Prod / `0.9911` ESM-2), 150-gene Arabidopsis qRT-PCR vs PRGminer (`99.33%` vs `48.0%`), 6 NCBI GEO transcriptomes (BH-FDR up to `3.75×` / `5.07×`), AlphaFold v6 pLDDT validation, and 13-species crop discovery.
- **Documentation (`/guide`):** Illustrated 4-tab tutorial, statistical equations, 33-column output schema, and publication exports (Vector PDF & Standalone HTML dossiers, 600 DPI figures, SVG/PNG/CSV/TSV).
- **API & CLI (`/standalone`) & Contact (`/contact`):** FastAPI JSON endpoints, `phytoguarddl_client.py`, Docker recipe, and manuscript correspondence.
