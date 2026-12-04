# NAR Web Server Issue — Pre-Submission 1-Page Summary Proposal

**Email To:** `ds.narwbsrv@gmail.com`  
**Attachment:** Strictly 1-Page PDF (copy the boxed proposal below into a clean single-page PDF)  
**Pre-Flight Live Deployment Requirements:** Ensure your public HTTPS URL (e.g., `https://phytoguarddl.cdfd.org.in`), GitHub repository, and permanent Zenodo/Figshare release DOI are reachable 24/7 on port 443 before emailing.

---

## Single-Page Proposal Draft

**Title:** PhytoGuardDL: Unified Two-Phase Deep Learning Web Server for Biotic Defense, Abiotic Stress, and Dual Crosstalk Gene Discovery in Plants  
**Authors:** Ramesh Eerapagula, Ajay Kumar Mahato\* (`akmlgi2021@gmail.com`)  
**Affiliations:** Laboratory of Genome Informatics, Centre for DNA Fingerprinting and Diagnostics, Hyderabad 500039, India  
**Live URL (Login-Free HTTPS):** `https://phytoguarddl.cdfd.org.in`  
**Code & Archive DOI:** `https://github.com/lgi-cdfd/PhytoGuardDL` · `[INSERT ZENODO DOI PRIOR TO SEND]`  
**Keywords:** Plant immunity; Abiotic stress; Biotic–abiotic crosstalk; Stacking ensemble; Web server  
**Publication Status:** New web server (no prior publication; not a prior rejected NAR submission or update < 2 years).

### Biological Motivation & Gap
Conventional plant gene annotators either inspect static Pfam domain matches (achieving only **13.76% sensitivity** and **0.5670 AUROC** across `73,928` held-out test proteins) or remain restricted to canonical intracellular NLR/PRR *R*-genes (e.g., PRGminer: **48.0% accuracy** and **8.0% abiotic sensitivity** on a 150-gene Arabidopsis benchmark). Moreover, existing servers neither separate **Biotic Defense** from **Abiotic Stress** and convergent **Dual Crosstalk** signaling hubs (`MPK6`, `WRKY33`, `RBOHD`), nor accept coding transcript/CDS sequences for automated genome-to-function interpretation.

### Inputs, Processing & Outputs
- **Inputs:** Protein FASTA, **coding DNA/mRNA FASTA (automatic Frame +1 CDS or longest 6-frame ORF translation `>= 30 aa`)**, TAIR/UniProt/NCBI accession resolution, side-by-side **Pairwise Comparison (`A vs B`)**, and whole-proteome batch FASTA up to **50,000 sequences** via asynchronous background queueing (`> 1,000` seqs at **228.1 seq/s**, ~3.7 min for 50k sequences; zero registration/cookies; 1-click examples `FLS2`, `DREB1A`, `MPK6`, `5-Gene Cohort`).
- **Two-Phase Engine:** Phase I runs a calibrated 5-model stacking meta-learner (`Deep MLP`, `XGBoost`, `HistGBM`, `ExtraTrees`, `Random Forest` + Logistic Meta-Learner, `t = 0.3731`) over a deterministic 496-D sequence, 52-Pfam-channel, and biophysical representation (`0.9708` held-out AUROC, ECE `0.0056`; `0.7990` mean 13-species LOSO AUROC). Phase II resolves biological axes, counterfactual `ΔP` feature-block ablation, Uversky (2000) disorder phase, EMBOSS pI/GRAVY/ε₂₈₀ biophysics, GO/KEGG/InterPro/TAIR/AlphaFold DB links, vector SVG figures, 33-column CSV/TSV, and downloadable multi-page Vector PDF and standalone HTML dossiers.
- **Validation & Comparative Edge:** Beats `52-Pfam` scanning (+40.3 AUROC), outperforms `PRGminer` (`99.33%` vs. `48.0%` acc; `86.0%` zero-Arabidopsis LOSO), enriches stress-induced DEGs across **6/6 independent NCBI GEO transcriptomes** (`q <= 2.1e-4`), and our offline comparative GPU hybrid (`ESM-2 + SVM + Conv2D + DIAMOND`) improves divergent **CD-HIT 40%** sensitivity from `57.33%` (DIAMOND alone) to `77.18%` (`0.8740` AUROC).

**Maintenance Commitment:** Freely available under the MIT License with institutional maintenance guaranteed for **at least 5 years**.
