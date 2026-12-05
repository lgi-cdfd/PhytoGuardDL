"""
PhytoGuardDL Publication-Grade HTML & Vector PDF Report Generator
==================================================================
Generates clean, self-contained HTML dossiers and multi-page ReportLab
vector PDF analysis reports for single sequences and cohort batches.
"""
import datetime
import hashlib
import html
import io
import math
import re
import sys
from typing import Any, Dict, List

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfdoc
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Python 3.8 compatibility shim for ReportLab 4.4's md5(usedforsecurity=False)
if sys.version_info < (3, 9):
    def _compat_md5(data=b"", **_kwargs):
        return hashlib.md5(data)
    pdfdoc.md5 = _compat_md5

# Brand palette matching Scientific Light Maroon Edition
OBS_950 = colors.HexColor("#581322")
OBS_900 = colors.HexColor("#881337")
EMERALD = colors.HexColor("#9F1239")
EMERALD_DARK = colors.HexColor("#7F1D1D")
EMERALD_SOFT = colors.HexColor("#FFF5F6")
AZURE = colors.HexColor("#0284C7")
AZURE_SOFT = colors.HexColor("#F0F9FF")
VIOLET = colors.HexColor("#6D28D9")
VIOLET_SOFT = colors.HexColor("#F5F3FF")
GOLD = colors.HexColor("#B45309")
GOLD_SOFT = colors.HexColor("#FFFBEB")
CRIMSON = colors.HexColor("#DC2626")
IVORY = colors.HexColor("#FAF8F8")
BORDER = colors.HexColor("#E8DADC")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")

KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _axis_meta(record: Dict[str, Any], threshold: float):
    score = float(record.get("ensemble_score", 0.0) or 0.0)
    pred = str(record.get("prediction", ""))
    is_pos = score >= threshold if threshold is not None else ("NON-" not in pred and "BASAL" not in pred)
    axis = str(record.get("biological_axis", ""))
    if not is_pos:
        return False, "#475569", "#F1F5F9", colors.HexColor("#475569"), colors.HexColor("#F1F5F9")
    if "Crosstalk" in axis:
        return True, "#6D28D9", "#F5F3FF", VIOLET, VIOLET_SOFT
    if "Abiotic" in axis:
        return True, "#0369A1", "#F0F9FF", AZURE, AZURE_SOFT
    return True, "#881337", "#FFF5F6", EMERALD_DARK, EMERALD_SOFT


def _is_tier1(record: Dict[str, Any], threshold: float) -> bool:
    score = float(record.get("ensemble_score", 0.0) or 0.0)
    et_val = record.get("extratrees_score") if record.get("extratrees_score") is not None else record.get("esm2_score", 0.0)
    base = [
        float(record.get("mlp_score", 0.0) or 0.0),
        float(record.get("xgboost_score", 0.0) or 0.0),
        float(record.get("hgb_score", record.get("xgboost_score", 0.0)) or 0.0),
        float(et_val or 0.0),
        float(record.get("rf_score", 0.0) or 0.0),
    ]
    return score >= 0.85 and all(v >= threshold for v in base)


_KNOWN_UNIPROT = {
    "AT5G46330": "Q9FL28", "FLS2": "Q9FL28",
    "AT4G25480": "Q9M0L0", "DREB1A": "Q9M0L0", "CBF3": "Q9M0L0",
    "AT2G43790": "Q39026", "MPK6": "Q39026",
    "AT3G07040": "Q39214", "RPM1": "Q39214",
    "AT2G38470": "Q8S8P5", "WRKY33": "Q8S8P5",
    "AT3G12580": "Q9LHA8", "HSP70": "Q9LHA8",
    "AT2G01980": "Q9LKW9", "SOS1": "Q9LKW9",
    "AT5G47910": "Q9FIJ0", "RBOHD": "Q9FIJ0",
    "AT2G14610": "P33154", "PR1": "P33154",
    "AT5G20290": "Q93VG5", "RPS8A": "Q93VG5",
}


def _extract_db_links(name: str) -> List[tuple]:
    from urllib.parse import quote
    nm = str(name or "query").strip().lstrip(">")
    sp_m = re.match(r"^(?:sp|tr)\|([A-Z0-9]+)\|([A-Za-z0-9]+)(?:_[A-Za-z0-9]+)?", nm, re.I)
    tair_m = re.search(r"(AT[1-5MC]G\d{5})", nm, re.I)
    rice_rap_m = re.search(r"(Os\d{2}g\d{7})", nm, re.I)
    rice_loc_m = re.search(r"(LOC_Os\d{2}g\d{5})", nm, re.I)
    refseq_m = re.search(r"\b((?:NP|XP|WP|NM|XM|NC|NR|XR)_\d+(?:\.\d+)?)\b", nm, re.I)
    crop_m = re.search(r"(TraesCS[A-Za-z0-9]+|Zm00001[a-z]+\d+|Solyc\d{2}g\d+|Glyma\.\d{2}G\d+|Sobic\.\d{3}G\d+|HORVU[A-Za-z0-9.]+)", nm, re.I)
    uni_m = sp_m or re.search(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b", nm, re.I)
    tair = tair_m.group(1).upper() if tair_m else None
    rice = rice_rap_m.group(1) if rice_rap_m else (rice_loc_m.group(1) if rice_loc_m else None)
    refseq = refseq_m.group(1) if refseq_m else None
    crop = re.sub(r"\.\d+$", "", crop_m.group(1)) if crop_m else None
    raw_tok = (re.split(r"[\s|]+", nm)[0] if nm else "query") or "query"
    gene = sp_m.group(2) if sp_m else re.sub(r"\.\d+$", "", (refseq or rice or crop or raw_tok.split("_")[0] or raw_tok))
    uni = (uni_m.group(1).upper() if uni_m else None) or _KNOWN_UNIPROT.get(tair or "") or _KNOWN_UNIPROT.get(gene.upper())
    search_tok = tair or refseq or rice or crop or uni or gene
    has_public_id = bool(uni or tair or refseq or rice or crop)
    if not has_public_id:
        return [
            ("NCBI Plant BLASTp", "https://blast.ncbi.nlm.nih.gov/Blast.cgi?PROGRAM=blastp&PAGE_TYPE=BlastSearch&DATABASE=nr&ENTREZ_QUERY=txid33090%5BORGN%5D"),
            ("NCBI CDD", "https://www.ncbi.nlm.nih.gov/Structure/cdd/wrpsb.cgi"),
            ("UniProt BLAST", "https://www.uniprot.org/blast"),
            ("Foldseek / AlphaFold 3D", "https://search.foldseek.com/search"),
            ("Phytozome (150+ Plants)", "https://phytozome-next.jgi.doe.gov/blast-search"),
            ("InterProScan", "https://www.ebi.ac.uk/interpro/search/sequence/"),
        ]
    s_enc = quote(search_tok, safe="")
    links = []
    if uni:
        links.append((f"UniProtKB ({uni})", f"https://www.uniprot.org/uniprotkb/{quote(uni, safe='')}/entry"))
    else:
        links.append((f"UniProtKB ({search_tok})", f"https://www.uniprot.org/uniprotkb?query={s_enc}+AND+taxonomy_id:33090"))
    if tair:
        links.append((f"TAIR ({tair})", f"https://www.arabidopsis.org/locus?name={quote(tair, safe='')}"))
        plants_url = f"https://plants.ensembl.org/Arabidopsis_thaliana/Gene/Summary?g={quote(tair, safe='')}"
    elif rice_rap_m:
        plants_url = f"https://plants.ensembl.org/Oryza_sativa/Gene/Summary?g={quote(rice_rap_m.group(1), safe='')}"
    elif crop and re.match(r"^TraesCS", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Triticum_aestivum/Gene/Summary?g={quote(crop, safe='')}"
    elif crop and re.match(r"^Zm00001", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Zea_mays/Gene/Summary?g={quote(crop, safe='')}"
    elif crop and re.match(r"^Solyc", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Solanum_lycopersicum/Gene/Summary?g={quote(crop, safe='')}"
    elif crop and re.match(r"^Glyma\.", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Glycine_max/Gene/Summary?g={quote(crop, safe='')}"
    elif crop and re.match(r"^Sobic\.", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Sorghum_bicolor/Gene/Summary?g={quote(crop, safe='')}"
    elif crop and re.match(r"^HORVU", crop, re.I):
        plants_url = f"https://plants.ensembl.org/Hordeum_vulgare/Gene/Summary?g={quote(crop, safe='')}"
    else:
        plants_url = f"https://www.ebi.ac.uk/ebisearch/search?db=ensemblGenomes_gene&query={s_enc}"
    links.append((f"Ensembl Plants ({search_tok})", plants_url))
    if uni:
        links.append((f"AlphaFold 3D ({uni})", f"https://alphafold.ebi.ac.uk/entry/{quote(uni, safe='')}"))
    else:
        links.append(("AlphaFold 3D", f"https://alphafold.ebi.ac.uk/search/text/{s_enc}"))
    links.append(("STRING PPI", f"https://string-db.org/cgi/network?identifiers={s_enc}"))
    links.append(("NCBI Protein", f"https://www.ncbi.nlm.nih.gov/protein/?term={s_enc}"))
    return links


def _pdf_page_chrome(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(OBS_950)
    canvas.rect(0, h - 22 * mm, w, 22 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(16 * mm, h - 11.5 * mm, "PhytoGuardDL · Scientific Sequence Analysis Dossier")
    canvas.setFillColor(colors.HexColor("#FBCFE8"))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawRightString(w - 16 * mm, h - 11.5 * mm, "Two-Phase Plant Stress & Immunity")
    canvas.setFillColor(TEXT_MUTED)
    canvas.setFont("Helvetica", 8)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M UTC")
    canvas.drawString(16 * mm, 10 * mm, f"Generated {ts} · Two-Phase 496-D Stacking Ensemble Framework · MIT License")
    canvas.drawRightString(w - 16 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _build_pdf_consensus_drawing(record: Dict[str, Any], threshold: float) -> Drawing:
    d = Drawing(490, 140)
    d.add(Rect(0, 0, 490, 140, fillColor=IVORY, strokeColor=BORDER, strokeWidth=0.8, rx=6, ry=6))
    d.add(String(12, 123, f"Phase I Stacking Ensemble Consensus (Active Cutoff t = {threshold:.4f})", fontName="Helvetica-Bold", fontSize=9.5, fillColor=OBS_900))
    et_val = record.get("extratrees_score") if record.get("extratrees_score") is not None else record.get("esm2_score", 0.0)
    models = [
        ("Meta-Ensemble", float(record.get("ensemble_score", 0.0) or 0.0), OBS_900),
        ("Deep MLP", float(record.get("mlp_score", 0.0) or 0.0), VIOLET),
        ("XGBoost", float(record.get("xgboost_score", 0.0) or 0.0), EMERALD),
        ("HistGBM", float(record.get("hgb_score", record.get("xgboost_score", 0.0)) or 0.0), AZURE),
        ("ExtraTrees", float(et_val or 0.0), colors.HexColor("#0369A1")),
        ("Random Forest", float(record.get("rf_score", 0.0) or 0.0), GOLD),
    ]
    bar_x0, bar_w = 115, 305
    tx = bar_x0 + max(0.0, min(1.0, threshold)) * bar_w
    for idx, (label, val, col) in enumerate(models):
        y = 100 - idx * 17
        d.add(String(bar_x0 - 8, y + 3, label, textAnchor="end", fontName="Helvetica-Bold", fontSize=8, fillColor=TEXT_DARK))
        d.add(Rect(bar_x0, y, bar_w, 10, fillColor=colors.HexColor("#E5E3D8"), strokeWidth=0, rx=2, ry=2))
        fill_col = col if val >= threshold else colors.HexColor("#94A3B8")
        d.add(Rect(bar_x0, y, max(2, val * bar_w), 10, fillColor=fill_col, strokeWidth=0, rx=2, ry=2))
        d.add(String(bar_x0 + bar_w + 8, y + 3, f"{val:.4f}", fontName="Helvetica-Bold", fontSize=8, fillColor=TEXT_DARK))
    d.add(Line(tx, 10, tx, 114, strokeColor=CRIMSON, strokeWidth=1.4, strokeDashArray=[3, 2]))
    d.add(String(tx, 2, f"t={threshold:.3f}", textAnchor="middle", fontName="Helvetica-Bold", fontSize=7, fillColor=CRIMSON))
    return d


def _build_pdf_attr_drawing(record: Dict[str, Any]) -> Drawing:
    att = record.get("feature_attribution") or []
    d = Drawing(490, 126)
    d.add(Rect(0, 0, 490, 126, fillColor=IVORY, strokeColor=BORDER, strokeWidth=0.8, rx=6, ry=6))
    d.add(String(12, 110, "Counterfactual Feature-Block Attribution (Delta P on Meta-Ensemble)", fontName="Helvetica-Bold", fontSize=9.5, fillColor=OBS_900))
    if not att:
        d.add(String(245, 55, "Counterfactual ablation computed for single-sequence / small batch queries.", textAnchor="middle", fontSize=8.5, fillColor=TEXT_MUTED))
        return d
    mx = max([0.05] + [abs(float(a.get("delta_p", 0.0))) for a in att])
    zx, scale = 270, 145.0 / mx
    d.add(Line(zx, 14, zx, 100, strokeColor=colors.HexColor("#94A3B8"), strokeWidth=1.0))
    for i, a in enumerate(att[:5]):
        y = 84 - i * 17
        dp = float(a.get("delta_p", 0.0))
        w = max(2.0, abs(dp) * scale)
        x = zx if dp >= 0 else zx - w
        col = EMERALD if dp >= 0 else CRIMSON
        d.add(String(142, y + 3, str(a.get("group", "")), textAnchor="end", fontName="Helvetica-Bold", fontSize=8, fillColor=TEXT_DARK))
        d.add(Rect(x, y, w, 10, fillColor=col, strokeWidth=0, rx=2, ry=2))
        tx = zx + w + 5 if dp >= 0 else x - 5
        anch = "start" if dp >= 0 else "end"
        d.add(String(tx, y + 3, f"{dp:+.4f}", textAnchor=anch, fontName="Helvetica-Bold", fontSize=7.5, fillColor=col))
    return d


def _build_pdf_biophys_drawing(record: Dict[str, Any]) -> Drawing:
    seq = str(record.get("sequence", "")).upper()
    props = record.get("properties") or {}
    d = Drawing(490, 130)
    d.add(Rect(0, 0, 490, 130, fillColor=IVORY, strokeColor=BORDER, strokeWidth=0.8, rx=6, ry=6))
    # Left panel: Kyte-Doolittle 19-aa Hydropathy
    d.add(String(14, 114, "19-aa Kyte-Doolittle Hydropathy Track", fontName="Helvetica-Bold", fontSize=8.5, fillColor=AZURE))
    d.add(Rect(14, 20, 275, 86, fillColor=colors.white, strokeColor=BORDER, strokeWidth=0.6))
    d.add(Line(14, 63, 289, 63, strokeColor=colors.HexColor("#CBD5CE"), strokeWidth=0.7))
    d.add(Line(14, 80.2, 289, 80.2, strokeColor=CRIMSON, strokeWidth=0.8, strokeDashArray=[3, 2]))
    if len(seq) >= 19:
        L = len(seq)
        step = max(1, (L - 19) // 80)
        pts = []
        for pos in range(0, L - 18, step):
            seg = seq[pos : pos + 19]
            val = sum(KD_SCALE.get(ch, 0.0) for ch in seg) / len(seg)
            x = 14 + ((pos + 9.5) / L) * 275.0
            y = 63 + max(-4.0, min(4.0, val)) * 10.75
            pts.extend([x, y])
        if len(pts) >= 4:
            d.add(PolyLine(pts, strokeColor=AZURE, strokeWidth=1.5))
    d.add(String(14, 8, "N-term (aa 1)", fontSize=7, fillColor=TEXT_MUTED))
    d.add(String(289, 8, f"C-term (aa {len(seq)})", textAnchor="end", fontSize=7, fillColor=TEXT_MUTED))

    # Right panel: Uversky Charge-Hydropathy Plot
    d.add(String(312, 114, "Uversky (2000) C-H Phase Plot", fontName="Helvetica-Bold", fontSize=8.5, fillColor=VIOLET))
    d.add(Rect(312, 20, 162, 86, fillColor=colors.white, strokeColor=BORDER, strokeWidth=0.6))
    px = lambda H: 312 + ((max(0.25, min(0.75, H)) - 0.25) / 0.50) * 162.0
    py = lambda C: 20 + (max(0.0, min(0.25, C)) / 0.25) * 86.0
    x1, y1 = px(0.413), py(0.0)
    x2, y2 = px(0.503), py(2.785 * 0.503 - 1.151)
    d.add(Polygon([312, 106, x2, y2, x1, 20, 312, 20], fillColor=AZURE_SOFT, strokeWidth=0))
    d.add(Line(x1, y1, x2, y2, strokeColor=VIOLET, strokeWidth=1.3, strokeDashArray=[3, 2]))
    uh = float(props.get("uversky_hydropathy", 0.48) or 0.48)
    uc = float(props.get("uversky_charge", 0.02) or 0.02)
    qx, qy = px(uh), py(uc)
    d.add(Circle(qx, qy, 4.5, fillColor=GOLD, strokeColor=colors.white, strokeWidth=1.2))
    d.add(String(316, 94, "IDR Zone", fontSize=7, fontName="Helvetica-Bold", fillColor=AZURE))
    d.add(String(468, 26, "Ordered Fold", textAnchor="end", fontSize=7, fontName="Helvetica-Bold", fillColor=EMERALD_DARK))
    d.add(String(393, 8, f"<H>={uh:.3f}, |<R>|={uc:.3f}", textAnchor="middle", fontSize=7, fontName="Helvetica-Bold", fillColor=GOLD))
    return d


def _build_pdf_batch_hist_drawing(results: List[Dict[str, Any]], threshold: float) -> Drawing:
    d = Drawing(490, 120)
    d.add(Rect(0, 0, 490, 120, fillColor=IVORY, strokeColor=BORDER, strokeWidth=0.8, rx=6, ry=6))
    d.add(String(14, 104, f"Cohort Ensemble Score Histogram (n = {len(results)}, Cutoff t = {threshold:.4f})", fontName="Helvetica-Bold", fontSize=9.5, fillColor=OBS_900))
    bins = [0] * 10
    pos_bins = [0] * 10
    for r in results:
        sc = float(r.get("ensemble_score", 0.0) or 0.0)
        b = min(9, max(0, int(sc * 10)))
        bins[b] += 1
        if sc >= threshold:
            pos_bins[b] += 1
    max_b = max([2] + bins)
    for i in range(10):
        x = 34 + i * 43
        ht = (bins[i] / max_b) * 70.0
        hp = (pos_bins[i] / max_b) * 70.0
        d.add(Rect(x, 22, 32, ht, fillColor=colors.HexColor("#CBD5CE"), strokeWidth=0, rx=2, ry=2))
        if hp > 0:
            d.add(Rect(x, 22, 32, hp, fillColor=EMERALD, strokeWidth=0, rx=2, ry=2))
        d.add(String(x + 16, 10, f".{i}", textAnchor="middle", fontSize=7.5, fillColor=TEXT_DARK))
    tx = 34 + max(0.0, min(1.0, threshold)) * 430.0
    d.add(Line(tx, 20, tx, 95, strokeColor=CRIMSON, strokeWidth=1.5, strokeDashArray=[3, 2]))
    return d


def generate_pdf_report_bytes(payload: Dict[str, Any]) -> bytes:
    """Build a multi-section publication vector PDF report for single or batch runs."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=27 * mm,
        bottomMargin=16 * mm,
        title="PhytoGuardDL Analysis Report",
        author="PhytoGuardDL Web Server",
    )
    styles = getSampleStyleSheet()
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=OBS_900, spaceAfter=4)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, textColor=EMERALD_DARK, spaceBefore=10, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=13, textColor=TEXT_DARK)
    s_mono = ParagraphStyle("Mono", parent=styles["Code"], fontName="Courier", fontSize=7.5, leading=10, textColor=TEXT_DARK)
    s_cell = ParagraphStyle("Cell", parent=styles["BodyText"], fontName="Helvetica", fontSize=8, leading=10.5, textColor=TEXT_DARK)

    thr = float(payload.get("threshold", 0.3731) or 0.3731)
    results = payload.get("results")
    story: List[Any] = []

    if isinstance(results, list) and results:
        total = len(results)
        pos_list = [r for r in results if float(r.get("ensemble_score", 0.0) or 0.0) >= thr]
        tier1 = [r for r in pos_list if _is_tier1(r, thr)]
        biotic = sum(1 for r in pos_list if "Biotic" in str(r.get("biological_axis", "")))
        abiotic = sum(1 for r in pos_list if "Abiotic" in str(r.get("biological_axis", "")))
        dual = sum(1 for r in pos_list if "Crosstalk" in str(r.get("biological_axis", "")))

        story.append(Paragraph(f"PhytoGuardDL Cohort Screening Report ({total} Sequences)", s_h1))
        story.append(Paragraph(f"Evaluated at active threshold <b>t = {thr:.4f}</b>. {len(pos_list)} proteins crossed stress/defense threshold ({len(tier1)} unanimous Tier-1 Priority).", s_body))
        story.append(Spacer(1, 6))

        kpi_tbl = Table(
            [
                ["Total Screened", "Stress & Defense", "Biotic Axis", "Abiotic Axis", "Dual Crosstalk", "Tier-1 (5/5 >=0.85)"],
                [str(total), str(len(pos_list)), str(biotic), str(abiotic), str(dual), str(len(tier1))],
            ],
            colWidths=[81] * 6,
        )
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 1), (-1, 1), 11),
            ("BACKGROUND", (0, 1), (-1, 1), IVORY),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.6, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(kpi_tbl)
        story.append(Spacer(1, 8))
        story.append(_build_pdf_batch_hist_drawing(results, thr))
        story.append(Paragraph("Table 1. Ranked Cohort Screening Summary (Top 100 by Ensemble Score)", s_h2))

        sorted_res = sorted(results, key=lambda x: float(x.get("ensemble_score", 0.0) or 0.0), reverse=True)[:100]
        rows = [["Sequence ID", "Len", "Score", "Votes", "Axis Call", "Phase II Class", "Priority"]]
        for rec in sorted_res:
            is_pos, _, _, _, _ = _axis_meta(rec, thr)
            p2 = rec.get("phase2") or {}
            sc = float(rec.get("ensemble_score", 0.0) or 0.0)
            et_v = rec.get("extratrees_score") if rec.get("extratrees_score") is not None else rec.get("esm2_score", 0)
            base = [rec.get("mlp_score", 0), rec.get("xgboost_score", 0), rec.get("hgb_score", 0), et_v, rec.get("rf_score", 0)]
            votes = sum(1 for v in base if float(v or 0.0) >= thr)
            rows.append([
                Paragraph(_esc(str(rec.get("name", ""))[:42]), s_cell),
                str(rec.get("length", 0)),
                f"{sc:.4f}",
                f"{votes}/5",
                Paragraph(_esc(rec.get("biological_axis", "Basal") if is_pos else "Basal Control"), s_cell),
                Paragraph(_esc(p2.get("phase2_class", "Basal") if is_pos else "Housekeeping"), s_cell),
                "TIER-1" if (is_pos and _is_tier1(rec, thr)) else ("Positive" if is_pos else "Basal"),
            ])
        batch_tbl = Table(rows, colWidths=[125, 32, 44, 38, 86, 118, 47], repeatRows=1)
        batch_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, IVORY]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(batch_tbl)
        doc.build(story, onFirstPage=_pdf_page_chrome, onLaterPages=_pdf_page_chrome)
        return buf.getvalue()

    # Single-Protein Comprehensive Dossier
    r = payload.get("result") or payload
    is_pos, hex_col, _, col_obj, bg_obj = _axis_meta(r, thr)
    props = r.get("properties") or {}
    p2 = r.get("phase2") or {}
    st = r.get("stats") or {}
    sec = props.get("secondary_structure") or {}
    sc = float(r.get("ensemble_score", 0.0) or 0.0)
    base_list = [
        ("Deep MLP", "Neural (256-128-64)", float(r.get("mlp_score", 0.0) or 0.0)),
        ("XGBoost", "Gradient Boosted Trees", float(r.get("xgboost_score", 0.0) or 0.0)),
        ("HistGBM", "Histogram GBDT", float(r.get("hgb_score", r.get("xgboost_score", 0.0)) or 0.0)),
        ("ExtraTrees", "Randomized Splits", float((r.get("extratrees_score") if r.get("extratrees_score") is not None else r.get("esm2_score", 0.0)) or 0.0)),
        ("Random Forest", "Bootstrap Forest", float(r.get("rf_score", 0.0) or 0.0)),
    ]
    votes = sum(1 for _, _, v in base_list if v >= thr)
    mean_v = float(st.get("model_mean", sc) or sc)
    sd_v = max(1e-4, float(st.get("model_sd", 0.05) or 0.05))

    story.append(Paragraph(f"Single-Gene Analysis Report: {_esc(r.get('name', 'Query'))} ({r.get('length', 0)} aa)", s_h1))
    tr_info = r.get("translation_info")
    tr_str = (
        f" &nbsp;|&nbsp; <b>Source:</b> Translated CDS/mRNA (Frame {_esc(tr_info.get('frame'))}, {tr_info.get('nucleotide_bp')} bp → {tr_info.get('translated_aa')} aa)"
        if tr_info else ""
    )
    verdict_txt = (
        f"<b>Classification:</b> <font color='{hex_col}'>{_esc(r.get('prediction'))}</font> &nbsp;|&nbsp; "
        f"<b>Meta-Score:</b> {sc:.4f} (Cutoff t = {thr:.4f}) &nbsp;|&nbsp; "
        f"<b>Consensus:</b> {votes}/5 Models &nbsp;|&nbsp; "
        f"<b>Priority:</b> {'TIER-1 (5/5 >=0.85)' if (is_pos and _is_tier1(r, thr)) else _esc(r.get('confidence', 'HIGH'))}{tr_str}"
    )
    story.append(Paragraph(verdict_txt, s_body))
    story.append(Spacer(1, 5))

    # Statistical KPI Table
    kpi_single = Table(
        [
            ["Meta-Ensemble", "5-Model 95% CI", "Model Votes", "Bayes Factor", "Axis Entropy H", "Uversky Fold"],
            [
                f"{sc:.4f}",
                f"[{float(st.get('ci95_low', 0)):.2f}, {float(st.get('ci95_high', 0)):.2f}]",
                f"{votes} / 5 ({sc - thr:+.4f})",
                f"{float(st.get('llr_bits', 0)):+.2f} bits",
                f"{st.get('axis_entropy', 'N/A')}",
                str(props.get("disorder_status", "Ordered")).split()[0],
            ],
        ],
        colWidths=[81] * 6,
    )
    kpi_single.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.8),
        ("FONTSIZE", (0, 1), (-1, 1), 9.5),
        ("BACKGROUND", (0, 1), (-1, 1), bg_obj),
        ("TEXTCOLOR", (0, 1), (0, 1), col_obj),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_single)
    story.append(Spacer(1, 6))

    # Biological Interpretation & External Links
    links_html = " &nbsp;·&nbsp; ".join(f'<a href="{_esc(u)}" color="#0369A1"><u>{_esc(lbl)}</u></a>' for lbl, u in _extract_db_links(str(r.get("name", ""))))
    interp_box = Table(
        [[Paragraph(
            f"<b>Phase II Functional Decoding:</b> { _esc(p2.get('phase2_class', 'Basal Control')) } · "
            f"<b>Compartment:</b> {_esc(p2.get('subcellular_localization', 'Cytoplasmic'))} · "
            f"<b>Topology:</b> {_esc(p2.get('signal_peptide', 'None'))}, {_esc(p2.get('tm_helices', '0 TM'))}<br/>"
            f"<b>Hormone Signaling:</b> {_esc(p2.get('phytohormone_pathway', 'Housekeeping'))}<br/>"
            f"<b>Recommended Wet-Lab Assay:</b> {_esc(p2.get('recommended_assay', 'Targeted expression profiling.'))}<br/>"
            f"<b>External Databases:</b> {links_html}",
            s_body,
        )]],
        colWidths=[488],
    )
    interp_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg_obj),
        ("BOX", (0, 0), (-1, -1), 1.0, col_obj),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(interp_box)
    story.append(Spacer(1, 8))

    story.append(_build_pdf_consensus_drawing(r, thr))
    story.append(Spacer(1, 6))
    story.append(_build_pdf_attr_drawing(r))

    story.append(Paragraph("Table 1. Per-Model Stacking Consensus Matrix", s_h2))
    m_rows = [["Model Architecture", "Core Algorithm", "Raw Score", "Decision (at t)", "Margin (P - t)", "Z vs Mean"]]
    for m_name, arch, val in base_list:
        ok = val >= thr
        m_rows.append([m_name, arch, f"{val:.4f}", "POSITIVE" if ok else "BELOW", f"{val - thr:+.4f}", f"{(val - mean_v)/sd_v:+.2f} SD"])
    t_models = Table(m_rows, colWidths=[92, 130, 62, 74, 70, 60])
    t_models.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, IVORY]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_models)

    story.append(PageBreak())
    story.append(_build_pdf_biophys_drawing(r))

    story.append(Paragraph("Table 2. ExPASy / ProtParam Biophysical & Structural Profile", s_h2))
    b_rows = [
        ["Biophysical Property", "Measured Value", "Scale / Method", "Biological Interpretation"],
        ["Molecular Weight", f"{props.get('mw_kda', '—')} kDa", "Average Isotopic MW", str(p2.get("phase2_class", "Plant Protein"))],
        ["Isoelectric Point (pI)", f"{props.get('pi_est', '—')}", "EMBOSS 18-Step Bisection", "Acidic" if float(props.get("pi_est", 7) or 7) < 6.5 else "Neutral / Basic"],
        ["GRAVY Hydropathy", f"{props.get('gravy', '—')}", "Kyte-Doolittle Mean", "Hydrophobic / TM" if float(props.get("gravy", 0) or 0) > 0 else "Hydrophilic"],
        ["Uversky Phase (H, |R|)", f"<H>={props.get('uversky_hydropathy','—')} |R|={props.get('uversky_charge','—')}", "Uversky (2000)", str(props.get("disorder_status", "Ordered"))],
        ["Extinction Coeff e280", f"{props.get('ext_coeff_reduced', 0):,} / {props.get('ext_coeff_oxidized', 0):,}", "Pace et al. (1995) M-1cm-1", "Reduced / Oxidized cystine NanoDrop"],
        ["Aliphatic Idx & Cys%", f"{props.get('aliphatic_index', '—')} · Cys {props.get('cys_pct', '—')}%", "Ikai Thermostability", "Thermal stability & disulfide potential"],
        ["Secondary Structure", f"a {sec.get('alpha_helix_pct',0)}% · b {sec.get('beta_sheet_pct',0)}% · c {sec.get('random_coil_pct',0)}%", "Chou-Fasman Propensity", "Structural coil / helix / sheet split"],
    ]
    t_bio = Table(b_rows, colWidths=[110, 115, 115, 148])
    t_bio.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, IVORY]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_bio)

    mots = r.get("active_motifs") or {"biotic": [], "abiotic": []}
    doms = p2.get("domain_locations") or []
    story.append(Paragraph("Table 3. Conserved Channels, Domains, GO & KEGG Annotations", s_h2))
    chan_str = ", ".join([f"{m['name']} (x{m['hits']})" for m in mots.get("biotic", []) + mots.get("abiotic", [])]) or "None matched above baseline"
    dom_str = ", ".join([f"{d['domain_name']} ({d['start_res']}-{d['end_res']})" for d in doms]) or "No localized Pfam interval annotated"
    a_rows = [
        ["Annotation Category", "Identified Terms / Channels"],
        ["Active 52-D Channels", Paragraph(_esc(chan_str), s_cell)],
        ["Domain Coordinates", Paragraph(_esc(dom_str), s_cell)],
        ["Pfam Entries", Paragraph(_esc(", ".join(p2.get("pfam_domains", ["None"]))), s_cell)],
        ["Gene Ontology (QuickGO)", Paragraph(_esc(", ".join(p2.get("go_terms", ["Basal"]))), s_cell)],
        ["KEGG Pathways", Paragraph(_esc(", ".join(p2.get("kegg_pathways", ["None"]))), s_cell)],
    ]
    t_ann = Table(a_rows, colWidths=[125, 363])
    t_ann.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), OBS_900),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, IVORY]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_ann)

    seq_raw = str(r.get("sequence", ""))
    wrapped_seq = "<br/>".join(seq_raw[i : i + 78] for i in range(0, len(seq_raw), 78))
    story.append(Paragraph("Appendix A. Submitted Amino Acid Sequence (FASTA)", s_h2))
    story.append(Paragraph(f"&gt;{_esc(r.get('name','query'))}<br/>{wrapped_seq}", s_mono))

    doc.build(story, onFirstPage=_pdf_page_chrome, onLaterPages=_pdf_page_chrome)
    return buf.getvalue()


def generate_html_report(payload: Dict[str, Any]) -> str:
    """Build a standalone, printable scientific HTML dossier with embedded SVG charts & DB links."""
    thr = float(payload.get("threshold", 0.3731) or 0.3731)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    results = payload.get("results")

    css = """
    <style>
      body{font-family:'Plus Jakarta Sans',system-ui,-apple-system,sans-serif;background:#FAF8F8;color:#0F172A;margin:0;padding:24px;line-height:1.6}
      .shell{max-width:1040px;margin:0 auto;background:#fff;border:1px solid #E8DADC;border-radius:14px;overflow:hidden;box-shadow:0 10px 28px rgba(136,19,55,.08)}
      .hdr{background:linear-gradient(135deg,#FFFFFF,#FFF5F6);color:#0F172A;border-bottom:3px solid #881337;padding:24px 32px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px}
      .hdr h1{margin:0 0 4px 0;font-size:21px;color:#581322;font-family:'Fraunces',Georgia,serif}
      h3{font-family:'Fraunces',Georgia,serif;color:#581322}
      .hdr .sub{font-size:12px;color:#881337;font-family:monospace;font-weight:600}
      .print-btn{background:#881337;color:#fff;border:none;padding:8px 15px;border-radius:7px;font-weight:700;cursor:pointer;font-size:12.5px}
      .body{padding:26px 32px}
      .kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:16px 0}
      .kpi{background:#FAF8F8;border:1px solid #E8DADC;border-radius:8px;padding:10px 12px}
      .kpi .k{font-size:10px;font-weight:700;text-transform:uppercase;color:#475569;font-family:monospace}
      .kpi .v{font-size:15.5px;font-weight:700;color:#581322;margin:2px 0;font-family:monospace}
      .callout{border-radius:8px;padding:14px 16px;margin:14px 0;font-size:13.5px}
      .dbs{display:flex;flex-wrap:wrap;gap:7px;margin:12px 0}
      .db{padding:5px 11px;border-radius:6px;font-size:12px;font-weight:600;text-decoration:none;border:1px solid #E8DADC;color:#881337;background:#FFF5F6}
      .grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
      .panel{background:#FAF8F8;border:1px solid #E8DADC;border-radius:10px;padding:14px}
      .panel h3{margin:0 0 8px 0;font-size:14px;color:#581322}
      table{width:100%;border-collapse:collapse;margin:14px 0;font-size:12.5px}
      th{background:#881337;color:#fff;text-align:left;padding:8px 10px}
      td{border-bottom:1px solid #E8DADC;padding:8px 10px}
      tr:nth-child(even) td{background:#FAF8F8}
      pre.fasta{background:#F8FAFC;color:#0F172A;border:1px solid #CBD5E1;padding:14px;border-radius:8px;font-size:12px;white-space:break-spaces;word-break:break-all}
      @media print{body{background:#fff;padding:0}.shell{box-shadow:none;border:none}.print-btn{display:none}}
      @media (max-width:860px){.kpis,.grid2{grid-template-columns:1fr}}
    </style>"""

    if isinstance(results, list) and results:
        total = len(results)
        pos = [r for r in results if float(r.get("ensemble_score", 0.0) or 0.0) >= thr]
        tier1 = sum(1 for r in pos if _is_tier1(r, thr))
        bio = sum(1 for r in pos if "Biotic" in str(r.get("biological_axis", "")))
        abi = sum(1 for r in pos if "Abiotic" in str(r.get("biological_axis", "")))
        dual = sum(1 for r in pos if "Crosstalk" in str(r.get("biological_axis", "")))
        bins = [0] * 10
        pbins = [0] * 10
        for rec in results:
            sc = float(rec.get("ensemble_score", 0.0) or 0.0)
            b = min(9, max(0, int(sc * 10)))
            bins[b] += 1
            if sc >= thr:
                pbins[b] += 1
        maxb = max([2] + bins)
        bars_svg = "".join(
            f'<rect x="{34+i*36}" y="{118-(bins[i]/maxb)*90:.1f}" width="28" height="{(bins[i]/maxb)*90:.1f}" rx="3" fill="#CBD5E1"/>'
            f'<rect x="{34+i*36}" y="{118-(pbins[i]/maxb)*90:.1f}" width="28" height="{(pbins[i]/maxb)*90:.1f}" rx="3" fill="#881337"/>'
            f'<text x="{48+i*36}" y="132" font-size="9" text-anchor="middle" font-family="monospace">.{i}</text>'
            for i in range(10)
        )
        dots_svg = "".join(
            f'<circle cx="{44+float(((r.get("phase2") or {}).get("axis_probabilities") or {}).get("Biotic Defense",0))*350:.1f}" '
            f'cy="{120-float(((r.get("phase2") or {}).get("axis_probabilities") or {}).get("Abiotic Stress",0))*100:.1f}" r="4.5" '
            f'fill="{_axis_meta(r,thr)[1]}" opacity="0.88"/>'
            for r in results[:300]
        )
        rows_html = "".join(
            f"<tr><td><strong>{_esc(r.get('name'))}</strong></td><td>{r.get('length',0)}</td>"
            f"<td><strong style='color:{_axis_meta(r,thr)[1]}'>{float(r.get('ensemble_score',0)):.4f}</strong></td>"
            f"<td>{_esc(r.get('biological_axis','Basal') if _axis_meta(r,thr)[0] else 'Basal Control')}</td>"
            f"<td>{_esc((r.get('phase2') or {}).get('phase2_class','Basal'))}</td>"
            f"<td>{'TIER-1' if (_axis_meta(r,thr)[0] and _is_tier1(r,thr)) else ('Positive' if _axis_meta(r,thr)[0] else 'Basal')}</td></tr>"
            for r in sorted(results, key=lambda x: float(x.get("ensemble_score", 0.0) or 0.0), reverse=True)
        )
        return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><title>PhytoGuardDL Cohort Report</title>{css}</head>
        <body><div class="shell"><div class="hdr"><div><h1>PhytoGuardDL Cohort Screening Report ({total} Sequences)</h1>
        <div class="sub">Cutoff t = {thr:.4f} · Generated {ts}</div></div>
        <button class="print-btn" onclick="window.print()">Print / Save PDF</button></div>
        <div class="body"><div class="kpis">
          <div class="kpi"><div class="k">Total</div><div class="v">{total}</div></div>
          <div class="kpi"><div class="k">Positives</div><div class="v" style="color:#881337">{len(pos)}</div></div>
          <div class="kpi"><div class="k">Biotic</div><div class="v">{bio}</div></div>
          <div class="kpi"><div class="k">Abiotic</div><div class="v">{abi}</div></div>
          <div class="kpi"><div class="k">Dual Hub</div><div class="v">{dual}</div></div>
          <div class="kpi"><div class="k">Tier-1 (5/5)</div><div class="v" style="color:#D97706">{tier1}</div></div>
        </div>
        <div class="grid2">
          <div class="panel"><h3>Score Distribution Histogram</h3><svg viewBox="0 0 420 150" style="width:100%">{bars_svg}<line x1="{34+thr*360:.1f}" y1="14" x2="{34+thr*360:.1f}" y2="118" stroke="#DC2626" stroke-dasharray="4,3" stroke-width="1.8"/></svg></div>
          <div class="panel"><h3>Biotic vs Abiotic Decision Plane</h3><svg viewBox="0 0 420 150" style="width:100%"><rect x="44" y="14" width="350" height="106" fill="#fff" stroke="#DFDDD2"/>{dots_svg}<text x="219" y="138" text-anchor="middle" font-size="9">Biotic Prob (X) vs Abiotic Prob (Y)</text></svg></div>
        </div>
        <h3>Complete Ranked Screening Table</h3><table><thead><tr><th>Sequence ID</th><th>Len</th><th>Score</th><th>Axis Call</th><th>Function</th><th>Priority</th></tr></thead><tbody>{rows_html}</tbody></table>
        </div></div></body></html>"""

    # Single Protein HTML Dossier
    r = payload.get("result") or payload
    is_pos, hex_col, hex_bg, _, _ = _axis_meta(r, thr)
    props = r.get("properties") or {}
    p2 = r.get("phase2") or {}
    st = r.get("stats") or {}
    sec = props.get("secondary_structure") or {}
    sc = float(r.get("ensemble_score", 0.0) or 0.0)
    models = [
        ("Deep MLP", "Neural 256-128-64", float(r.get("mlp_score", 0.0) or 0.0), "#6D28D9"),
        ("XGBoost", "Gradient Boosted Trees", float(r.get("xgboost_score", 0.0) or 0.0), "#881337"),
        ("HistGBM", "Histogram GBDT", float(r.get("hgb_score", r.get("xgboost_score", 0.0)) or 0.0), "#9F1239"),
        ("ExtraTrees", "Randomized Splits", float((r.get("extratrees_score") if r.get("extratrees_score") is not None else r.get("esm2_score", 0.0)) or 0.0), "#0284C7"),
        ("Random Forest", "Bootstrap Forest", float(r.get("rf_score", 0.0) or 0.0), "#B45309"),
    ]
    votes = sum(1 for _, _, v, _ in models if v >= thr)
    mean_v = float(st.get("model_mean", sc) or sc)
    sd_v = max(1e-4, float(st.get("model_sd", 0.05) or 0.05))

    m_svg = "".join(
        f'<text x="115" y="{20+i*25}" text-anchor="end" font-size="11" font-weight="700">{n}</text>'
        f'<rect x="122" y="{10+i*25}" width="320" height="13" rx="3" fill="#DFDDD2"/>'
        f'<rect x="122" y="{10+i*25}" width="{max(2, v*320):.1f}" height="13" rx="3" fill="{c if v>=thr else "#94A3B8"}"/>'
        f'<text x="448" y="{20+i*25}" font-size="10.5" font-family="monospace">{v:.4f}</text>'
        for i, (n, _, v, c) in enumerate(models)
    ) + f'<line x1="{122+thr*320:.1f}" y1="4" x2="{122+thr*320:.1f}" y2="136" stroke="#DC2626" stroke-dasharray="4,3" stroke-width="1.8"/>'

    att = r.get("feature_attribution") or []
    mx = max([0.05] + [abs(float(a.get("delta_p", 0.0))) for a in att])
    att_svg = "".join(
        f'<text x="165" y="{24+i*26}" text-anchor="end" font-size="10.5" font-weight="700">{_esc(a["group"])}</text>'
        f'<rect x="{260 if float(a["delta_p"])>=0 else 260-max(2,(abs(float(a["delta_p"]))/mx)*190):.1f}" y="{13+i*26}" width="{max(2,(abs(float(a["delta_p"]))/mx)*190):.1f}" height="13" rx="3" fill="{"#881337" if float(a["delta_p"])>=0 else "#64748B"}"/>'
        f'<text x="{266+max(2,(abs(float(a["delta_p"]))/mx)*190) if float(a["delta_p"])>=0 else 254-max(2,(abs(float(a["delta_p"]))/mx)*190):.1f}" y="{24+i*26}" text-anchor="{"start" if float(a["delta_p"])>=0 else "end"}" font-size="10" font-family="monospace">{float(a["delta_p"]):+.4f}</text>'
        for i, a in enumerate(att)
    ) + '<line x1="260" y1="8" x2="260" y2="144" stroke="#94A3B8"/>'

    m_rows = "".join(
        f"<tr><td><strong>{n}</strong></td><td>{arch}</td><td><code>{v:.4f}</code></td>"
        f"<td><strong>{'POSITIVE' if v>=thr else 'BELOW'}</strong></td>"
        f"<td><code>{v-thr:+.4f}</code></td><td><code>{(v-mean_v)/sd_v:+.2f} SD</code></td></tr>"
        for n, arch, v, _ in models
    )
    db_html = "".join(f'<a class="db" href="{_esc(u)}" target="_blank" rel="noopener">{_esc(lbl)} ↗</a>' for lbl, u in _extract_db_links(str(r.get("name", ""))))
    mots = r.get("active_motifs") or {"biotic": [], "abiotic": []}
    chan_rows = "".join(
        f"<tr><td><strong>{_esc(m['name'])}</strong></td><td>{ax}</td><td>×{m['hits']}</td></tr>"
        for ax, lst in [("Biotic Defense", mots.get("biotic", [])), ("Abiotic Stress", mots.get("abiotic", []))] for m in lst
    ) or "<tr><td colspan='3'>No 52-D stress/defense motif channel matched above baseline.</td></tr>"

    tr_info = r.get("translation_info")
    tr_html = (
        f" · CDS Auto-ORF Frame {_esc(tr_info.get('frame'))} ({tr_info.get('nucleotide_bp')} bp → {tr_info.get('translated_aa')} aa)"
        if tr_info else ""
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><title>PhytoGuardDL Dossier — {_esc(r.get('name'))}</title>{css}</head>
    <body><div class="shell"><div class="hdr"><div>
      <h1>{_esc(r.get('name'))} ({r.get('length',0)} aa)</h1>
      <div class="sub">Verdict: {_esc(r.get('prediction'))} · Cutoff t = {thr:.4f} · {ts}{tr_html}</div>
    </div><button class="print-btn" onclick="window.print()">Print / Save PDF</button></div>
    <div class="body">
      <div class="kpis">
        <div class="kpi"><div class="k">Meta-Score</div><div class="v" style="color:{hex_col}">{sc:.4f}</div></div>
        <div class="kpi"><div class="k">5-Model 95% CI</div><div class="v">[{float(st.get('ci95_low',0)):.2f}, {float(st.get('ci95_high',0)):.2f}]</div></div>
        <div class="kpi"><div class="k">Votes</div><div class="v">{votes} / 5</div></div>
        <div class="kpi"><div class="k">Bayes Factor</div><div class="v">{float(st.get('llr_bits',0)):+.2f} b</div></div>
        <div class="kpi"><div class="k">Uversky Fold</div><div class="v" style="font-size:13px">{_esc(str(props.get('disorder_status','Ordered')).split()[0])}</div></div>
        <div class="kpi"><div class="k">EMBOSS pI</div><div class="v">{props.get('pi_est','—')}</div></div>
      </div>
      <div class="callout" style="background:{hex_bg};border-left:4px solid {hex_col};">
        <strong>Biological Decoding:</strong> {_esc(p2.get('phase2_class','Basal Control'))} · <strong>Localization:</strong> {_esc(p2.get('subcellular_localization','Cytoplasmic'))} · <strong>Pathway:</strong> {_esc(p2.get('phytohormone_pathway','Housekeeping'))}<br/>
        <strong>Recommended Wet-Lab Validation:</strong> {_esc(p2.get('recommended_assay','Targeted expression assay.'))}
      </div>
      <div class="dbs">{db_html}</div>
      <div class="grid2">
        <div class="panel"><h3>Phase I 5-Model Consensus (Cutoff {thr:.4f})</h3><svg viewBox="0 0 510 146" style="width:100%">{m_svg}</svg></div>
        <div class="panel"><h3>Counterfactual Feature-Block Attribution (ΔP)</h3><svg viewBox="0 0 510 150" style="width:100%">{att_svg}</svg></div>
      </div>
      <h3>Table 1. Per-Model Quantitative Evidence Matrix</h3>
      <table><thead><tr><th>Predictor</th><th>Architecture</th><th>Score</th><th>Decision</th><th>Margin (P − t)</th><th>Z vs Mean</th></tr></thead><tbody>{m_rows}</tbody></table>
      <h3>Table 2. Matched 52-D Stress &amp; Defense Channels</h3>
      <table><thead><tr><th>Channel Signature</th><th>Pathway Axis</th><th>Hits</th></tr></thead><tbody>{chan_rows}</tbody></table>
      <h3>Table 3. ExPASy / ProtParam &amp; Structural Biophysics</h3>
      <table><tbody>
        <tr><td><strong>MW / GRAVY / Aliphatic</strong></td><td>{props.get('mw_kda','—')} kDa · GRAVY {props.get('gravy','—')} · Aliphatic {props.get('aliphatic_index','—')}</td></tr>
        <tr><td><strong>Extinction Coeff ε₂₈₀</strong></td><td>Reduced {props.get('ext_coeff_reduced',0):,} / Oxidized {props.get('ext_coeff_oxidized',0):,} M⁻¹cm⁻¹</td></tr>
        <tr><td><strong>Secondary Structure Split</strong></td><td>α-Helix {sec.get('alpha_helix_pct',0)}% · β-Sheet {sec.get('beta_sheet_pct',0)}% · Coil {sec.get('random_coil_pct',0)}%</td></tr>
        <tr><td><strong>Pfam / GO / KEGG</strong></td><td>{_esc(', '.join(p2.get('pfam_domains',[])))} | {_esc(', '.join(p2.get('go_terms',[])))} | {_esc(', '.join(p2.get('kegg_pathways',[])))}</td></tr>
      </tbody></table>
      <h3>Submitted Sequence (FASTA)</h3>
      <pre class="fasta">&gt;{_esc(r.get('name','query'))}\n{_esc(r.get('sequence',''))}</pre>
      <div style="margin-top:20px;padding-top:12px;border-top:1px solid #E8DADC;font-size:11.5px;color:#64748B;">PhytoGuardDL · Research Team: Ramesh Eerapagula (Research Scholar) &amp; Dr. Ajay Kumar Mahato (Staff Scientist &amp; Group Head) · LGI, BRIC-CDFD, Hyderabad · https://phytoguarddl.cdfd.org.in</div>
    </div></div></body></html>"""
