"""Automated API & Scientific Contract Tests for PhytoGuardDL v3.0.0-Maroon."""
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "webserver"))

import server_phytoguarddl as srv  # noqa: E402


class PhytoGuardDLAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats_file = REPO_ROOT / "webserver" / "usage_stats.json"
        cls.orig_stats = cls.stats_file.read_text(encoding="utf-8") if cls.stats_file.exists() else None
        cls.client = TestClient(srv.app)

    @classmethod
    def tearDownClass(cls):
        if cls.orig_stats is not None:
            cls.stats_file.write_text(cls.orig_stats, encoding="utf-8")
        elif cls.stats_file.exists():
            cls.stats_file.unlink()

    def test_health_and_server_info(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["version"], "3.0.0-Maroon")
        self.assertEqual(data["max_batch_sequences"], 50000)

        r2 = self.client.get("/api/server-info")
        self.assertEqual(r2.status_code, 200)
        self.assertIn("capabilities", r2.json())

        # Ensure removed dead prototype routes return 404
        self.assertEqual(self.client.get("/design1").status_code, 404)

    def test_cds_auto_translation_dreb1a(self):
        cds_path = REPO_ROOT / "examples" / "sample_cds_dreb1a.fasta"
        fasta_txt = cds_path.read_text(encoding="utf-8")
        r = self.client.post("/api/predict", json={"sequence": fasta_txt, "name": "DREB1A_CDS", "threshold": 0.3731})
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertIn("Nucleotide", d.get("input_molecule", ""))
        self.assertIsNotNone(d.get("translation_info"))
        self.assertGreaterEqual(d["length"], 210)
        p2 = d.get("phase2") or {}
        # Ensure clean Phase II schema without legacy NLR/ESM-2 stubs
        self.assertNotIn("multitask_heads", p2)
        self.assertNotIn("immune_circuit_mapping", p2)
        dom_names = " ".join(x["domain_name"] for x in p2.get("domain_locations", []))
        self.assertIn("AP2 / DREB", dom_names)

    def test_five_gene_cohort_scientific_contract(self):
        cohort_path = REPO_ROOT / "examples" / "sample_proteins.fasta"
        r = self.client.post("/api/batch", json={"fasta": cohort_path.read_text(encoding="utf-8"), "threshold": 0.3731})
        self.assertEqual(r.status_code, 200)
        res = {item["name"].split("_")[0]: item for item in r.json()["results"]}
        self.assertEqual(set(res.keys()), {"FLS2", "SOS1", "MPK6", "RPM1", "YLS8"})
        self.assertEqual(res["FLS2"]["biological_axis"], "Biotic Defense")
        self.assertEqual(res["RPM1"]["biological_axis"], "Biotic Defense")
        self.assertEqual(res["SOS1"]["biological_axis"], "Abiotic Stress")
        self.assertEqual(res["MPK6"]["biological_axis"], "Dual Crosstalk (Biotic + Abiotic)")
        self.assertEqual(res["YLS8"]["biological_axis"], "Basal Control")
        self.assertLess(res["YLS8"]["ensemble_score"], 0.20)

    def test_downloads_and_reports(self):
        for ep in ["/download/sample/protein", "/download/sample/cds", "/download/sample/cohort", "/download/python-client"]:
            r = self.client.get(ep)
            self.assertEqual(r.status_code, 200)
            self.assertGreater(len(r.content), 100)

        cds_path = REPO_ROOT / "examples" / "sample_cds_dreb1a.fasta"
        pred = self.client.post("/api/predict", json={"sequence": cds_path.read_text(encoding="utf-8")}).json()
        pdf_r = self.client.post("/api/report/pdf", json={"result": pred, "threshold": 0.3731})
        self.assertEqual(pdf_r.status_code, 200)
        self.assertTrue(pdf_r.content.startswith(b"%PDF"))

    def test_cdhit40_remote_homolog_engine_and_paralog_advisory(self):
        # Verify remote-homolog CD-HIT 40% 1,156-D + RBF-SVM endpoint and paralog advisory
        cohort_path = REPO_ROOT / "examples" / "sample_proteins.fasta"
        r = self.client.post("/api/batch", json={
            "fasta": cohort_path.read_text(encoding="utf-8"),
            "threshold": 0.3731,
            "engine": "cdhit40_1156d",
        })
        self.assertEqual(r.status_code, 200)
        res = {item["name"].split("_")[0]: item for item in r.json()["results"]}
        self.assertEqual(res["FLS2"]["engine"], "cdhit40_1156d")
        self.assertEqual(res["FLS2"]["stats"]["total_models"], 4)
        self.assertGreater(res["FLS2"]["ensemble_score"], 0.65)
        self.assertLess(res["YLS8"]["ensemble_score"], 0.20)
        self.assertIn("paralog_advisory", res["MPK6"]["phase2"])

    def test_cdhit40_default_threshold_and_cli_download(self):
        # Verify omitted threshold locks to 0.6000 for cdhit40_1156d and 0.3731 for fast_496d
        cds_path = REPO_ROOT / "examples" / "sample_cds_dreb1a.fasta"
        fasta_txt = cds_path.read_text(encoding="utf-8")
        r_cd = self.client.post("/api/predict", json={"sequence": fasta_txt, "name": "DREB1A_CD", "engine": "cdhit40_1156d"})
        self.assertEqual(r_cd.status_code, 200)
        self.assertAlmostEqual(r_cd.json()["threshold"], 0.6000, places=4)
        r_fast = self.client.post("/api/predict", json={"sequence": fasta_txt, "name": "DREB1A_FAST", "engine": "fast_496d"})
        self.assertEqual(r_fast.status_code, 200)
        self.assertAlmostEqual(r_fast.json()["threshold"], 0.3731, places=4)
        cli_txt = self.client.get("/download/python-client").text
        self.assertIn("--engine", cli_txt)
        self.assertIn("--threshold", cli_txt)
        self.assertIn("cdhit40_1156d", cli_txt)


if __name__ == "__main__":
    unittest.main()
