"""Exercise the studio with frozen local evidence and temporary ledger records."""
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from frontend import serve, studio
from evaluation.analyze import SNAP, read


class StudioTests(unittest.TestCase):
    def test_preset(self):
        options = studio.defaults()
        self.assertEqual(studio.configuration(options), read(studio.CONFIG))
        options.update(initial=17, extra=5, requests=100)
        cfg = studio.configuration(options)
        self.assertEqual(list(cfg["citation_sampling"]["strata_quotas"].values()), [6, 6, 5])
        self.assertEqual(cfg["citation_sampling"]["max_supplement_pairs_per_work"], 5)
        self.assertEqual(cfg["budget"]["max_llm_requests"], 100)
        for change in (dict(requests=0), dict(start=2028), dict(initial=True),
                       dict(extra=21), dict(cutoff="2026-02-30"), dict(config="/tmp")):
            with self.assertRaises(ValueError):
                studio.configuration({**options, **change})

    def test_custom(self):
        seed = dict(mode="custom", name="俞凯", affiliation="上海交通大学",
                    homepage="https://www.cs.sjtu.edu.cn/jiaoshiml/yukai.html", focus="语音")
        cfg = studio.configuration(seed)
        self.assertEqual(cfg["preset_kind"], "zero_config_scholar_seed")
        self.assertEqual(cfg["research_field_hint"], "语音")
        # Optional homepage, http:// university homepage, and optional ORCID / author_id
        minimal_cfg = studio.configuration(dict(mode="custom", name="陈露", affiliation="上海交通大学",
                                                orcid="https://orcid.org/0000-0002-7102-9826", author_id="A12345"))
        self.assertEqual(minimal_cfg["official_homepage"], "https://openalex.org")
        self.assertEqual(minimal_cfg["orcid"], "0000-0002-7102-9826")
        self.assertEqual(minimal_cfg["candidate_author_id"], "A12345")
        http_cfg = studio.configuration({**seed, "homepage": "http://faculty.example.edu.cn/profile.html"})
        self.assertEqual(http_cfg["official_homepage"], "http://faculty.example.edu.cn/profile.html")
        for change in (dict(name=" "), dict(homepage="file:///tmp"), dict(homepage="http://localhost:8000"),
                       dict(orcid="invalid-orcid"), dict(author_id="W12345"), dict(output_root="/tmp")):
            with self.assertRaises(ValueError):
                studio.configuration({**seed, **change})

    def test_published_only(self):
        r = studio.detail("example", SNAP)
        self.assertEqual(len(r["works"]), 3)
        self.assertEqual(len(r["items"]), 72)
        self.assertEqual(len(r["events"]), 156)
        self.assertEqual(r["stats"]["deduplicated_citing_works"], 45)
        self.assertEqual(r["stats"]["readable_fulltext_works"], 36)
        self.assertEqual(r["stats"]["substantive_usage_or_reuse_works"], 9)
        self.assertEqual(r["tier12"], 10)
        self.assertTrue(r["rule"])
        for sidecar in ("impact.json", "exploration.json", "acquisition.json", "ecosystem.json"):
            self.assertIn(sidecar, r["files"])
        self.assertEqual(r["impact"]["counts"]["all"]["tier12"], 10)
        self.assertEqual(r["impact"]["counts"]["strict"]["tier12"], 7)
        self.assertFalse(r["one_hop"]["included_in_metrics"])
        self.assertEqual(r["one_hop"]["summary"]["works"], 9)
        self.assertEqual(r["one_hop"]["summary"]["tier12"], 2)
        self.assertEqual(r["acquisition"]["literature_types"], dict(research=41, survey=3, monograph=1))
        links = {v["edge"] for v in r["items"] if v["action"]}
        self.assertEqual(links, {e["edge_id"] for e in r["edges"] if e["binding"] == "bound"})
        for i in r["items"]:
            self.assertTrue(all(k in r["evidence"] for k in i["refs"]))
            if i["sentiment"] == "positive":
                self.assertTrue(any(i["basis"] in r["evidence"][k]["quote"] for k in i["refs"]))

    def test_catalog_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            copy = root / SNAP.parent.parent.name / "agent" / SNAP.name
            shutil.copytree(SNAP, copy, ignore=shutil.ignore_patterns("report.pdf"))
            self.assertEqual(len(list(studio.catalog(root))), 1)
            self.assertNotIn("report.pdf", studio.summary("frozen", copy)["files"])
            (copy / "events.json").write_text("{}")
            with self.assertRaises(ValueError):
                studio.detail("frozen", copy)
            m = read(copy / "manifest.json")
            m["files"]["../other"] = {}
            (copy / "manifest.json").write_text(json.dumps(m))
            self.assertEqual(list(studio.catalog(root)), [])

    def test_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            path = root / "test/study.sqlite3"
            self.assertEqual(studio.progress("test", root), {})
            self.assertFalse(path.exists())
            conn = sqlite3.connect(path)
            self.addCleanup(conn.close)
            conn.executescript("""
                CREATE TABLE budget_ledger(study_id,used_requests,used_fulltext_fetches);
                INSERT INTO budget_ledger VALUES ('test',9,2);
                CREATE TABLE llm_requests(study_id,role,status,updated_at);
                INSERT INTO llm_requests VALUES ('test','review','completed',3);
                CREATE TABLE records(study_id,kind,payload_json,updated_at);
            """)
            plan = dict(sampling_plans={"work": dict(initial_sample=[1, 2], supplement_sample=[3])},
                        supplement_decided=True)
            outcome = dict(edge=dict(citing_work_id="W42", access="ok", review_status="completed"),
                           events=[dict(action="search_paper", reason="private")])
            conn.executemany("INSERT INTO records VALUES ('test',?,?,1)",
                             [("frozen_sampling_state", json.dumps(plan)), ("edge_outcome", json.dumps(outcome))])
            conn.commit()
            progress = studio.progress("test", root)
            self.assertEqual((progress["done"], progress["total"], progress["used_requests"]), (1, 3, 9))
            self.assertNotIn("private", str(progress))
            self.assertEqual(progress["recent"][0]["actions"], ["search_paper"])

    def test_result_switch_after_live_job_without_network(self):
        # Exercise the handoff only. No model invocation or new study on disk.
        with patch.dict(serve.STATE, busy=True), patch.object(serve, "run_cli") as cli, \
                patch.object(studio, "catalog", return_value=[("old", SNAP), ("fresh", Path("/tmp/new/agent/snap_run"))]), \
                patch.object(studio, "detail") as detail:
            serve.execute_job("live", studio.configuration(studio.defaults()), "new")
            self.assertEqual(cli.call_count, 2)
            self.assertIn("--validate-input-only", cli.call_args_list[0].args[0])
            self.assertTrue(cli.call_args_list[0].args[1])
            self.assertIn("new", cli.call_args_list[1].args[0])
            self.assertFalse(serve.STATE["busy"])
            self.assertEqual(serve.STATE["result"], "fresh")
            detail.assert_called_once()
