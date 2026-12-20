"""Check the formal study, the shared samples and dashboard links."""
from collections import Counter
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .build import build
else:
    from build import build


class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            html = Path(tmp) / "index.html"
            build(html)
            page = html.read_text(encoding="utf-8")
        cls.dashboard = json.loads(page.split('id="formalData">')[1].split("</script>")[0])
        cls.groups = json.loads(page.split('id="dataset">')[1].split("</script>")[0])
        cls.papers = [p for g in cls.groups for p in g["papers"]]

    def test_totals(self):
        self.assertEqual([len(g["papers"]) for g in self.groups], [25, 25, 25])
        self.assertEqual(len({p["id"] for p in self.papers}), 75)
        self.assertEqual(sum(bool(p["snippets"]) for p in self.papers), 64)
        self.assertEqual(sum(len(p["snippets"]) for p in self.papers), 149)
        self.assertEqual(sum(len(p.get("excluded", [])) for p in self.papers), 53)
        self.assertFalse(any(p["pending"] for p in self.papers))

    def test_locations(self):
        for p in self.papers:
            for c in p["snippets"]:
                self.assertEqual(c["citing_id"], p["id"])
                self.assertTrue(p["checked_url"].startswith("https://"))
                self.assertGreater(c["page"], 0)
                self.assertIn(c["marker"], c["snippet"])

    def test_qwen(self):
        paper = next(p for p in self.papers if p["id"] == "W4409051416")
        self.assertEqual(len(paper["excluded"]), 7)
        self.assertEqual([(c["page"], c["reference_label"]) for c in paper["snippets"]],
                         [(13, "2024c"), (13, "2024c")])

    def test_agent_and_reader(self):
        records = self.dashboard["evidence"]
        events = self.dashboard["run"]["events"]
        self.assertEqual(len(records), 233)
        self.assertEqual(sum(r["kind"] == "body" for r in records.values()), 126)
        self.assertEqual(len({r["display_id"] for r in records.values()}), 233)
        self.assertEqual({r["edge_id"] for r in self.dashboard["rows"]}, {e["edge_id"] for e in events})
        self.assertEqual(len(events), 156)
        self.assertEqual([e["action"] for e in events if 150 <= e["sequence"] <= 155],
                         ["bind_target_reference", "search_paper", "submit_findings",
                          "read_pages", "submit_findings", "l4_falsification"])
        for row in self.dashboard["rows"]:
            self.assertEqual(len(row["dates"]), int(row["access"] == "ok"))
            for key in row["dates"]:
                self.assertEqual(records[key]["work_id"], row["wid"])
            for c in row["claims"]:
                for key in c["limiting_evidence_ids"]:
                    self.assertEqual(records[key]["work_id"], row["wid"])
        self.assertFalse(any("view" in r for r in records.values()))
        self.assertTrue(self.dashboard["run"]["selection"]["exploratory_disclosure"])

    def test_flow_counts_and_coverage(self):
        rows = self.dashboard["rows"]
        stats = self.dashboard["stats"]
        self.assertEqual(len({r["wid"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["k"] for r in rows), {0: 15, 1: 15, 2: 15})
        self.assertEqual(Counter(c["action"] for r in rows for c in r["claims"]), {
            "adopt": 4, "extend": 2, "reuse_resource": 4, "background": 26, "compare": 16, "mention": 4,
        })
        self.assertEqual(sum(r["used"] for r in rows), 9)
        self.assertEqual(sum(r["tier12"] for r in rows), 10)
        self.assertEqual((stats["used_works"], stats["tier12_works"], stats["strict_tier12"]), (9, 10, 7))
        self.assertEqual(sum(r["binding"] == "bound" for r in rows), 36)
        for row in rows:
            self.assertEqual(row["access"] == "ok", row["binding"] == "bound")
            self.assertEqual(bool(row["claims"]), row["binding"] == "bound")
            self.assertEqual(row["used"], any(c["action"] in {"adopt", "extend", "reuse_resource"}
                                              for c in row["claims"]))
            self.assertEqual(row["tier12"], row["used"] or row["positive"])

    def test_case_and_scholar_links(self):
        records = self.dashboard["evidence"]
        names, papers, positive, tier12_notable = set(), set(), set(), set()
        for row in self.dashboard["rows"]:
            for claim in row["claims"]:
                self.assertTrue(any(records[key]["kind"] == "body" for support in claim["support_sets"]
                                    for key in support))
            for person in row["people"]:
                self.assertEqual({records[key]["kind"] for key in person["evidence_ids"]},
                                 {"byline", "date", "honor"})
                if row["overlap"] == "self_citation" or person["temporal_relation"] != "prior_or_concurrent":
                    continue
                names.add(person["person_name"])
                papers.add(row["wid"])
                if any(c["sentiment"] == "positive" for c in row["claims"]):
                    positive.add(row["wid"])
                if row["tier12"]:
                    tier12_notable.add(row["wid"])
        self.assertEqual((len(names), len(papers), len(positive), len(tier12_notable)), (6, 10, 1, 2))

    def test_scored_sample_is_separate_and_reconciles(self):
        score = self.dashboard["stats"]["benchmark"]
        papers = self.dashboard["labPapers"]
        self.assertEqual([p["index"] for p in papers], list(range(1, 28)))
        self.assertEqual(sum(p["status"] == "ok" for p in papers), 19)
        self.assertEqual(sum(score["actions"].values()), 37)
        self.assertEqual(score["actions"]["background"], 20)
        self.assertTrue(all(set(p) == {"index", "title", "work", "status"} for p in papers))
        self.assertEqual(set(score["groups"]), {"D", "E1", "E2"})
        for group in score["groups"].values():
            counts = group["counts"]
            self.assertEqual(len(counts), len(papers))
            self.assertEqual([v is not None for v in counts], [p["status"] == "ok" for p in papers])
            gold, pred, hits, grounded = map(sum, zip(*(x for x in counts if x)))
            self.assertEqual((gold, hits, grounded), (37, group["action"]["tp"], group["evidence"]["tp"]))
            self.assertEqual(pred, hits + group["action"]["fp"])
            self.assertEqual(pred, grounded + group["evidence"]["fp"])
            self.assertLessEqual(group["strict"]["tp"], grounded)
            self.assertEqual(counts[7][0], 0)
            self.assertEqual(counts[19][0], 1)

    def test_recovery_breakdown(self):
        stats = self.dashboard["stats"]
        self.assertEqual(len(stats["recovery"]), 4)
        for i, arm in enumerate(stats["arms"]):
            self.assertEqual(sum(case["recovered"][i] for case in stats["recovery"]),
                             arm["effective_evidence_recovered_count"])

    def test_discovery_scopes(self):
        d = self.dashboard["exploration"]
        self.assertEqual((len(d["confirmed"]), len(d["held"])), (47, 3))
        self.assertEqual([d[k]["citations"] for k in ("actual", "baseline")], [1612, 1712])
        self.assertEqual([d[k]["directions"] for k in ("actual", "baseline")], [3, 2])
        self.assertEqual(sum(w.get("rank", 99) <= 2 for w in d["confirmed"]), 6)
        self.assertEqual(Counter(r["stage"] for r in d["pool"]), {"initial": 36, "extra": 9, "reserve": 226})
        self.assertEqual([x["bound"] for x in d["profile"]], [15, 9, 12])
        self.assertEqual([x["extra_bound"] for x in d["profile"]], [3, 2, 2])
        self.assertNotIn("review", self.dashboard["stats"])

    def test_extra_reading_is_disjoint(self):
        data = self.dashboard["exploration"]["pool"]
        reserve = {(r["k"], r["wid"]) for r in data if r["stage"] == "reserve"}
        formal = {r["wid"] for r in self.dashboard["rows"]}
        extra = [r for k, g in enumerate(self.groups) for r in g["papers"]
                 if (k, r["id"]) in reserve and r["snippets"]]
        self.assertFalse(formal.intersection(r["id"] for r in extra))
        self.assertEqual((len(extra), sum(len(r["snippets"]) for r in extra)), (41, 91))

    def test_separate_sampling_config(self):
        d = self.dashboard["exploration"]
        for key, maximum in (("sampling", 15), ("expanded", 25)):
            cfg = d[key]
            self.assertEqual(sum(cfg["strata_quotas"].values()), cfg["initial_pairs_per_work"])
            self.assertEqual(cfg["initial_pairs_per_work"] + cfg["max_supplement_pairs_per_work"], maximum)

    def test_no_false_overlay(self):
        from frontend.reader import compact, rectangles
        self.assertEqual(compact("Ofﬁce-Tools"), "officetools")
        text = "abcdefabcdef"
        mapping = text, [(i, 0, i + 1, 1) for i in range(len(text))], 12, 1
        self.assertEqual(rectangles(mapping, "abc"), [])
        self.assertEqual(rectangles(mapping, "missing"), [])
        self.assertEqual(len(rectangles(mapping, "cdefab")), 1)

    def test_report_delivery_and_original_links(self):
        from evaluation.analyze import SNAP
        files = self.dashboard["run"]["files"]
        for name in ("report.pdf", "report.html"):
            self.assertTrue(files[name].endswith(f"/v5-final/{name}"))
        for name in ("impact.json", "exploration.json",
                     "acquisition.json", "ecosystem.json"):
            self.assertTrue(files[name].endswith(f"/{SNAP.name}/{name}"))
        records = self.dashboard["evidence"].values()
        originals = {v["work_id"]: v["source_url"] for v in records if v["kind"] == "work_contribution"}
        self.assertEqual(originals, {g["seed"]["id"]: g["seed"]["pdf_url"] for g in self.groups})

    def test_graph_edges(self):
        records = self.dashboard["evidence"]
        eligible = []
        for r in self.dashboard["rows"]:
            members = [p for p in r["people"] if p["temporal_relation"] == "prior_or_concurrent"
                       and r["overlap"] != "self_citation"]
            self.assertEqual(bool(members), r["notable"])
            for person in members:
                self.assertEqual(r["binding"], "bound")
                byline = next(records[k] for k in person["evidence_ids"] if records[k]["kind"] == "byline")
                self.assertEqual(byline["work_id"], r["wid"])
                eligible.append((r["wid"], person["person_name"], r["tier12"]))
        self.assertEqual(len(set(eligible)), 10)
        self.assertEqual(sum(u for _, _, u in eligible), 2)
        self.assertEqual(Counter(p for _, p, _ in eligible)["Jinyu Li"], 3)

    def test_interactive_explorer_matches_evidence_and_decisions(self):
        evidence = self.dashboard["evidence"]
        ids = {e["display_id"]: k for k, e in evidence.items()}
        cap = next(r for r in self.dashboard["rows"] if r["wid"] == "W7164819714")
        s2sql = next(r for r in self.dashboard["rows"] if r["wid"] == "W4221161254")
        self.assertFalse(cap["extra"])
        self.assertTrue(s2sql["extra"])
        self.assertEqual(sum(r["extra"] for r in self.dashboard["rows"]), 9)
        for code, row, phrase in [("[E113]", cap, "state-of-the-art NAR method"),
                                  ("[E231]", cap, "F5-TTS"),
                                  ("[E020]", s2sql, "the SOTA model LGESQL + ELECTRA")]:
            ev = evidence[ids[code]]
            self.assertEqual(ev["work_id"], row["wid"])
            self.assertIn(phrase, ev["quote"])
        fellow = next(p for p in cap["people"] if ids["[E187]"] in p["evidence_ids"])
        self.assertIn(ids["[E132]"], fellow["evidence_ids"])
        self.assertEqual(fellow["temporal_relation"], "prior_or_concurrent")
        events = self.dashboard["run"]["events"]
        self.assertEqual([e["action"] for e in events if e["edge_id"] == cap["edge_id"]],
                         ["bind_target_reference", "search_paper", "submit_findings",
                          "l4_falsification", "online_honor_verification"])
        review = [e for e in events if e["edge_id"] == s2sql["edge_id"]]
        self.assertIn("l4_evaluation_gate_downgrade", review[-1]["reason"])

    def test_v32_structured_sidecars(self):
        impact = self.dashboard["impact"]
        self.assertEqual(impact["counts"]["all"]["tier12"], 10)
        self.assertEqual(impact["counts"]["strict"]["tier12"], 7)
        one_hop = self.dashboard["one_hop"]
        self.assertFalse(one_hop["included_in_metrics"])
        self.assertEqual(one_hop["summary"]["works"], 9)
        self.assertEqual(one_hop["summary"]["readable"], 9)
        self.assertEqual(one_hop["summary"]["tier12"], 2)
        self.assertEqual(one_hop["summary"]["claims"], 9)
        self.assertEqual(len(one_hop["evidence"]), 28)
        self.assertEqual(one_hop["evidence"][0]["display_id"], "[X001]")
        self.assertEqual(one_hop["evidence"][-1]["display_id"], "[X028]")
        self.assertEqual(one_hop["retraction"], dict(results_tested=9, triggers_fired=9))
        acq = self.dashboard["acquisition"]
        self.assertEqual(acq["failure_reasons"], dict(no_authorized_open_pdf_link=6, non_open_or_paywalled_source_url=3))
        self.assertEqual(acq["literature_types"], dict(research=41, survey=3, monograph=1))
        self.assertEqual((acq["formal_edges"], acq["exploratory_edges"]), (45, 9))

    def test_stream_matches_verified_papers(self):
        rows = {row["edge_id"]: row for row in self.dashboard["rows"]}
        events = self.dashboard["run"]["events"]
        steps = [e for e in events if rows[e["edge_id"]]["binding"] == "bound"]
        self.assertEqual(len(steps), 147)
        self.assertEqual(len(set(e["edge_id"] for e in steps)), 36)
        for edge_id, row in rows.items():
            actions = [e["action"] for e in events if e["edge_id"] == edge_id]
            if row["binding"] != "bound":
                self.assertEqual(actions, ["acquire_unavailable"])
                continue
            self.assertEqual(actions[0], "bind_target_reference")
            self.assertIn("submit_findings", actions)
            for e in steps:
                if e["edge_id"] == edge_id and e["action"] == "l4_falsification":
                    self.assertTrue(any("claim=" + c["claim_id"] + " " in e["reason"]
                                        for c in row["claims"]))
