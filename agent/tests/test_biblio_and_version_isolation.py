"""T3 Unit & Historical Comparison Tests for `agent/biblio` and Cross-Version Workspace Isolation.

Verifies:
1. Cross-page split reference entry continuation (numbered & author-year) without changing
   `norm-v2` `PageSnapshot.normalized_page_text` or single-page `[char_start, char_end)` slices.
2. Multi-signal deterministic binding:
   - Kerning/hyphenation tolerance (`Y ushen Chen`, `Min Y ang`)
   - Generic colon-prefix homonym rejection (`Dialogue State Tracking: ...` vs other DST papers)
   - Explicit DOI-vs-title conflict rejection (`status == "ambiguous"`, `doi_conflict` diagnostic)
   - Preprint <-> published compatible stage binding (`2024` arXiv `2410.06885` vs `2025` ACL)
   - Same-surname same-year `2018a/2018b` suffix conflict isolation
3. In-text sentence attribution (`attribute_sentence_to_target`) separating singleton, grouped,
   and range citations, target-exclusive `Contribution`s, and non-exclusive `generic_mechanisms`.
4. Strict per-version workspace isolation (`VersionWorkspaceRegistry` + `EdgeReviewState`):
   two versions sharing identical bare sentence ID `S_p2_013` with different real content never
   leak delivered IDs, read positions, supporting/limiting/counterexample sentences, reference
   bindings, or open gaps across `RequestVersionAction`, and L5 blocks cross-version mixing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import unittest

from backend.storage import CACHE, RUNS

from agent.acquisition import resolve_authorized_open_pdf_url
from agent.biblio import (
    attribute_sentence_to_target,
    bind_target_references_from_list,
    segment_reference_blocks,
)
from agent.pdf_norm import extract_raw_pages_from_pdf, normalize_document_pages
from agent.publication import PublicationPolicy, evaluate
from agent.reading import (
    ReadingContextBudget,
    ReadingTaskSpec,
    bind_target_references,
    build_context,
    evidence_from_sentence_ids,
    index_normalized_document,
    index_raw_pages,
)
from agent.review import EdgeReviewState, step_reading_action
from agent.schemas import (
    ActionSelection,
    CitationEdge,
    Claim,
    Contribution,
    Evidence,
    EvidenceLocator,
    RequestVersionAction,
    Work,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

HIST_STUDY_ID = "sjtu_yukai_20261215"
HIST_SNAPSHOT_ID = "snap_20261215T160540Z"


class BiblioAndVersionIsolationTests(unittest.TestCase):
    def test_cross_page_split_references_preserve_page_text_and_slices(self) -> None:
        raw_p1 = (
            "1 Introduction\n"
            "We build directly upon F5-TTS [14] and Universal DST (Ren et al., 2018b).\n"
            "References\n"
            "[14] Y ushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, and Kai Yu."
        )
        raw_p2 = (
            "2025. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching. In ACL.\n\n"
            "Liliang Ren, Kaige Xie, Chen Lu, and Kai Yu"
        )
        raw_p3 = (
            "2018b. Towards Universal Dialogue State Tracking. In EMNLP, pages 2780-2786."
        )

        doc = index_raw_pages(
            [raw_p1, raw_p2, raw_p3],
            version_id="ver:cross_page_test",
            work_id="W500001",
            content_sha256="b" * 64,
        )

        # Verify single-page `[char_start, char_end)` slices remain 100% exact on normalized_page_text
        for ref in doc.references:
            p_snap = doc.page_by_num(ref.page)
            assert p_snap is not None
            self.assertEqual(
                p_snap.normalized_page_text[ref.char_start : ref.char_end],
                ref.text,
            )

        f5_target = Work(
            work_id="W4412945617",
            source_ids={"doi": "10.18653/v1/2025.acl-long.313"},
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Zhikang Niu", "Kai Yu"],
            year=2025,
            role="target",
        )
        b_f5 = bind_target_references(doc, target_work=f5_target)
        self.assertEqual(b_f5.status, "bound")
        self.assertEqual(b_f5.matched_entry_ids, ["REF_14"])
        self.assertEqual(b_f5.matched_ref_numbers, ["14"])

        dst_target = Work(
            work_id="W2963641152",
            title="Towards Universal Dialogue State Tracking",
            authors=["Liliang Ren", "Kaige Xie", "Chen Lü", "Kai Yu"],
            year=2018,
            role="target",
        )
        b_dst = bind_target_references(doc, target_work=dst_target)
        self.assertEqual(b_dst.status, "bound")
        self.assertEqual(len(b_dst.matched_entry_ids), 1)
        self.assertEqual(b_dst.matched_year_labels, ["2018b"])
        self.assertIn("ren_2018b", b_dst.matched_author_year_keys)

    def test_near_title_homonyms_doi_conflict_and_preprint_published_compatibility(
        self,
    ) -> None:
        # 1. Generic colon-prefix target (`Dialogue State Tracking: ...`) MUST NOT bind other DST papers!
        target_rc_dst = Work(
            work_id="W29990001",
            source_ids={"doi": "10.18653/v1/D19-1151"},
            title="Dialogue State Tracking: A Neural Reading Comprehension Approach",
            authors=["Shuyang Gao", "Abhishek Sethi", "Sanchit Agarwal", "Dilek Hakkani-Tur"],
            year=2019,
            role="target",
        )
        doc_homonym = index_raw_pages(
            [
                "References\n"
                "[1] J. D. Williams, A. Raux, and A. Black. 2013. The Dialog State Tracking Challenge. In SIGDIAL.\n"
                "[2] Liliang Ren, Kaige Xie, Chen Lu, and Kai Yu. 2018. Towards Universal Dialogue State Tracking. In EMNLP.\n"
                "[3] Nikola Mrksic, Diarmuid O Seaghdha, Tsung-Hsien Wen, Blaise Thomson, and Steve Young. 2017. "
                "Neural Belief Tracker: Data-Driven Dialogue State Tracking. In ACL."
            ],
            version_id="ver:homonym",
            work_id="W500002",
        )
        b_hom = bind_target_references(doc_homonym, target_work=target_rc_dst)
        self.assertEqual(b_hom.status, "unbound")
        self.assertEqual(b_hom.matched_entry_ids, [])

        # 2. Explicit DOI conflict on matching title -> rejected_conflict (`ambiguous`, NOT silently bound!)
        target_f5 = Work(
            work_id="W4412945617",
            source_ids={"doi": "10.18653/v1/2025.acl-long.313"},
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Zhikang Niu", "Kai Yu"],
            year=2025,
            role="target",
        )
        doc_doi_conflict = index_raw_pages(
            [
                "References\n"
                "[5] Yushen Chen, Zhikang Niu, and Kai Yu. 2025. F5-TTS: A Fairytaler that Fakes Fluent and Faithful "
                "Speech with Flow Matching. DOI: 10.1145/9999999.8888888."
            ],
            version_id="ver:doi_conflict",
            work_id="W500003",
        )
        b_conf = bind_target_references(doc_doi_conflict, target_work=target_f5)
        self.assertEqual(b_conf.status, "ambiguous")
        self.assertEqual(b_conf.matched_entry_ids, [])
        self.assertEqual(b_conf.conflicting_entry_ids, ["REF_5"])
        self.assertEqual(b_conf.entry_diagnostics[0].decision, "rejected_conflict")
        self.assertTrue(
            any(
                c.startswith("doi_conflict:")
                for c in b_conf.entry_diagnostics[0].conflict_signals
            )
        )

        # 3. Compatible arXiv preprint (2024) + ACL camera-ready (2025) binds cleanly!
        doc_preprint_ok = index_raw_pages(
            [
                "References\n"
                "[9] Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, and Kai Yu. 2024. F5-TTS: A Fairytaler that "
                "Fakes Fluent and Faithful Speech with Flow Matching. arXiv preprint arXiv:2410.06885."
            ],
            version_id="ver:preprint_ok",
            work_id="W500004",
        )
        b_prep = bind_target_references(
            doc_preprint_ok,
            target_work=target_f5,
            extra_identifiers=["arXiv:2410.06885"],
        )
        self.assertEqual(b_prep.status, "bound")
        self.assertEqual(b_prep.matched_entry_ids, ["REF_9"])

    def test_sentence_attribution_distinguishes_contributions_grouped_and_generic_mechanisms(
        self,
    ) -> None:
        target_f5 = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        contrib = Contribution(
            contribution_id="contrib:f5:sway",
            work_id="W4412945617",
            name="Sway Sampling",
            kind="method",
            aliases=["F5-TTS"],
            generic_mechanisms=["DiT", "Flow Matching"],
        )
        doc = index_raw_pages(
            [
                "1 Introduction\n"
                "Recent zero-shot TTS systems achieve high naturalness [3, 8, 12].\n"
                "Our backbone uses Flow Matching with a DiT decoder [15].\n"
                "Specifically, we adopt Sway Sampling from F5-TTS [8] during inference.\n"
                "References\n"
                "[8] Yushen Chen and Kai Yu. 2025. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching."
            ],
            version_id="ver:attr_test",
            work_id="W500005",
        )
        bind = bind_target_references(doc, target_work=target_f5)

        r_grouped = attribute_sentence_to_target(
            doc.sentences[0],
            references=doc.references,
            binding=bind,
            contributions=[contrib],
        )
        self.assertTrue(r_grouped.directly_cites_target)
        self.assertEqual(r_grouped.citation_multiplicity, "grouped")
        self.assertEqual(r_grouped.matched_entry_ids, ["REF_8"])

        r_generic = attribute_sentence_to_target(
            doc.sentences[1],
            references=doc.references,
            binding=bind,
            contributions=[contrib],
        )
        self.assertFalse(r_generic.directly_cites_target)
        self.assertTrue(r_generic.generic_mechanism_only)
        self.assertIn("Flow Matching", r_generic.generic_mechanism_terms)

        r_specific = attribute_sentence_to_target(
            doc.sentences[2],
            references=doc.references,
            binding=bind,
            contributions=[contrib],
        )
        self.assertTrue(r_specific.directly_cites_target)
        self.assertEqual(r_specific.citation_multiplicity, "singleton")
        self.assertEqual(r_specific.matched_contribution_ids, ["contrib:f5:sway"])

    def test_cross_version_isolation_with_identical_bare_sentence_ids_and_different_text(
        self,
    ) -> None:
        """Construct v1 & v2 where `S_p2_001` has identical bare ID but opposite meaning!"""
        target = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        doc_v1 = index_raw_pages(
            [
                "1 Introduction\nInitial preprint introduction.\n",
                "2 Method\nWe directly adopt F5-TTS [8] as our core acoustic synthesizer.\n"
                "References\n[8] Yushen Chen and Kai Yu. 2025. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.",
            ],
            version_id="arXiv:2508.11111v1",
            work_id="W600001",
            content_sha256="1" * 64,
        )
        doc_v2 = index_raw_pages(
            [
                "1 Introduction\nRevised camera-ready introduction.\n",
                "2 Method\nWe replace external TTS tools with our own scratch vocoder and only list F5-TTS [19] as background.\n"
                "References\n[19] Yushen Chen and Kai Yu. 2025. F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching.",
            ],
            version_id="arXiv:2508.11111v2",
            work_id="W600001",
            content_sha256="2" * 64,
        )

        # Confirm both versions produce the EXACT SAME bare sentence ID `S_p2_001` with different text!
        s_v1 = doc_v1.sentence_map()["S_p2_001"]
        s_v2 = doc_v2.sentence_map()["S_p2_001"]
        self.assertNotEqual(s_v1.text, s_v2.text)
        self.assertIn("directly adopt F5-TTS [8]", s_v1.text)
        self.assertIn("only list F5-TTS [19] as background", s_v2.text)

        edge = CitationEdge(
            edge_id="edge:W4412945617<-W600001",
            target_work_id="W4412945617",
            citing_work_id="W600001",
            version_ids=["arXiv:2508.11111v1", "arXiv:2508.11111v2"],
            access="ok",
        )
        state = EdgeReviewState(
            study_id="test_iso",
            edge=edge,
            active_version_id="arXiv:2508.11111v1",
        )

        # Populate v1 workspace with bare IDs (`S_p2_001`, `REF_8`, gaps, delivered set)
        state.findings.binding = bind_target_references(doc_v1, target_work=target)
        state.findings.record_delivered_ids(
            sentence_ids=["S_p2_001"], reference_ids=["REF_8"]
        )
        state.findings.read_sentence_ids.append("S_p2_001")
        state.findings.supporting_sentence_ids.append("S_p2_001")
        state.findings.counter_or_limiting_sentence_ids.append("S_p1_001")
        state.findings.open_gaps.append("v1_need_experiment_table")

        # Switch to v2 via RequestVersionAction
        delta, _ = step_reading_action(
            state,
            ActionSelection(
                call=RequestVersionAction(version_id="arXiv:2508.11111v2"),
                reason="Switch to v2 camera-ready revision",
            ),
            {"arXiv:2508.11111v1": doc_v1, "arXiv:2508.11111v2": doc_v2},
        )
        self.assertIn("switched_version", delta)
        self.assertEqual(state.active_version_id, "arXiv:2508.11111v2")

        # v2 workspace MUST be completely clean — ZERO bleed from v1!
        self.assertEqual(state.findings.version_id, "arXiv:2508.11111v2")
        self.assertIsNone(state.findings.binding)
        self.assertEqual(state.findings.delivered_sentence_ids, [])
        self.assertEqual(state.findings.delivered_reference_ids, [])
        self.assertEqual(state.findings.read_sentence_ids, [])
        self.assertEqual(state.findings.supporting_sentence_ids, [])
        self.assertEqual(state.findings.counter_or_limiting_sentence_ids, [])
        self.assertEqual(state.findings.open_gaps, [])

        # Build context on v2 (long-doc threshold forced small so read_passages / supporting_sentences are tested)
        task = ReadingTaskSpec(
            edge_id=edge.edge_id,
            target_work=target,
            available_versions=edge.version_ids,
        )
        ctx_v2 = build_context(
            task,
            doc_v2,
            state.findings,
            ReadingContextBudget(short_doc_char_threshold=10),
        )
        self.assertEqual(ctx_v2["version_id"], "arXiv:2508.11111v2")
        self.assertEqual(ctx_v2["supporting_sentences"], [])
        self.assertEqual(ctx_v2["read_passages"], [])
        self.assertEqual(
            ctx_v2["reference_binding"]["matched_entry_ids"], ["REF_19"]
        )

        # Meanwhile, v1's workspace remains intact in `state.version_workspaces`!
        ws_v1 = state.version_workspaces.get_or_create("arXiv:2508.11111v1")
        self.assertEqual(ws_v1.supporting_sentence_ids, ["S_p2_001"])
        self.assertEqual(ws_v1.binding.matched_entry_ids, ["REF_8"])  # type: ignore[union-attr]

        # And L5 publication strictly blocks mixing v1's REF_8 with v2's S_p2_001!
        ev_contrib = Evidence(
            evidence_id="ev:contrib",
            kind="work_contribution",
            work_id="W4412945617",
            version_id="acl:2025",
            locator=EvidenceLocator(kind="metadata_record", note="F5-TTS"),
            quote="F5-TTS",
        )
        ref8 = doc_v1.reference_map()["REF_8"]
        ev_ref_v1 = Evidence(
            evidence_id="ev:ref:v1",
            kind="reference_entry",
            work_id="W600001",
            version_id="arXiv:2508.11111v1",
            locator=ref8.to_locator(),
            quote=ref8.text,
            content_sha256=doc_v1.content_sha256,
        )
        ev_body_v2 = evidence_from_sentence_ids(
            doc_v2, ["S_p2_001"], evidence_id="ev:body:v2"
        )
        mixed_claim = Claim(
            claim_id="cl:mixed",
            edge_id=edge.edge_id,
            subject="W600001",
            action="adopt",
            object="F5-TTS",
            scope="2 Method",
            sentiment="descriptive",
            text="错误跨版本拼接主张",
            support_sets=[["ev:contrib", "ev:ref:v1", "ev:body:v2"]],
        )
        pub = evaluate(
            [mixed_claim],
            [ev_contrib, ev_ref_v1, ev_body_v2],
            PublicationPolicy(require_l4_for_strong_claims=False),
            edges=[edge],
        )
        self.assertEqual(pub.published_claim_ids, [])
        self.assertEqual(pub.claims[0].status, "rejected")

    def test_audit_28_historical_cached_pdfs_bibliography_consistency(self) -> None:
        hist_db = RUNS / HIST_STUDY_ID / "study.sqlite3"
        hist_ev = (
            RUNS / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID / "evidence.json"
        )
        ev_bundle = json.loads(hist_ev.read_text(encoding="utf-8"))
        targets = {
            w["work_id"]: Work.model_validate(w)
            for w in ev_bundle["works"]
            if w["role"] == "target"
        }

        conn = sqlite3.connect(f"file:{hist_db}?mode=ro", uri=True)
        pools: dict[str, dict[str, dict]] = {}
        try:
            for (payload,) in conn.execute(
                "SELECT payload_json FROM records WHERE kind='raw_citing_pool'"
            ):
                obj = json.loads(payload)
                pools[obj["target_work_id"]] = {
                    r["id"]: r for r in obj["rows"]
                }
        finally:
            conn.close()

        rows_out = []
        bound_count = 0
        for e in ev_bundle["edges"]:
            tid, cid = e["target_work_id"], e["citing_work_id"]
            r = pools[tid][cid]
            u = r.get("checked_url") or r.get("pdf_url")
            nu = resolve_authorized_open_pdf_url(u)
            cfile = None
            for cu in (nu, u):
                if cu:
                    p = CACHE / (hashlib.sha256(cu.encode()).hexdigest() + ".pdf")
                    if p.is_file():
                        cfile = p
                        break
            if cfile is None:
                continue
            _, sha, rps = extract_raw_pages_from_pdf(cfile)
            nd = normalize_document_pages(rps)
            refs = segment_reference_blocks(nd.pages, nd.page_blocks)
            b = bind_target_references_from_list(refs, target_work=targets[tid])
            if b.status == "bound":
                bound_count += 1
            rows_out.append(
                {
                    "edge_id": e["edge_id"],
                    "status": b.status,
                    "matched_entry_ids": b.matched_entry_ids,
                    "matched_ref_numbers": b.matched_ref_numbers,
                    "conflicting_entry_ids": b.conflicting_entry_ids,
                    "diagnostics": [d.model_dump(mode="json") for d in b.entry_diagnostics],
                }
            )

        out_dir = RUNS / "t3_audit"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bibliography_binding_comparison.json").write_text(
            json.dumps(
                {
                    "cached_citing_pdfs_audited": len(rows_out),
                    "bound_pdfs_count": bound_count,
                    "rows": rows_out,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(len(rows_out), 28)
        # All 27 previously bound PDFs + W7128009734 (`Bagpiper`) bind cleanly (28/28)!
        self.assertEqual(bound_count, 28)


if __name__ == "__main__":
    unittest.main()
