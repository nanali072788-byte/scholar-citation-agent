"""F2 Bibliography Sub-Segmentation, Conflict Hierarchy, Tight-Kerning Mentions & Reverse Recovery Tests."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent.biblio import (
    ReferenceEntry,
    TargetReferenceBinding,
    bind_target_references_from_list,
    diagnose_and_recover_reference_binding,
    extract_sentence_mentions,
)
from agent.reading import index_raw_pages
from agent.review import prepare_edge
from agent.schemas import CitationEdge, Contribution, Work, WorkVersion
from agent.sources import load_study_input
from agent.store import StudyStore
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class F2BiblioBindingAndRecoveryTests(unittest.TestCase):
    def test_tight_kerning_et_al_never_corrupts_surnames_ending_in_et(self) -> None:
        sent = (
            "Prior dialogue and SMC methods(Doucet et al., 2010; Janet, 2020; "
            "Younget al., 2010; Bonnetet al., 2021) establish baselines, as shown byYounget al. (2010)."
        )
        mentions = extract_sentence_mentions(
            sent, sentence_id="S_p1_001", page=1, sent_char_start=0
        )
        keys = [k for m in mentions for k in m.ref_keys]
        self.assertIn("doucet_2010", keys)
        self.assertIn("janet_2020", keys)
        self.assertIn("young_2010", keys)
        self.assertIn("bonnet_2021", keys)
        self.assertNotIn("younget_2010", keys)
        self.assertNotIn("douc_2010", keys)
        self.assertNotIn("jan_2020", keys)
        # Narrative `byYounget al. (2010)` also resolved cleanly
        self.assertGreaterEqual(keys.count("young_2010"), 2)

    def test_chimeric_multi_doi_or_head_conflict_entry_never_binds_or_derives_wrong_marker(
        self,
    ) -> None:
        chimera = ReferenceEntry(
            entry_id="REF_CHIMERA",
            ref_number=None,
            authors_prefix="Yoon, S.-e., Z. He (2024)",
            year_label="2024",
            author_year_keys=["yoon_2024"],
            page=242,
            char_start=0,
            char_end=300,
            text=(
                "Yoon, S.-e., Z. He (2024). Generative User Simulators. "
                "Young, S. (1999). Probabilistic Methods. DOI: 10.1098/rsta.2000.0593. "
                "Young, S. and K. Yu (2010). The Hidden Information State Model: A Practical Framework "
                "for POMDP-based Spoken Dialogue Management. DOI: 10.1016/j.csl.2009.04.001."
            ),
            page_text_sha256="a" * 64,
        )
        target = Work(
            work_id="W2115101920",
            title="The Hidden Information State Model: A Practical Framework for POMDP-based Spoken Dialogue Management",
            authors=["Steve Young", "Kai Yu"],
            year=2010,
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            role="target",
        )
        binding = bind_target_references_from_list([chimera], target_work=target)
        self.assertEqual(binding.status, "ambiguous")
        self.assertEqual(binding.matched_entry_ids, [])
        self.assertNotIn("yoon_2024", binding.matched_author_year_keys)
        self.assertTrue(
            any(
                any("doi_conflict" in c or "head_author_year_conflict" in c for c in d.conflict_signals)
                for d in binding.entry_diagnostics
            )
        )

    def test_reverse_verification_recovers_from_misbound_prebound_entry_and_nonstandard_heading(
        self,
    ) -> None:
        # Non-standard heading `Literature Cited` causes `pdf_norm` not to emit `kind="reference"`,
        # AND caller injects a corrupted pre-existing binding `yoon_2024` with 0 body anchors.
        pages = [
            "1 Background\nPOMDP dialogue management became prominent(Schatzmann et al., 2006; Younget al., 2010).",
            "Literature Cited\n"
            "Yoon, S.-e. and J. McAuley. (2024). “User Simulators”. In NAACL.\n"
            "Young, S., M. Gašić, and K. Yu. (2010). “The Hidden Information State Model: A Practical "
            "Framework for POMDP-based Spoken Dialogue Management”. CSL. DOI: 10.1016/j.csl.2009.04.001.",
        ]
        doc = index_raw_pages(pages, version_id="v_nonstd", work_id="W9200001", content_sha256="c" * 64)
        self.assertEqual(doc.references, [])  # non-standard heading initially produced 0 reference blocks!

        corrupted_binding = TargetReferenceBinding(
            target_work_id="W2115101920",
            status="bound",
            matched_entry_ids=[],
            matched_author_year_keys=["yoon_2024"],
        )
        target = Work(
            work_id="W2115101920",
            title="The Hidden Information State Model: A Practical Framework for POMDP-based Spoken Dialogue Management",
            authors=["Steve Young", "Milica Gašić", "Kai Yu"],
            year=2010,
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            role="target",
        )
        citing = Work(work_id="W9200001", title="Survey Book", authors=["Bob"], year=2025, role="citing")
        edge = CitationEdge(
            edge_id="edge:W2115101920<-W9200001",
            target_work_id="W2115101920",
            citing_work_id="W9200001",
            version_ids=["v_nonstd"],
            access="ok",
        )

        contract = load_study_input()
        with TemporaryDirectory() as tmp:
            store = StudyStore(Path(tmp) / "f2_rev.sqlite3")
            sid = "study_f2_reverse"
            store.init_or_load_study(sid, contract)

            state, _task, _aliases, _gmechs, early = prepare_edge(
                study_id=sid,
                edge=edge,
                target_work=target,
                citing_work=citing,
                contributions=[
                    Contribution(contribution_id="c:his", work_id="W2115101920", name="Hidden Information State")
                ],
                target_evidences=[],
                registered_docs={"v_nonstd": doc},
                registered_versions={"v_nonstd": WorkVersion(version_id="v_nonstd", work_id="W9200001")},
                store=store,
                prebound_references_by_version={"v_nonstd": corrupted_binding},
            )
            self.assertIsNone(early)
            assert state.findings.binding is not None
            self.assertEqual(state.findings.binding.status, "bound")
            self.assertIn("young_2010", state.findings.binding.matched_author_year_keys)
            self.assertNotIn("yoon_2024", state.findings.binding.matched_author_year_keys)

            # Verify recovered ReferenceEntry is an exact slice on immutable norm-v2 page text
            rec_eid = state.findings.binding.matched_entry_ids[0]
            rec_entry = doc.reference_map()[rec_eid]
            self.assertEqual(
                doc.verify_slice(rec_entry.page, rec_entry.char_start, rec_entry.char_end),
                rec_entry.text,
            )

            # Verify structured `reverse_reference_verification` AgentEvent was persisted in StudyStore!
            events = store.list_events(sid)
            rev_events = [e for e in events if e.action == "reverse_reference_verification"]
            self.assertEqual(len(rev_events), 1)
            self.assertEqual(rev_events[0].judgment_delta, "rebound_recovered")
            self.assertIn("bound_with_zero_body_anchors", rev_events[0].gap)
            self.assertIn("bound_author_year_metadata_conflict", rev_events[0].gap)
            self.assertIn("target_identifier_outside_bound_entry", rev_events[0].gap)

    def test_unnumbered_acl_spurious_line_wrap_number_and_two_author_subsplit(
        self,
    ) -> None:
        pages = [
            "1 Introduction\n"
            "Neural dialogue state tracking models (Henderson et al., 2014; Perez, 2016; Sun et al., 2016) "
            "improve spoken understanding.",
            "References\n"
            "Matthew Henderson, Blaise Thomson, and Steve Young. 2014. Word-Based Dialog State Tracking. In Proceedings of SIGDIAL.\n"
            "Yoon Kim. 2014. Convolutional Neural Networks for Sentence Classification. In Proceedings of EMNLP.\n"
            "Julien Perez. 2016. Spectral decomposition method of dialog state tracking. Dialogue & Discourse.\n"
            "Pei-Hao Su, Milica Gasic, and Steve Young. 2016a. Continuously learning neural dialogue management. In arXiv preprint.\n"
            "Kai Sun, Lu Chen, Su Zhu, and Kai Yu. 2014. The SJTU System for Dialog State Tracking Challenge\n"
            "2. In Proceedings of SIGDIAL. Kai Sun, Qizhe Xie, and Kai Yu. 2016. Recurrent Polynomial Network "
            "for Dialogue State Tracking. Dialogue & Discourse 7(3):65-88. Blaise Thomson and Steve Young. 2010. "
            "Bayesian update of dialogue state: A POMDP framework. Computer Speech and Language.",
        ]
        doc = index_raw_pages(
            pages, version_id="v_acl_wrap", work_id="W9200002", content_sha256="d" * 64
        )
        for r in doc.references:
            self.assertEqual(doc.verify_slice(r.page, r.char_start, r.char_end), r.text)

        # Hyphenated given name `Pei-Hao Su` must yield `su_2016a`, never `pei-hao_2016a`
        all_ay = [k for r in doc.references for k in r.author_year_keys]
        self.assertIn("su_2016a", all_ay)
        self.assertNotIn("pei-hao_2016a", all_ay)
        self.assertNotIn("proceedings_2016", all_ay)

        target = Work(
            work_id="W2243491634",
            title="Recurrent Polynomial Network for Dialogue State Tracking",
            authors=["Kai Sun", "Qizhe Xie", "Kai Yu"],
            year=2016,
            role="target",
        )
        binding = bind_target_references_from_list(doc.references, target_work=target)
        self.assertEqual(binding.status, "bound")
        self.assertEqual(binding.matched_ref_numbers, [])
        self.assertEqual(binding.matched_author_year_keys, ["sun_2016"])
        self.assertEqual(len(binding.matched_entry_ids), 1)
        matched_ref = doc.reference_map()[binding.matched_entry_ids[0]]
        self.assertTrue(matched_ref.text.startswith("Kai Sun, Qizhe Xie, and Kai Yu. 2016."))
        self.assertNotIn("Blaise Thomson", matched_ref.text)


if __name__ == "__main__":
    unittest.main()
