"""Unit tests: normalized_page_text slicing, citations, footnotes, context, and real StateNet PDF."""
from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

from backend.storage import CACHE

from agent.reading import (
    NORMALIZER_VERSION,
    ReadingContextBudget,
    ReadingFindingsState,
    ReadingTaskSpec,
    bind_target_references,
    build_context,
    evidence_from_sentence_ids,
    index_raw_pages,
    load_pdf_into_snapshot_and_index,
    locate_exact_quote,
    read,
)
from agent.schemas import (
    Contribution,
    InspectOutlineAction,
    InspectReferenceAction,
    L4DebiasedProposition,
    NumberedRawSentence,
    ReadPassagesAction,
    SearchDocumentAction,
    Work,
)
from agent.sources import ObservationRequest, observe
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class ReadingAndSlicingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic_pages = [
            # Page 1: Title, intro with range [7]–[9], group [11, 12, 2], parenthetical author-year group,
            # duplicate sentence #1, hyphenated syllabification + compound hyphen, and bottom footnote 11
            (
                "CapSpeech: Speech Synthesis with Context\n"
                "1 Introduction\n"
                "Recent flow-matching systems [7]–[9] and zero-shot models [11, 12, 2] improve quality.\n"
                "Dialogue state track-\ning surveys (Wen et al., 2017b; Ren et al., 2018b; Zhang et al., 2019) "
                "compare methods. We evaluate baseline settings carefully.\n"
                "\n"
                "11https://github.com/example/capspeech-demo\n"
            ),
            # Page 2: Method section with cross-\nattention compound hyphen, duplicate sentence #2, and caption
            (
                "2.1 Architecture\n"
                "To adapt F5-\nTTS for Indian languages, we instead use cross-\nattention modules [8]. "
                "We evaluate baseline settings carefully.\n"
                "Table 1: Comparison of WER (%) across F5-TTS variants.\n"
            ),
            # Page 3: References with numbered [8], [11], and author-year 2018a vs 2018b
            (
                "References\n"
                "[8] Y. Chen et al., F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching, arXiv:2410.06885, 2024.\n"
                "[11] Other Author, Unrelated Vocoder Model, Proc. ICASSP, 2023.\n"
                "\n"
                "Ren, G., Ni, X., Malik, M., and Ke, Q. (2018a). Conversational query understanding. In WSDM.\n"
                "\n"
                "Ren, L., Xie, K., Chen, L., and Yu, K. (2018b). Towards universal dialogue state tracking. In EMNLP.\n"
            ),
        ]
        self.doc = index_raw_pages(
            self.synthetic_pages,
            version_id="ver:test_v1",
            work_id="W1000000001",
            source_url="https://example.org/test.pdf",
        )

    def test_hyphenation_raw_page_backup_and_exact_slices(self) -> None:
        self.assertEqual(self.doc.normalizer_version, NORMALIZER_VERSION)
        self.assertEqual(self.doc.pages[0].raw_page, self.synthetic_pages[0])
        # Syllabification hyphen dropped (`track-\ning` -> `tracking`)
        self.assertIn("state tracking surveys", self.doc.pages[0].normalized_page_text)
        # Compound & acronym hyphens preserved (`F5-\nTTS` -> `F5-TTS`, `cross-\nattention` -> `cross-attention`)
        self.assertIn("adapt F5-TTS", self.doc.pages[1].normalized_page_text)
        self.assertIn("use cross-attention modules", self.doc.pages[1].normalized_page_text)

        for sent in self.doc.sentences:
            sliced = self.doc.verify_slice(sent.page, sent.char_start, sent.char_end)
            self.assertEqual(sliced, sent.text)
            ev = evidence_from_sentence_ids(
                self.doc, [sent.sentence_id], evidence_id=f"ev:{sent.sentence_id}"
            )
            self.assertEqual(ev.quote, sent.text)
            self.assertEqual(ev.locator.page_text_sha256, self.doc.pages[sent.page - 1].text_sha256)

    def test_duplicate_sentence_disambiguation(self) -> None:
        dup_text = "We evaluate baseline settings carefully."
        ambig = locate_exact_quote(self.doc, dup_text)
        self.assertEqual(ambig.status, "ambiguous_duplicate")
        self.assertEqual(len(ambig.candidate_locators), 2)

        # Disambiguating by page or sentence_id resolves uniquely
        by_page = locate_exact_quote(self.doc, dup_text, page=2)
        self.assertEqual(by_page.status, "unique")
        assert by_page.locator is not None
        self.assertEqual(by_page.locator.page, 2)

        sid = by_page.locator.sentence_ids[0]
        by_sid = locate_exact_quote(self.doc, "baseline settings", sentence_id=sid)
        self.assertEqual(by_sid.status, "unique")
        assert by_sid.locator is not None
        self.assertEqual(
            self.doc.verify_slice(2, by_sid.locator.char_start, by_sid.locator.char_end),
            "baseline settings",
        )

    def test_ranges_grouped_citations_footnotes_and_wrong_version(self) -> None:
        # Wrong version_id must be rejected cleanly
        mismatch = read(InspectOutlineAction(version_id="ver:wrong_v2"), self.doc)
        self.assertEqual(mismatch.status, "version_mismatch")

        # Range `[7]–[9]` and group `[11, 12, 2]` (sentence 0 is the paper title, sentence 1 is Intro s1)
        p1_s1 = next(s for s in self.doc.sentences if "[7]" in s.text)
        numeric_mentions = [m for m in p1_s1.mentions if m.style == "numeric"]
        self.assertEqual(len(numeric_mentions), 2)
        self.assertEqual(numeric_mentions[0].ref_keys, ["7", "8", "9"])
        self.assertTrue(numeric_mentions[0].is_range)
        self.assertTrue(numeric_mentions[0].is_grouped)
        self.assertEqual(numeric_mentions[1].ref_keys, ["11", "12", "2"])
        self.assertTrue(numeric_mentions[1].is_grouped)

        # Parenthetical semicolon author-year group marked `is_grouped=True`
        p1_s2 = next(s for s in self.doc.sentences if "Wen et al." in s.text)
        ay_mentions = [m for m in p1_s2.mentions if m.style == "author_year"]
        self.assertEqual(len(ay_mentions), 3)
        self.assertTrue(all(m.is_grouped for m in ay_mentions))
        self.assertIn("2018b", [m.year_label for m in ay_mentions])

        # Footnote 11 separated from bibliography reference [11]
        self.assertEqual(len(self.doc.footnotes), 1)
        self.assertEqual(self.doc.footnotes[0].footnote_number, "11")
        self.assertTrue(
            all("github.com" not in r.text for r in self.doc.references)
        )

        ref_res = read(
            InspectReferenceAction(version_id="ver:test_v1", markers=["[11]", "[8]"]),
            self.doc,
        )
        self.assertEqual(ref_res.status, "ok")
        self.assertEqual(len(ref_res.payload["references"]), 2)
        self.assertEqual(len(ref_res.payload["same_number_footnotes"]), 1)
        self.assertEqual(ref_res.notice, "footnotes_separated_from_references")

        # Search & non-contiguous passage reading
        search_res = read(
            SearchDocumentAction(
                version_id="ver:test_v1", queries=["cross-attention", "WER"]
            ),
            self.doc,
        )
        self.assertEqual(search_res.status, "ok")
        self.assertGreaterEqual(search_res.payload["total_returned"], 2)

        pass_res = read(
            ReadPassagesAction(
                version_id="ver:test_v1", pages=[1, 3], include_adjacent=False
            ),
            self.doc,
        )
        self.assertEqual(pass_res.status, "ok")
        read_pages = {s["page"] for s in pass_res.payload["sentences"]}
        self.assertEqual(read_pages, {1})

    def test_build_context_short_long_and_debiased_l4(self) -> None:
        target = Work(
            work_id="W4412945617",
            source_ids={"arxiv": "2410.06885"},
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Kai Yu"],
            year=2025,
            role="target",
        )
        contrib = Contribution(
            contribution_id="c:f5tts",
            work_id="W4412945617",
            name="F5-TTS",
            aliases=["Sway Sampling"],
        )
        task = ReadingTaskSpec(
            edge_id="edge:f5<-test",
            target_work=target,
            contributions=[contrib],
            available_versions=["ver:test_v1"],
        )

        # Short-doc mode
        short_ctx = build_context(
            task,
            self.doc,
            ReadingFindingsState(),
            ReadingContextBudget(short_doc_char_threshold=50000),
            role="explorer",
        )
        self.assertEqual(short_ctx["delivery_mode"], "full_short_document")
        self.assertIn("full_sentences", short_ctx)

        # Long-doc mode + counterexample batching (never silently dropped!)
        sids = [s.sentence_id for s in self.doc.sentences]
        long_ctx = build_context(
            task,
            self.doc,
            ReadingFindingsState(counter_or_limiting_sentence_ids=sids),
            ReadingContextBudget(
                short_doc_char_threshold=50,
                counterexample_batch_size=2,
                counterexample_batch_index=0,
            ),
            role="explorer",
        )
        self.assertEqual(long_ctx["delivery_mode"], "structured_long_document")
        self.assertIn("outline", long_ctx)
        self.assertEqual(long_ctx["counter_or_limiting_sentences"]["total"], len(sids))
        self.assertTrue(long_ctx["counter_or_limiting_sentences"]["has_more_batches"])

        # L4 debiased falsifier context hides target scholar names, honors, and initial reasons
        prop = L4DebiasedProposition(
            proposition_id="prop:1",
            subject="citing_system",
            action="adopt",
            object="F5-TTS",
            scope="Indian languages baseline with cross-attention",
            sentiment="neutral",
            neutral_statement="The citing paper adapts F5-TTS with cross-attention.",
            numbered_sentences=[
                NumberedRawSentence(
                    sentence_id=self.doc.sentences[2].sentence_id,
                    page=self.doc.sentences[2].page,
                    text=self.doc.sentences[2].text,
                )
            ],
        )
        l4_ctx = build_context(
            task,
            self.doc,
            ReadingFindingsState(
                history_summary=["Initial reviewer thought Kai Yu is famous"],
                l4_proposition=prop,
            ),
            ReadingContextBudget(),
            role="l4_falsifier",
        )
        serialized = str(l4_ctx)
        self.assertNotIn("Kai Yu", serialized)
        self.assertNotIn("famous", serialized)
        self.assertEqual(l4_ctx["mode"], "debiased_proposition_falsification")

    def test_real_statenet_pdf_clickthrough_and_2018b_binding(self) -> None:
        citing_url = "https://arxiv.org/pdf/1809.08267"
        citing_pdf = CACHE / (
            hashlib.sha256(citing_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        target_url = "https://aclanthology.org/D18-1299.pdf"
        target_pdf = CACHE / (
            hashlib.sha256(target_url.encode("utf-8")).hexdigest() + ".pdf"
        )
        if not citing_pdf.is_file() or not target_pdf.is_file():
            self.skipTest("Local PDF cache for StateNet not populated in data/cache/")

        # 1. Verify target paper D18-1299.pdf page 1 mentions StateNet and Kai Yu
        t_snap, t_doc = load_pdf_into_snapshot_and_index(
            target_pdf,
            work_id="W2963641152",
            version_id="acl:D18-1299",
            expected_title="Towards Universal Dialogue State Tracking",
            source_url=target_url,
        )
        self.assertTrue(t_snap.can_support_substantive_claim)
        self.assertIn("StateNet", t_doc.pages[0].normalized_page_text)
        self.assertIn("Kai Yu", t_doc.pages[0].normalized_page_text)

        # 2. Verify citing survey 1809.08267v3 via `observe(..., hydrate_cached_pdfs=True)`
        batch = observe(
            ObservationRequest(
                target_work_ids=["W2963641152"],
                citation_limit=5,
                hydrate_cached_pdfs=True,
            )
        )
        snap = batch.snapshots["snap:W2963641152:W4205671217"]
        self.assertTrue(snap.can_support_substantive_claim)
        self.assertTrue(snap.hash_independently_verified)
        self.assertEqual(
            snap.content_sha256,
            "315dfbb56839d898a958d239f73acde9c7aba38ae3bac915240b2c99c5cccc7d",
        )
        # A's 3 excluded 2018a suffix conflicts on pages 33, 66, 67 preserved with backend_rule tag
        self.assertEqual([m.page for m in snap.excluded_markers], [33, 66, 67])
        self.assertTrue(
            all(m.excluded_by == "backend_rule" for m in snap.excluded_markers)
        )

        doc = batch.document_indices["ver:W4205671217"]
        # Page 1 byline check
        self.assertIn("Jianfeng Gao", doc.pages[0].normalized_page_text)

        # Page 87 reference check: 2018b bound to target, 2018a flagged as conflict
        target_work = batch.works["W2963641152"]
        binding = bind_target_references(doc, target_work=target_work)
        self.assertEqual(binding.status, "bound")
        self.assertEqual(binding.matched_year_labels, ["2018b"])
        self.assertEqual(binding.conflicting_year_labels, ["2018a"])

        # Page 43 exact `[char_start, char_end)` slice check
        expected_quote = (
            "more scalable with the domain size (number of slots and number of slot values)"
        )
        loc_res = locate_exact_quote(doc, expected_quote)
        self.assertEqual(loc_res.status, "unique")
        assert loc_res.locator is not None
        self.assertEqual(loc_res.locator.page, 43)
        self.assertEqual(
            doc.verify_slice(
                loc_res.locator.page,
                loc_res.locator.char_start,
                loc_res.locator.char_end,
            ),
            expected_quote,
        )

    def test_springer_commaless_references_control_char_sanitization_and_pdf_version_dates(
        self,
    ) -> None:
        from agent.reading import (
            extract_pdf_version_and_date,
            extract_preprint_date_range_from_texts,
            find_explicit_anchor_sentences,
        )
        from agent.selection import classify_chronology

        self.assertEqual(NORMALIZER_VERSION, "norm-v2")

        pages = [
            (
                "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics, "
                "pages 100–115\nJuly 27 - August 1, 2025\n"
                "1 Survey of Dialogue Systems\n"
                "Statistical methods (Williams, 2007; Young et al., 2010) model belief states "
                "with formula eAi = TTS\x00{Tji}\x01\x7f cleanly.\n"
                "arXiv:2412.09596v1 [cs.CL] 12 Dec 2024\n"
            ),
            (
                "References\n"
                "Yih Wt, Chang Mw, He X, Gao J (2015) Semantic parsing via staged query graph generation. arXiv preprint\n"
                "Young S, Gašić M, Keizer S, Mairesse F, Schatzmann J, Thomson B, Yu K (2010) "
                "The hidden information state model: A practical framework for POMDP-based spoken dialogue management. "
                "Computer Speech & Language 24(2):150–174\n"
                "Yu T, Zhang R, Yang K (2018) Spider: A large-scale human-labeled dataset. In: EMNLP\n"
            ),
        ]
        doc = index_raw_pages(pages, version_id="arXiv:2412.09596", work_id="W3161207330")

        # 1. C0 / DEL control characters removed and all sentence slices remain exact
        for pg in doc.pages:
            for ch in pg.normalized_page_text:
                self.assertFalse((ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127)
        for sent in doc.sentences:
            self.assertEqual(
                doc.verify_slice(sent.page, sent.char_start, sent.char_end),
                sent.text,
            )

        # 2. Springer commaless bibliography splits Young S ... (2010) cleanly from Yih Wt ... (2015)
        his_target = Work(
            work_id="W2115101920",
            title="The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management",
            authors=["Steve Young", "Milica Gašić", "Kai Yu"],
            year=2010,
            role="target",
        )
        binding = bind_target_references(doc, target_work=his_target)
        self.assertEqual(binding.status, "bound")
        self.assertEqual(binding.matched_author_year_keys, ["young_2010"])
        anchors = find_explicit_anchor_sentences(doc, binding=binding, aliases=[])
        self.assertEqual(len(anchors), 1)
        self.assertIn("Young et al., 2010", anchors[0].text)

        # 3. Embedded arXiv stamp and proceedings header dates refine version_id & chronology
        ref_vid, v_label, c_range = extract_pdf_version_and_date(
            doc, source_url="https://arxiv.org/pdf/2412.09596", fallback_year=2024
        )
        self.assertEqual(ref_vid, "arXiv:2412.09596v1")
        self.assertEqual(v_label, "v1")
        self.assertEqual(c_range.date_from, "2024-12-12")
        self.assertEqual(c_range.date_basis, "submission_history")

        acl_doc = index_raw_pages(
            [
                "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics\n"
                "July 27 - August 1, 2025\nF5-TTS: Flow Matching Speech Synthesis\n"
            ],
            version_id="acl:2025.acl-long.313",
            work_id="W4412945617",
        )
        _, _, t_pub_range = extract_pdf_version_and_date(
            acl_doc,
            source_url="https://aclanthology.org/2025.acl-long.313.pdf",
            fallback_year=2025,
        )
        self.assertEqual(t_pub_range.date_from, "2025-07-27")
        self.assertEqual(t_pub_range.date_to, "2025-08-01")
        t_prep_range = extract_preprint_date_range_from_texts(
            ["[20] Yushen Chen et al. F5-TTS, arXiv preprint arXiv:2410.06885, 2024."],
            published_range=t_pub_range,
        )
        assert t_prep_range is not None
        self.assertEqual(t_prep_range.date_from, "2024-10-01")
        self.assertEqual(
            classify_chronology(
                target_published_range=t_pub_range,
                target_preprint_range=t_prep_range,
                citing_range=c_range,
            ),
            "post_preprint_only",
        )


if __name__ == "__main__":
    unittest.main()
