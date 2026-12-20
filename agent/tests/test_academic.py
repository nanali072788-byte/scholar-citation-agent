import html
import json
import re
import tempfile
import unittest
from pathlib import Path

from agent.academic import (
    SCHEMA_VERSION,
    OutlinePlan,
    SubsectionPlan,
    WorkPlan,
    anchor_unit_sentences,
    build_dossier,
    canonical_dossier_for_digest,
    check_unit_programmatic,
    clean_quote,
    compose,
    detect_ocr_superscript_warning,
    digest,
    editorial_text,
    normalize_plan,
    prompts_digest,
    sanitize_claim_fallback,
    truncate_clean,
    validate_v5_cache,
)
from agent.report import (
    SnapshotValidationError,
    _report_context,
    load_report_view_from_snapshot,
    render_report_view_html,
    rerender_snapshot_report,
)
from backend.storage import ROOT


class AcademicV5Tests(unittest.TestCase):
    def test_published_v32_report_matches_snapshot(self) -> None:
        source = ROOT / "outputs/sjtu_yukai_v32_showcase/agent/snap_20261220T064442Z"
        folder = ROOT / "outputs/v5-final"
        view, _ = load_report_view_from_snapshot(source)
        cache = json.loads((folder / "report_v5.json").read_text(encoding="utf-8"))
        report = render_report_view_html(view, academic=cache)
        self.assertEqual(report, (folder / "report.html").read_text(encoding="utf-8"))
        self.assertIn("初抽 36 篇，增补 9 篇", report)
        self.assertIn("共 45 篇，其中 36 篇可读", report)
        self.assertIn('href="#ev-X018"', report.split('class="exp-note"', 1)[1].split("</p>", 1)[0])

    def test_quote_cleaning_removes_inline_urls_and_footnote_digits(self) -> None:
        raw_url = (
            "Compared to the highly optimized ModelA, ModelB matches its robustness, "
            "and is 2× faster in inference 7https://example.org/a 8https://example.org/b speed."
        )
        cleaned = clean_quote(raw_url)
        self.assertEqual(
            cleaned,
            "Compared to the highly optimized ModelA, ModelB matches its robustness, and is 2× faster in inference speed.",
        )
        self.assertNotIn("http", cleaned)

        raw_fn = "We adopt ModelA 11 [8], a strong baseline, and BigVocoder 12 [61] with [ 7] normalization."
        self.assertEqual(
            clean_quote(raw_fn),
            "We adopt ModelA [8], a strong baseline, and BigVocoder [61] with [7] normalization.",
        )

    def test_ocr_superscript_warning_and_person_sanitization(self) -> None:
        warn = detect_ocr_superscript_warning(
            "This optimisation requires 105 dialogues, which is still too large for direct human interaction."
        )
        self.assertIsNotNone(warn)
        self.assertIn("105", warn)
        self.assertIsNone(detect_ocr_superscript_warning("We evaluate on 100 dialogues across 3 domains."))

        sanitized = sanitize_claim_fallback(
            "在超参数设置部分，本文参照目标方法配置，将隐藏维度设为512。",
            "SemanticParser",
        )
        self.assertNotIn("本文参照", sanitized)
        self.assertIn("SemanticParser", sanitized)

    def test_programmatic_hard_gate_rules(self) -> None:
        claims_index = {
            "c_pos": {
                "claim_id": "c_pos",
                "work_id": "W1",
                "edge_id": "edge:W1<-W2",
                "tier": 1,
                "modification": "structural_or_architectural",
                "ocr_superscript_warning": None,
                "raw_text": "MethodA 加入 <B>、</B> 特殊 token 并将步数设为 32。",
                "all_body_quotes": [{"text": "We insert <B> and </B> with 32 steps."}],
            },
            "c_cfg": {
                "claim_id": "c_cfg",
                "work_id": "W1",
                "edge_id": "edge:W1<-W3",
                "tier": 1,
                "modification": "config_or_hyperparam",
                "ocr_superscript_warning": None,
                "raw_text": "MethodB 将维度设为 512 和 128。",
                "all_body_quotes": [{"text": "dimension is set to 512 and 128."}],
            },
            "c_ocr": {
                "claim_id": "c_ocr",
                "work_id": "W1",
                "edge_id": "edge:W1<-W4",
                "tier": 3,
                "modification": "not_applicable",
                "ocr_superscript_warning": "原文摘录中数值 105 可能存在 PDF 上标扁平化",
                "raw_text": "requires 105 dialogues",
                "all_body_quotes": [{"text": "requires 105 dialogues"}],
            },
        }
        # Legitimate technical tokens like <B> must pass!
        errs_ok = check_unit_programmatic(
            text="MethodA 在骨干改造中加入 <B>、</B> 特殊 token，推理沿用 32 步配置以支持声音事件控制。",
            claim_ids=["c_pos"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_pos"]],
            work_id="W1",
        )
        self.assertEqual(errs_ok, [])

        # Person-drift ("本文参照") must be blocked
        errs_drift = check_unit_programmatic(
            text="在超参数设置部分，本文参照目标方法的维度配置，设为 512 和 128，尚不足以确认完整模型采用。",
            claim_ids=["c_cfg"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_cfg"]],
            work_id="W1",
        )
        self.assertTrue(any("人称穿越" in e for e in errs_drift))

        # Config-only claim without qualification must be blocked
        errs_cfg = check_unit_programmatic(
            text="MethodB 直接沿用目标工作思路，将解码器维度设为 512 和 128 并完成实验。",
            claim_ids=["c_cfg"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_cfg"]],
            work_id="W1",
        )
        self.assertTrue(any("配置" in e for e in errs_cfg))

        # Hallucinated number must be blocked
        errs_num = check_unit_programmatic(
            text="MethodA 加入 <B> 特殊 token，性能提升 47.5% 并显著加速。",
            claim_ids=["c_pos"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_pos"]],
            work_id="W1",
        )
        self.assertTrue(any("47.5" in e for e in errs_num))

        # Flattened OCR power number 105 must be blocked when flagged
        errs_ocr = check_unit_programmatic(
            text="后续研究指出原策略优化需要 105 次对话，因此难以直接与人类交互。",
            claim_ids=["c_ocr"],
            scope_kind="background_and_boundary",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_ocr"]],
            work_id="W1",
        )
        self.assertTrue(any("105" in e for e in errs_ocr))

        # Typo or cross-paper leaked technical token must be blocked
        errs_typo = check_unit_programmatic(
            text="MethodA 加入 <B>、</B> 特殊 token，并使用 FAKE-CLAP 与 UNBOUND99 数据集完成实验。",
            claim_ids=["c_pos"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_pos"]],
            work_id="W1",
        )
        self.assertTrue(any("FAKE-CLAP" in e for e in errs_typo))
        self.assertTrue(any("UNBOUND99" in e for e in errs_typo))

        # Portrait included-count mismatch, ungrounded DB names & wrong first-author surname must be blocked
        errs_port = check_unit_programmatic(
            text="本次抽样 15 篇，全文可读 9 篇，正向纳入 9 篇，均为背景引用。",
            claim_ids=[],
            scope_kind="background_and_boundary",
            claims_index=claims_index,
            allowed_source_obj={"total": 15, "read": 9, "included": 0},
            require_claims=False,
            portrait_expected_included=0,
        )
        self.assertTrue(any("矛盾" in e for e in errs_port))

        errs_db = check_unit_programmatic(
            text="我们对 Web of Science 与 Scopus 多源数据进行交叉核验，覆盖 IEEE/ISAC 荣誉，共计 all_tier12 与 Tier1/2 若干。",
            claim_ids=[],
            scope_kind="background_and_boundary",
            claims_index=claims_index,
            allowed_source_obj={"sources": ["OpenAlex", "ORCID"], "honors": ["IEEE Fellow", "ISCA Fellow"]},
            require_claims=False,
        )
        self.assertTrue(any("Web of Science" in e for e in errs_db))
        self.assertTrue(any("ISAC" in e for e in errs_db))
        self.assertTrue(any("内部字段名" in e for e in errs_db))

        claims_index["c_auth"] = {
            "claim_id": "c_auth",
            "work_id": "W1",
            "edge_id": "edge:W1<-W5",
            "tier": 1,
            "modification": "partial_component",
            "ocr_superscript_warning": None,
            "citing_short_title": "AlphaParser",
            "citing_first_author": "Alice Chen",
            "raw_text": "AlphaParser 扩展目标模型。",
            "all_body_quotes": [{"text": "We extend the base model."}],
        }
        errs_auth = check_unit_programmatic(
            text="AlphaParser（Smith et al., 2022）选用目标模型作为基础架构并进行扩展。",
            claim_ids=["c_auth"],
            scope_kind="positive_impact",
            claims_index=claims_index,
            allowed_source_obj=[claims_index["c_auth"]],
            work_id="W1",
        )
        self.assertTrue(any("Chen" in e and "Smith" in e for e in errs_auth))

    def test_plan_normalization_enforces_full_tier12_coverage(self) -> None:
        dossier = {
            "works": [
                {
                    "work_id": "W1",
                    "tier12_claim_ids": ["c1", "c2"],
                    "tier3_claim_ids": ["c3"],
                    "claims": [
                        {"claim_id": "c1", "tier": 1, "edge_id": "e1", "is_target_limit": False},
                        {"claim_id": "c2", "tier": 2, "edge_id": "e2", "is_target_limit": False},
                        {"claim_id": "c3", "tier": 3, "edge_id": "e3", "is_target_limit": False},
                    ],
                }
            ]
        }
        # Deliberately drop c2 in the LLM plan and mix c3 into positive_impact
        raw_plan = OutlinePlan(
            works=[
                WorkPlan(
                    work_id="W1",
                    narrative_focus="test",
                    subsections=[
                        SubsectionPlan(
                            subsection_id="s1",
                            title="方法扩展",
                            scope_kind="positive_impact",
                            claim_ids=["c1", "c3"],
                            synthesis_angle="a",
                        )
                    ],
                )
            ],
            cross_work_themes=["主题一"],
        )
        norm = normalize_plan(raw_plan, dossier)
        pos_ids = {
            cid
            for s in norm.works[0].subsections
            if s.scope_kind == "positive_impact"
            for cid in s.claim_ids
        }
        self.assertEqual(pos_ids, {"c1", "c2"})
        self.assertTrue(any(s.scope_kind != "positive_impact" for s in norm.works[0].subsections))

    def test_cache_validation_rejects_tampering_and_missing_tier12(self) -> None:
        source = ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        view, _ = load_report_view_from_snapshot(source)
        ctx = _report_context(view, include_reader_links=True)
        dossier = build_dossier(ctx, view)

        works_sec = {}
        for w in dossier["works"]:
            units = [
                {
                    "unit_id": f"{w['work_id']}:u1",
                    "text": "测试陈述内容覆盖全部一二档主张。",
                    "claim_ids": list(w["tier12_claim_ids"]),
                    "quote_claim_id": None,
                    "accepted": True,
                }
            ] if w["tier12_claim_ids"] else []
            works_sec[w["work_id"]] = {
                "work_id": w["work_id"],
                "portrait": "画像。",
                "subsections": [
                    {
                        "subsection_id": "s1",
                        "title": "小节",
                        "scope_kind": "positive_impact",
                        "excluded_from_positive_stats": False,
                        "units": units,
                    }
                ],
                "exploratory_note": None,
            }

        valid_cache = {
            "schema_version": SCHEMA_VERSION,
            "source_sha256": digest(canonical_dossier_for_digest(dossier)),
            "prompts_sha256": prompts_digest(),
            "sections": {
                "executive": {"abstract": "摘要", "keywords": ["a"], "method_intro": "方法", "sampling_note": "抽样"},
                "works": works_sec,
                "discussion": {
                    "honors_commentary": "荣誉",
                    "ecosystem_commentary": "开源",
                    "cross_work_paragraphs": [],
                    "robustness_intro": "稳健",
                    "limitations": "局限",
                },
            },
        }
        valid_cache["checksum"] = digest(valid_cache)
        self.assertIsNotNone(validate_v5_cache(valid_cache, dossier))

        # Tampered prompts_sha256 fails
        bad_prompt = dict(valid_cache)
        bad_prompt.pop("checksum")
        bad_prompt["prompts_sha256"] = "0" * 64
        bad_prompt["checksum"] = digest(bad_prompt)
        with self.assertRaises(ValueError):
            validate_v5_cache(bad_prompt, dossier)

        # Tampered checksum fails
        bad_sum = dict(valid_cache, checksum="deadbeef")
        with self.assertRaises(ValueError):
            validate_v5_cache(bad_sum, dossier)

    def test_offline_fallback_protection_and_standalone_html(self) -> None:
        source = ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        with self.assertRaises(SnapshotValidationError):
            rerender_snapshot_report(source, academic={}, export_pdf=False)

        with tempfile.TemporaryDirectory() as tmp:
            # Foreign snapshot protection
            other = Path(tmp) / "other_snap"
            other.mkdir()
            for filename in ("manifest.json", "evidence.json", "report.html"):
                (other / filename).write_text("original", encoding="utf-8")
            with self.assertRaises(SnapshotValidationError):
                rerender_snapshot_report(
                    source, academic={}, export_pdf=False, output_html_path=other / "report.html"
                )
            self.assertEqual((other / "report.html").read_text(encoding="utf-8"), "original")

            # Standalone offline fallback HTML rendering
            out_html = Path(tmp) / "v5_out" / "report.html"
            rerender_snapshot_report(source, academic={}, export_pdf=False, output_html_path=out_html)
            page = out_html.read_text(encoding="utf-8")
            view, _ = load_report_view_from_snapshot(source)
            self.assertEqual(page, render_report_view_html(view, academic={}))
            ids = re.findall(r'\sid="([^"]+)"', page)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertFalse(set(re.findall(r'href="#([^"]+)"', page)) - set(ids))
            self.assertEqual(
                page.count('class="tiered-summary"'), len(view.coverage["per_representative_work"])
            )
            self.assertEqual(page.count("<h1>"), 1)
            self.assertNotIn("<script", page)
            self.assertIn("<svg", page)
            self.assertIn("表 6", page)
            self.assertIn("参考文献", page)
            self.assertIn('id="bib-1"', page)

            evidence = json.loads((source / "evidence.json").read_text(encoding="utf-8"))
            raw = html.unescape(re.sub(r"<[^>]*>", "", page.split('id="claim-index"', 1)[1]))
            for claim in evidence["claims"]:
                self.assertIn(claim["text"], raw)
            for ev in evidence["evidence"]:
                self.assertIn("ev-" + ev["display_id"].strip("[]"), ids)

    def test_editorial_text_preserves_qualifications(self) -> None:
        text = "方法应用于输入编码" * 16 + "；仅限验证集，未用于训练。"
        self.assertEqual(editorial_text(text), text)

    def test_truncate_clean_respects_boundaries(self) -> None:
        raw = (
            "Compared to the highly optimized BaselineA, MethodX matches its robustness "
            "7https://example.org/footer and achieves faster inference across multiple benchmarks "
            "while maintaining strong generalization on unseen speakers in zero-shot evaluation."
        )
        short = truncate_clean(raw, 110)
        self.assertNotIn("http", short)
        self.assertTrue(short.endswith("…"))
        self.assertLessEqual(len(short), 112)
        # Ensure we did not cut mid-word right before the ellipsis
        word_before = short[:-1].rstrip(" ,;:-").split()[-1]
        self.assertIn(word_before, clean_quote(raw).split())

    def test_anchor_unit_sentences_lossless_and_accurate(self) -> None:
        text = (
            "AlphaNet 将基础骨干扩展为双向流匹配架构并引入流式缓存；"
            "BetaSpeech 复用公开数据集构建多说话人评估基准。"
            "其余研究则补充了跨语种验证。"
        )
        groups = [
            {
                "bib_num": 5,
                "ev_badges": [{"display_id": "[E010]", "anchor": "E010"}],
                "aliases": ["AlphaNet"],
            },
            {
                "bib_num": 8,
                "ev_badges": [{"display_id": "[E020]", "anchor": "E020"}],
                "aliases": ["BetaSpeech"],
            },
            {
                "bib_num": 12,
                "ev_badges": [{"display_id": "[E030]", "anchor": "E030"}],
                "aliases": ["GammaUnmentioned"],
            },
        ]
        segs = anchor_unit_sentences(text, groups)
        # Prose must be reconstructed verbatim with zero mutation
        self.assertEqual("".join(s["body"] + s["punct"] for s in segs), text)
        self.assertEqual(len(segs), 3)
        # Clause 0 gets AlphaNet [5]/[E010] before '；'
        self.assertEqual(segs[0]["cite_nums"], [5])
        self.assertEqual([b["anchor"] for b in segs[0]["ev_badges"]], ["E010"])
        self.assertFalse(segs[0]["after_punct"])
        # Clause 1 gets BetaSpeech [8]/[E020] before '。'
        self.assertEqual(segs[1]["cite_nums"], [8])
        self.assertEqual([b["anchor"] for b in segs[1]["ev_badges"]], ["E020"])
        # Clause 2 has no direct match, so unmatched GammaUnmentioned falls back to trailing
        self.assertEqual(segs[2]["cite_nums"], [])
        self.assertEqual(segs[2]["trailing_cite_nums"], [12])
        self.assertEqual([b["anchor"] for b in segs[2]["trailing_ev_badges"]], ["E030"])

        # All bib numbers & badges preserved exactly once
        all_bibs = [n for s in segs for n in (*s["cite_nums"], *s.get("trailing_cite_nums", []))]
        all_anchors = [
            b["anchor"] for s in segs for b in (*s["ev_badges"], *s.get("trailing_ev_badges", []))
        ]
        self.assertEqual(sorted(all_bibs), [5, 8, 12])
        self.assertEqual(sorted(all_anchors), ["E010", "E020", "E030"])

    def test_v51_core_appendix_anchors_and_zero_body_pdf_links(self) -> None:
        source = ROOT / "outputs/sjtu_yukai_20261219_final_complete/agent/snap_20261219T025416Z"
        view, _ = load_report_view_from_snapshot(source)
        ctx = _report_context(view, include_reader_links=True)
        paper = compose(ctx, view, {})
        page = render_report_view_html(view, academic={})

        # Global ID uniqueness, zero dangling # hrefs, zero <script>
        ids = re.findall(r'\sid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        href_anchors = set(re.findall(r'href="#([^"]+)"', page))
        self.assertFalse(href_anchors - set(ids))
        self.assertNotIn("<script", page)

        # Core appendix items exist and have distinct core-ev-* IDs that never collide with ev-*
        core_ids = {i for i in ids if i.startswith("core-ev-")}
        rec_ev_ids = {i for i in ids if i.startswith("ev-")}
        ref_ev_ids = {i for i in ids if i.startswith("ref-ev-")}
        self.assertEqual(len(core_ids), paper["core_appendix"]["total_count"])
        self.assertGreater(len(core_ids), 0)
        self.assertTrue(core_ids.isdisjoint(rec_ev_ids))
        self.assertEqual(
            {i.removeprefix("core-ev-") for i in core_ids},
            set(paper["core_anchors"]),
        )
        self.assertEqual(
            {i.removeprefix("ref-ev-") for i in ref_ev_ids},
            set(paper["body_ref_anchors"]),
        )

        # Back-to-body links in #records appear ONLY for anchors actually referenced in the body
        back_targets = set(re.findall(r'class="back-to-body"\s+href="#ref-ev-([^"]+)"', page))
        self.assertEqual(back_targets, set(paper["body_ref_anchors"]))

        # Every .printonly [E###] link inside the article body points strictly to #core-ev-*, NEVER an external .pdf
        article_part = page.split('<section class="core-ev-appendix"', 1)[0]
        printonly_links = re.findall(r'<a[^>]*class="printonly[^"]*"[^>]*href="([^"]+)"', article_part)
        self.assertGreater(len(printonly_links), 0)
        for href in printonly_links:
            self.assertTrue(href.startswith("#core-ev-"), f"Unexpected printonly body link: {href}")
            self.assertNotIn(".pdf", href.lower())

        # Screen-only tooltips use data-tip attribute without extra text nodes
        self.assertIn('data-tip="', article_part)


if __name__ == "__main__":
    unittest.main()
