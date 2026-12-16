"""F6 tests: Locked blind prediction (`predict-locked`) and deterministic gold evaluation (`evaluate-locked`) on synthetic fixtures."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pymupdf

from backend.storage import CACHE, ROOT

from agent.audit import check_blind_test_isolation, index_pdf_cache_by_sha256
from agent.blind_eval import (
    evaluate_locked_predictions,
    predict_locked_blind_set_async,
)
from agent.schemas import (
    Contribution,
    DateRange,
    Evidence,
    EvidenceLocator,
    Work,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


def _make_synthetic_pdf(path: Path, pages_text: list[str]) -> str:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 72), txt, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    path.write_bytes(pdf_bytes)
    return hashlib.sha256(pdf_bytes).hexdigest()


class _FakeBlindClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> dict[str, Any]:
                outer.calls.append(kwargs)
                if not outer._responses:
                    raise AssertionError("Unexpected extra LLM call in _FakeBlindClient")
                txt = json.dumps(outer._responses.pop(0), ensure_ascii=False)
                return {
                    "id": f"chatcmpl_f6_{len(outer.calls)}",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": txt},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
                }

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


class F6LockedBlindPipelineTests(unittest.IsolatedAsyncioTestCase):
    def test_real_locked_27_manifest_physical_hashes_and_zero_dev_or_c5_overlap(self) -> None:
        """Programmatic contract check on `blind_material_lock_27.json` (NO reading of blind paper contents)."""
        lock_path = ROOT / "outputs" / "p2_semantics" / "blind_material_lock_27.json"
        raw = lock_path.read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "abf5a1266a40afad8a52871752e89537ed6dacb59bb05d42f575bb395f568a06",
        )
        lock_doc = json.loads(raw.decode("utf-8"))
        items = lock_doc["items"]
        self.assertEqual(len(items), 27)

        sha_idx = index_pdf_cache_by_sha256(CACHE)
        c5_ev = json.loads(
            (
                ROOT
                / "outputs"
                / "sjtu_yukai_20261216_c5"
                / "agent"
                / "snap_20261216T092405Z"
                / "evidence.json"
            ).read_text(encoding="utf-8")
        )
        c5_citing_wids = {e["citing_work_id"] for e in c5_ev["edges"]}

        readable_cnt = 0
        loss_cnt = 0
        for it in items:
            cwid = it["citing_work_id"]
            self.assertNotIn(cwid, c5_citing_wids)
            eligible, reason = check_blind_test_isolation(
                citing_work_id=cwid,
                title=it.get("title"),
                doi=it.get("doi"),
                identifiers=[it.get("doi") or ""],
                strict_exclude_historical_run=True,
            )
            self.assertTrue(eligible, f"Locked blind item {cwid} contaminated: {reason}")
            lm = it["locked_material"]
            if lm["access_status"] == "ok" and lm["readable_for_annotation"]:
                readable_cnt += 1
                self.assertIn(lm["content_sha256"], sha_idx)
            else:
                loss_cnt += 1
        self.assertEqual(readable_cnt, 19)
        self.assertEqual(loss_cnt, 8)

        # Verify `_resolve_target_works_offline` resolves all 3 target works from real `data/shared/candidates.json`
        from agent.blind_eval import _resolve_target_works_offline

        t_bundle = _resolve_target_works_offline(
            sorted({it["target_work_id"] for it in items}),
            shared_dir=ROOT / "data" / "shared",
            cache_dir=CACHE,
            sha_cache_idx=sha_idx,
        )
        self.assertEqual(
            set(t_bundle.keys()),
            {"W2115101920", "W3175488485", "W4412945617"},
        )

    async def test_synthetic_predict_locked_and_evaluate_locked_end_to_end_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cache_dir = tdir / "cache"
            cache_dir.mkdir()

            # Synthetic PDF 1: dual-role paper (`use` for dataset generation + `compare` in Table 1)
            sha1 = _make_synthetic_pdf(
                cache_dir / "synth1.pdf",
                [
                    "Synthetic Paper One\nAlice Researcher\n1 Method\n"
                    "We use F5-TTS [1] to generate 2,000 synthetic speech samples for our training corpus.\n"
                    "In Table 1, we also compare our system against standalone F5-TTS [1] on WER.\n"
                    "References\n[1] Y. Chen and K. Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech, 2024.\n"
                ],
            )
            # Synthetic PDF 2: readable paper where system abstains (creating 1 false rejection against gold!)
            sha2 = _make_synthetic_pdf(
                cache_dir / "synth2.pdf",
                [
                    "Synthetic Paper Two\nBob Researcher\n1 Related Work\n"
                    "Recent flow-matching TTS models such as F5-TTS [1] remove phoneme duration predictors.\n"
                    "References\n[1] Y. Chen and K. Yu, F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech, 2024.\n"
                ],
            )

            synth_lock = {
                "schema_version": 2,
                "artifact_kind": "blind_pool_synthetic_lock",
                "random_seed": 20261216,
                "llm_calls_executed": 0,
                "predictions_included": False,
                "human_labels_populated": False,
                "total_items": 3,
                "items": [
                    {
                        "item_index": 1,
                        "edge_id": "edge:W4412945617<-W9900000001",
                        "target_work_id": "W4412945617",
                        "citing_work_id": "W9900000001",
                        "title": "Synthetic Paper One",
                        "year": 2025,
                        "doi": "10.9999/synth.1",
                        "blind_stratum": "synth",
                        "locked_material": {
                            "locked_version_id": "ver:W9900000001:2025",
                            "version_label": "2025",
                            "publication_stage": "published",
                            "content_sha256": sha1,
                            "cache_filename": "synth1.pdf",
                            "source_url": "https://example.org/synth1.pdf",
                            "snapshot_ref": "synth1",
                            "access_status": "ok",
                            "identity_verdict": "verified",
                            "page_count": 1,
                            "readable_for_annotation": True,
                            "coverage_disposition": "readable",
                        },
                        "attempts_count": 1,
                        "stop_reason": None,
                    },
                    {
                        "item_index": 2,
                        "edge_id": "edge:W4412945617<-W9900000002",
                        "target_work_id": "W4412945617",
                        "citing_work_id": "W9900000002",
                        "title": "Synthetic Paper Two",
                        "year": 2025,
                        "doi": "10.9999/synth.2",
                        "blind_stratum": "synth",
                        "locked_material": {
                            "locked_version_id": "ver:W9900000002:2025",
                            "version_label": "2025",
                            "publication_stage": "published",
                            "content_sha256": sha2,
                            "cache_filename": "synth2.pdf",
                            "source_url": "https://example.org/synth2.pdf",
                            "snapshot_ref": "synth2",
                            "access_status": "ok",
                            "identity_verdict": "verified",
                            "page_count": 1,
                            "readable_for_annotation": True,
                            "coverage_disposition": "readable",
                        },
                        "attempts_count": 1,
                        "stop_reason": None,
                    },
                    {
                        "item_index": 3,
                        "edge_id": "edge:W4412945617<-W9900000003",
                        "target_work_id": "W4412945617",
                        "citing_work_id": "W9900000003",
                        "title": "Unreadable Coverage Loss Paper",
                        "year": 2025,
                        "doi": "10.9999/synth.3",
                        "blind_stratum": "synth",
                        "locked_material": {
                            "locked_version_id": "ver:W9900000003:none",
                            "version_label": "",
                            "publication_stage": "unknown",
                            "content_sha256": None,
                            "cache_filename": "",
                            "source_url": "",
                            "snapshot_ref": "",
                            "access_status": "no_link",
                            "identity_verdict": "missing",
                            "page_count": 0,
                            "readable_for_annotation": False,
                            "coverage_disposition": "coverage_loss",
                        },
                        "attempts_count": 1,
                        "stop_reason": "no_oa_pdf_link",
                    },
                ],
            }
            lock_file = tdir / "synth_lock.json"
            lock_file.write_text(json.dumps(synth_lock, ensure_ascii=False, indent=2), encoding="utf-8")

            # Parse synth1 to learn exact sentence IDs for our deterministic mock responses
            from agent.audit import parse_pdf_full_document

            d1 = parse_pdf_full_document(cache_dir / "synth1.pdf", version_id="ver:W9900000001:2025", work_id="W9900000001")
            s_use = next(s for s in d1.sentences if "2,000 synthetic speech" in s.text)
            s_cmp = next(s for s in d1.sentences if "Table 1" in s.text)

            target_w = Work(
                work_id="W4412945617",
                title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech",
                authors=["Yushen Chen", "Kai Yu"],
                year=2024,
                role="target",
            )
            custom_targets = {
                "W4412945617": (
                    target_w,
                    DateRange(date_from="2024-01-01", date_to="2024-12-31", date_basis="year_bound"),
                    [Contribution(contribution_id="c:f5", work_id="W4412945617", name="F5-TTS", aliases=["F5-TTS"])],
                    [
                        Evidence(
                            evidence_id="ev:tgt:c",
                            kind="work_contribution",
                            work_id="W4412945617",
                            locator=EvidenceLocator(kind="metadata_record", note="c"),
                            quote="F5-TTS",
                        ),
                        Evidence(
                            evidence_id="ev:tgt:d",
                            kind="date",
                            work_id="W4412945617",
                            locator=EvidenceLocator(kind="metadata_record", note="d"),
                            quote="2024",
                        ),
                    ],
                )
            }

            client = _FakeBlindClient(
                [
                    # Paper 1 Explorer submits 2 distinct claims (`reuse_resource` + `compare`)
                    {
                        "call": {
                            "action": "submit",
                            "version_id": "ver:W9900000001:2025",
                            "proposals": [
                                {
                                    "subject": "Section 1",
                                    "text": "使用F5-TTS生成2000条合成语音用于训练语料。",
                                    "sentence_ids": [s_use.sentence_id],
                                    "reference_entry_ids": ["REF_1"],
                                    "semantics": {
                                        "object": "F5-TTS synthetic speech",
                                        "operation": "use",
                                        "purpose": "dataset_generation",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "Training corpus synthetic speech",
                                        "evidence_ids": [s_use.sentence_id],
                                        "limiting_evidence_ids": [],
                                    },
                                },
                                {
                                    "subject": "Table 1",
                                    "text": "在表1中与独立F5-TTS比较了WER。",
                                    "sentence_ids": [s_cmp.sentence_id],
                                    "reference_entry_ids": ["REF_1"],
                                    "semantics": {
                                        "object": "F5-TTS baseline",
                                        "operation": "compare",
                                        "purpose": "experimental_baseline",
                                        "modification": "none",
                                        "evaluation": None,
                                        "scope": "Table 1 WER comparison",
                                        "evidence_ids": [s_cmp.sentence_id],
                                        "limiting_evidence_ids": [],
                                    },
                                },
                            ],
                        },
                        "observed_ids": [s_use.sentence_id, s_cmp.sentence_id],
                        "gap": "",
                        "reason": "Submit both roles",
                    },
                    {"verdict": "SUPPORTED", "counterexample": None, "strongest_alternative_reading": None, "reason": "ok1"},
                    {"verdict": "SUPPORTED", "counterexample": None, "strongest_alternative_reading": None, "reason": "ok2"},
                    # Paper 2 Explorer abstains
                    {
                        "call": {"action": "abstain", "unresolved_gap": "Simulated abstention on paper 2"},
                        "observed_ids": [],
                        "gap": "Simulated abstention",
                        "reason": "Abstain",
                    },
                ]
            )

            out_dir = tdir / "blind_out"
            pred_summary = await predict_locked_blind_set_async(
                lock_path=lock_file,
                study_id="synth_blind_study",
                output_dir=out_dir,
                cache_dir=cache_dir,
                gateway_client=client,
                custom_target_works=custom_targets,
            )
            self.assertEqual(pred_summary.prediction_partition, "locked_blind_predictions")
            self.assertEqual(pred_summary.total_locked_items, 3)
            self.assertEqual(pred_summary.readable_evaluated_items, 2)
            self.assertEqual(pred_summary.coverage_loss_items, 1)
            self.assertEqual(pred_summary.published_claims_total, 2)
            self.assertEqual(pred_summary.abstained_readable_items, 1)

            preds_path = Path(pred_summary.predictions_file)

            # Guard 1: Blank gold (`human_labels_populated=False`) MUST be rejected!
            blank_gold = {
                "schema_version": 2,
                "sheet_kind": "synthetic_adjudication_blank",
                "human_labels_populated": False,
                "items": synth_lock["items"],
            }
            blank_gold_path = tdir / "blank_gold.json"
            blank_gold_path.write_text(json.dumps(blank_gold), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "human_labels_populated"):
                evaluate_locked_predictions(predictions_path=preds_path, gold_path=blank_gold_path)

            # Guard 2: Populated gold with wrong `content_sha256` MUST fail strict pairing!
            bad_sha_gold = {
                "schema_version": 2,
                "sheet_kind": "synthetic_adjudicated_gold",
                "human_labels_populated": True,
                "items": json.loads(json.dumps(synth_lock["items"])),
            }
            bad_sha_gold["items"][0]["locked_material"]["content_sha256"] = "f" * 64
            bad_sha_gold["items"][0]["adjudicated_gold"] = {"adjudicator_id": "adj1", "gold_claim_units": []}
            bad_sha_gold["items"][1]["adjudicated_gold"] = {"adjudicator_id": "adj1", "gold_claim_units": []}
            bad_sha_gold["items"][2]["adjudicated_gold"] = {"adjudicator_id": None, "gold_claim_units": []}
            bad_sha_path = tdir / "bad_sha_gold.json"
            bad_sha_path.write_text(json.dumps(bad_sha_gold), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Strict pairing mismatch"):
                evaluate_locked_predictions(predictions_path=preds_path, gold_path=bad_sha_path)

            # Valid populated adjudicated gold:
            # - Paper 1 has 2 gold units (`reuse_resource` + `compare` on page 1) -> 2 TP!
            # - Paper 2 has 1 gold unit (`background` on page 1), system abstained -> 1 FN & 1 False Rejection!
            # - Paper 3 is `no_link` coverage loss -> excluded from semantic negatives!
            valid_gold = {
                "schema_version": 2,
                "sheet_kind": "synthetic_adjudicated_gold",
                "human_labels_populated": True,
                "items": json.loads(json.dumps(synth_lock["items"])),
            }
            valid_gold["items"][0]["adjudicated_gold"] = {
                "adjudicator_id": "adj_c",
                "readable": True,
                "coverage_loss": False,
                "gold_claim_units": [
                    {
                        "semantics": {
                            "object": "F5-TTS synthetic speech",
                            "operation": "use",
                            "purpose": "dataset_generation",
                            "modification": "none",
                            "evaluation": None,
                            "scope": "Training corpus",
                        },
                        "evidence_pages": [1],
                        "evidence_quotes": ["generate 2,000 synthetic speech samples"],
                    },
                    {
                        "action": "compare",
                        "evidence_pages": [1],
                        "evidence_quotes": ["compare our system against standalone F5-TTS"],
                    },
                ],
                "adjudication_rationale": "Dual role confirmed.",
            }
            valid_gold["items"][1]["adjudicated_gold"] = {
                "adjudicator_id": "adj_c",
                "readable": True,
                "coverage_loss": False,
                "gold_claim_units": [
                    {
                        "action": "background",
                        "evidence_pages": [1],
                        "evidence_quotes": ["remove phoneme duration predictors"],
                    }
                ],
                "adjudication_rationale": "Related work background.",
            }
            valid_gold["items"][2]["adjudicated_gold"] = {
                "adjudicator_id": "adj_c",
                "readable": False,
                "coverage_loss": True,
                "gold_claim_units": [],
                "adjudication_rationale": "Coverage loss.",
            }
            valid_gold_path = tdir / "valid_gold.json"
            valid_gold_path.write_text(json.dumps(valid_gold), encoding="utf-8")

            eval_out = tdir / "eval_report.json"
            rep = evaluate_locked_predictions(
                predictions_path=preds_path,
                gold_path=valid_gold_path,
                output_path=eval_out,
            )
            self.assertEqual(rep.total_locked_items, 3)
            self.assertEqual(rep.readable_evaluated_items, 2)
            self.assertEqual(rep.coverage_loss_items, 1)
            # 2 TP, 0 FP, 1 FN -> Precision = 1.0, Recall = 2/3 = 0.6667, F1 = 0.8
            self.assertEqual(rep.overall_action_metrics["tp"], 2)
            self.assertEqual(rep.overall_action_metrics["fp"], 0)
            self.assertEqual(rep.overall_action_metrics["fn"], 1)
            self.assertEqual(rep.overall_action_metrics["precision"], 1.0)
            self.assertAlmostEqual(float(rep.overall_action_metrics["recall"]), 0.6667, places=4)
            # Zero-denominator classes (`critique`, `extend`) MUST report `"not_applicable"`, NEVER `0.0` or `1.0`!
            self.assertEqual(rep.per_action_metrics["critique"]["precision"], "not_applicable")
            self.assertEqual(rep.per_action_metrics["critique"]["recall"], "not_applicable")
            self.assertEqual(rep.per_action_metrics["critique"]["f1"], "not_applicable")
            # Citation attribution accuracy = 2/2 = 1.0, Unsupported claim rate = 0/2 = 0.0, False rejection = 1/2 = 0.5
            self.assertEqual(rep.citation_attribution_accuracy["rate"], 1.0)
            self.assertEqual(rep.unsupported_claim_rate["rate"], 0.0)
            self.assertEqual(rep.false_rejection_rate["rate"], 0.5)
            self.assertIsInstance(rep.token_and_cost_metrics["tokens_per_correct_finding"], float)


if __name__ == "__main__":
    unittest.main()
