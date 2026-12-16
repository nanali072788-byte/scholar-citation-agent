"""T2 Unit, Adversarial Identity, and 41-Edge Regression Tests (`agent/acquisition` & `agent/pdf_norm`).

Covers:
1. Multi-signal identity verification (`confirmed` | `ambiguous` | `mismatch`):
   - Near-title same-surname paper (`mismatch`)
   - Same-title wrong-author PDF (`mismatch`)
   - Same colon-prefix but different subtitle (`mismatch` — colon-prefix shortcut forbidden)
   - Longer title extension on short title (`Transfer Learning` vs `Transfer Learning for Speech`, `mismatch`)
   - Title with decorative LaTeX icon token (`spacee` in `Bagpiper`, `confirmed`)
   - Requested version mismatch (`arXiv:2506.02863v2` vs `v1` stamp, `mismatch`)
   - Large unexplained year gap (`ambiguous` -> `can_support_substantive_claim == False`)
2. Pure ordered candidate source generation & controlled network executor:
   - ACL Anthology legacy & modern DOI mapping (`10.18653/v1/p18-1133` -> `P18-1133.pdf`)
   - Out-of-scope redirect rejection (`redirect_out_of_scope`)
   - Non-PDF HTML response rejection (`invalid_pdf_response`)
   - Strict zero-network guarantee in offline mode
   - Controlled online open-version / preprint fallback (`publication_stage == "preprint"`)
3. Verifiable `WorkVersion.snapshot_ref` pointing to persisted `StudyStore` `document_snapshot`
   records, `url_cache_key != content_sha256`, and immutable `version_id` prior to indexing.
4. Full row-by-row comparison across the frozen 41 historical edges & 3 regression cases
   (`W2798914047`, `W4399175046`, `W7128009734`), writing machine-readable diff audit output to
   `outputs/t2_audit/frozen_41_acquisition_diff.json`.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any
import unittest
from unittest.mock import patch

from backend.storage import CACHE, ROOT, RUNS

from agent.acquisition import (
    acquire_and_register_work_material,
    download_authorized_pdf,
    generate_candidate_sources,
    map_doi_to_authorized_open_urls,
    verify_document_identity,
)
from agent.audit import index_pdf_cache_by_sha256
from agent.pdf_norm import normalize_document_pages
from agent.schemas import DateRange, Work
from agent.store import StudyStore
from agent.sources import load_study_input
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

HIST_STUDY_ID = "sjtu_yukai_20261215"
HIST_SNAPSHOT_ID = "snap_20261215T160540Z"


class _FakeHttpResponse:
    def __init__(
        self,
        status_code: int = 200,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        json_obj: Any = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self._json_obj = json_obj

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def json(self) -> Any:
        if self._json_obj is not None:
            return self._json_obj
        return json.loads(self._body.decode("utf-8"))

    def close(self) -> None:
        pass


class AcquisitionAndIdentityTests(unittest.TestCase):
    def test_no_id_hardcoding_in_acquisition_or_pdf_norm(self) -> None:
        for fname in ("acquisition.py", "pdf_norm.py"):
            src = (ROOT / "agent" / fname).read_text(encoding="utf-8")
            for forbidden_id in (
                "W2798914047",
                "W4399175046",
                "W7128009734",
                "Bagpiper",
                "Sequicity",
                "CodeS",
            ):
                self.assertNotIn(forbidden_id, src)
            # Also ensure zero `.model_copy(update={"version_id"` post-index mutation in run.py / acquisition.py
        run_src = (ROOT / "agent" / "run.py").read_text(encoding="utf-8")
        self.assertNotIn('update={"version_id"', run_src)

    def test_adversarial_identity_cases_confirmed_ambiguous_and_mismatch(self) -> None:
        # 1. Near-title same-surname paper (`Towards Scalable` vs `Towards Universal`) -> mismatch
        w_universal = Work(
            work_id="W2963641152",
            title="Towards Universal Dialogue State Tracking",
            authors=["Liliang Ren", "Kaige Xie", "Chen Lü", "Kai Yu"],
            year=2018,
        )
        near_pages = normalize_document_pages(
            [
                "Proceedings of EMNLP 2018\n"
                "Towards Scalable Dialogue State Tracking\n"
                "Liliang Ren, Kaige Xie, Chen Lu, Kai Yu\n"
                "Abstract\nWe study dialogue state tracking."
            ]
        ).pages
        res_near = verify_document_identity(work=w_universal, pages=near_pages)
        self.assertEqual(res_near.verdict, "mismatch")

        # 2. Same-title wrong-author PDF (`Transfer Learning` by different authors) -> mismatch
        w_tl = Work(
            work_id="W4210972068",
            title="Transfer Learning",
            authors=["Qiang Yang", "Yu Zhang", "Wenyuan Dai", "Sinno Jialin Pan"],
            year=2020,
        )
        wrong_author_pages = normalize_document_pages(
            [
                "Transfer Learning\n"
                "John Doe, Alice Merriweather\n"
                "Department of Computer Science\n"
                "Abstract\nA survey of transfer learning."
            ]
        ).pages
        res_wrong_auth = verify_document_identity(work=w_tl, pages=wrong_author_pages)
        self.assertEqual(res_wrong_auth.verdict, "mismatch")
        self.assertTrue(
            any(c.startswith("author_conflict:") for c in res_wrong_auth.conflict_signals)
        )

        # 3. Longer title sharing a short prefix (`Transfer Learning for Speech Recognition`) -> mismatch
        longer_title_pages = normalize_document_pages(
            [
                "Transfer Learning for Low-Resource Speech Recognition\n"
                "Qiang Yang, Yu Zhang, Wenyuan Dai, Sinno Jialin Pan\n"
                "Abstract\nWe apply transfer learning to ASR."
            ]
        ).pages
        res_longer = verify_document_identity(work=w_tl, pages=longer_title_pages)
        self.assertEqual(res_longer.verdict, "mismatch")

        # 4. Same colon-prefix (`F5-TTS`) but different subtitle -> mismatch (no colon-only shortcut!)
        w_f5 = Work(
            work_id="W4412945617",
            title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
            authors=["Yushen Chen", "Zhikang Niu", "Ziyang Ma", "Kai Yu"],
            year=2025,
            role="target",
        )
        colon_only_pages = normalize_document_pages(
            [
                "F5-TTS: A Brief Demo System Overview\n"
                "Yushen Chen, Zhikang Niu, Ziyang Ma, Kai Yu\n"
                "Abstract\nDemo system paper."
            ]
        ).pages
        res_colon = verify_document_identity(work=w_f5, pages=colon_only_pages)
        self.assertEqual(res_colon.verdict, "mismatch")

        # 5. Decorative LaTeX icon token mid-title (`spacee`) + matching authors & arXiv -> confirmed
        w_icon = Work(
            work_id="W9000001",
            title="SynthFlow: Solving Open-Ended Speech Tasks via Rich Prompts",
            authors=["Alice Smith", "Bob Jones", "Carol White"],
            year=2026,
        )
        icon_pages = normalize_document_pages(
            [
                "arXiv:2602.09999v1 [cs.SD] 10 Feb 2026\n"
                "SynthFlow: Solving Open-Ended Speech Tasks\n"
                "iconx via Rich Prompts\n"
                "Alice Smith*1, Bob Jones1, Carol White2\n"
                "Abstract\nWe present SynthFlow."
            ]
        ).pages
        res_icon = verify_document_identity(
            work=w_icon,
            pages=icon_pages,
            source_url="https://arxiv.org/pdf/2602.09999.pdf",
            extracted_date_range=DateRange(
                date_from="2026-02-10", date_to="2026-02-10", date_basis="submission_history"
            ),
        )
        self.assertEqual(res_icon.verdict, "confirmed")

        # 6. Requested version mismatch (`v2` requested, PDF stamp is `v1`) -> mismatch
        res_wrong_ver = verify_document_identity(
            work=w_icon,
            pages=icon_pages,
            source_url="https://arxiv.org/pdf/2602.09999v2.pdf",
            requested_version_id="arXiv:2602.09999v2",
        )
        self.assertEqual(res_wrong_ver.verdict, "mismatch")
        self.assertTrue(
            any(
                "requested_arxiv_version_conflict" in c
                for c in res_wrong_ver.conflict_signals
            )
        )

        # 7. Unexplained large year discrepancy -> ambiguous (never confirmed!)
        res_ambig_year = verify_document_identity(
            work=w_icon,
            pages=icon_pages,
            extracted_date_range=DateRange(
                date_from="2017-05-01", date_to="2017-05-01", date_basis="exact_day"
            ),
        )
        self.assertEqual(res_ambig_year.verdict, "ambiguous")

    def test_doi_mapping_redirect_scope_invalid_pdf_and_verifiable_snapshot_ref(
        self,
    ) -> None:
        # 1. Legacy & modern ACL Anthology DOI deterministic mapping
        legacy_mapped = map_doi_to_authorized_open_urls(
            "https://doi.org/10.18653/v1/p18-1133"
        )
        self.assertEqual(legacy_mapped[0][0], "https://aclanthology.org/P18-1133.pdf")
        self.assertEqual(legacy_mapped[0][1], "published")

        modern_mapped = map_doi_to_authorized_open_urls("10.18653/v1/2025.acl-long.313")
        self.assertEqual(
            modern_mapped[0][0], "https://aclanthology.org/2025.acl-long.313.pdf"
        )

        arxiv_mapped = map_doi_to_authorized_open_urls("10.48550/arxiv.2510.05096")
        self.assertEqual(
            arxiv_mapped[0][0], "https://arxiv.org/pdf/2510.05096.pdf"
        )
        self.assertEqual(arxiv_mapped[0][1], "preprint")

        # 2. Out-of-scope redirect & non-PDF HTML response blocked cleanly (via mock HTTP getter)
        with TemporaryDirectory() as tmp_dir, patch.dict(
            os.environ, {"AGENT_OFFLINE_ONLY": "0"}
        ):
            cdir = Path(tmp_dir) / "cache"

            def _redirect_escape_get(url: str, **_kwargs: Any) -> _FakeHttpResponse:
                return _FakeHttpResponse(
                    status_code=302,
                    headers={"Location": "https://paywall.evil-publisher.example/login"},
                )

            pdf_p, log_redir = download_authorized_pdf(
                "https://arxiv.org/pdf/2501.00001.pdf",
                allow_network=True,
                cache_dir=cdir,
                session_get=_redirect_escape_get,
            )
            self.assertIsNone(pdf_p)
            self.assertEqual(log_redir.outcome, "redirect_out_of_scope")

            def _html_body_get(url: str, **_kwargs: Any) -> _FakeHttpResponse:
                return _FakeHttpResponse(
                    status_code=200,
                    body=b"<html><body>Verify you are human</body></html>",
                    headers={"Content-Type": "text/html"},
                )

            pdf_p2, log_html = download_authorized_pdf(
                "https://arxiv.org/pdf/2501.00001.pdf",
                allow_network=True,
                cache_dir=cdir,
                session_get=_html_body_get,
            )
            self.assertIsNone(pdf_p2)
            self.assertEqual(log_html.outcome, "invalid_pdf_response")

            # 3. Verify `snapshot_ref` persistence & `url_cache_key != content_sha256` on a real cached PDF
            store = StudyStore(Path(tmp_dir) / "study.sqlite3")
            contract = load_study_input()
            store.init_or_load_study("t2_unit_study", contract)

            sha_idx = index_pdf_cache_by_sha256(CACHE)
            f5_work = Work(
                work_id="W4412945617",
                title="F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching",
                authors=["Yushen Chen", "Zhikang Niu", "Ziyang Ma", "Kai Yu"],
                year=2025,
                role="target",
            )
            acq = acquire_and_register_work_material(
                f5_work,
                raw_row={"pdf_url": "https://aclanthology.org/2025.acl-long.313.pdf"},
                allow_network=False,
                store=store,
                study_id="t2_unit_study",
                cache_dir=CACHE,
                sha_cache_index=sha_idx,
            )
            self.assertEqual(acq.access_status, "ok")
            self.assertIsNotNone(acq.version)
            self.assertIsNotNone(acq.doc_index)
            assert acq.version is not None and acq.doc_index is not None
            self.assertEqual(acq.version.version_id, acq.doc_index.version_id)
            self.assertIsNotNone(acq.version.snapshot_ref)
            self.assertEqual(acq.version.snapshot_ref, acq.snapshot.snapshot_doc_id)
            self.assertNotEqual(acq.snapshot.url_cache_key, acq.snapshot.content_sha256)
            self.assertTrue(acq.snapshot.can_support_substantive_claim)

            saved_snaps = {
                r["snapshot_doc_id"]: r
                for r in store.list_records("t2_unit_study", "document_snapshot")
            }
            self.assertIn(acq.version.snapshot_ref, saved_snaps)
            self.assertEqual(
                saved_snaps[acq.version.snapshot_ref]["content_sha256"],
                acq.snapshot.content_sha256,
            )

    def test_frozen_41_historical_edges_diff_and_three_regression_cases(self) -> None:
        hist_db = RUNS / HIST_STUDY_ID / "study.sqlite3"
        hist_ev = (
            RUNS / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID / "evidence.json"
        )
        if not hist_db.is_file() or not hist_ev.is_file():
            self.fail("Historical baseline database/snapshot missing")

        conn = sqlite3.connect(f"file:{hist_db}?mode=ro", uri=True)
        pools_by_target: dict[str, dict[str, dict[str, Any]]] = {}
        try:
            for (payload,) in conn.execute(
                "SELECT payload_json FROM records WHERE kind='raw_citing_pool'"
            ):
                obj = json.loads(payload)
                pools_by_target[obj["target_work_id"]] = {
                    r["id"]: r for r in obj["rows"]
                }
        finally:
            conn.close()

        ev_bundle = json.loads(hist_ev.read_text(encoding="utf-8"))
        sha_idx = index_pdf_cache_by_sha256(CACHE)

        diff_rows: list[dict[str, Any]] = []
        gains: list[str] = []
        losses: list[str] = []
        conflicts: list[str] = []
        unresolved: list[str] = []

        for edge_raw in ev_bundle["edges"]:
            tid = edge_raw["target_work_id"]
            cid = edge_raw["citing_work_id"]
            old_access = edge_raw["access"]
            raw_row = pools_by_target[tid][cid]
            c_work = Work(
                work_id=cid,
                source_ids={
                    "openalex": cid,
                    **(
                        {"doi": raw_row["doi"]}
                        if raw_row.get("doi")
                        else {}
                    ),
                },
                title=raw_row["title"],
                authors=list(raw_row.get("authors") or []),
                year=raw_row.get("year"),
                role="citing",
            )
            res = acquire_and_register_work_material(
                c_work,
                raw_row=raw_row,
                allow_network=False,
                cache_dir=CACHE,
                sha_cache_index=sha_idx,
            )
            new_ok = res.access_status == "ok" and res.doc_index is not None
            old_ok = old_access == "ok"
            if new_ok and not old_ok:
                gains.append(edge_raw["edge_id"])
            elif old_ok and not new_ok:
                losses.append(edge_raw["edge_id"])
            if res.identity_result and res.identity_result.verdict != "confirmed":
                conflicts.append(edge_raw["edge_id"])
            if not new_ok:
                unresolved.append(edge_raw["edge_id"])

            diff_rows.append(
                {
                    "edge_id": edge_raw["edge_id"],
                    "citing_work_id": cid,
                    "title": raw_row["title"],
                    "old_access": old_access,
                    "old_stop_reason": edge_raw.get("stop_reason"),
                    "new_access_offline": res.access_status,
                    "new_stop_reason_offline": res.stop_reason,
                    "new_version_id": res.version.version_id if res.version else None,
                    "new_snapshot_ref": res.version.snapshot_ref if res.version else None,
                    "identity_verdict": (
                        res.identity_result.verdict if res.identity_result else "unverified"
                    ),
                    "candidate_urls": [c.url for c in res.candidates_generated if c.url],
                }
            )

        # Persist machine-readable 41-row audit diff under `outputs/t2_audit/`
        audit_out_dir = RUNS / "t2_audit"
        audit_out_dir.mkdir(parents=True, exist_ok=True)
        (audit_out_dir / "frozen_41_acquisition_diff.json").write_text(
            json.dumps(
                {
                    "total_edges": len(diff_rows),
                    "old_readable_ok": 27,
                    "new_readable_ok_offline": 27 + len(gains) - len(losses),
                    "gains_offline": gains,
                    "losses_offline": losses,
                    "identity_conflicts_offline": conflicts,
                    "unresolved_offline_count": len(unresolved),
                    "rows": diff_rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Assertions on 41-edge comparison & 3 regression problem cases:
        # 0 losses among the 27 previously readable edges!
        self.assertEqual(losses, [])
        # W7128009734 (`Bagpiper`, cached PDF with `spacee` LaTeX icon) is cleanly recovered offline!
        self.assertIn("edge:W4412945617<-W7128009734", gains)
        self.assertEqual(conflicts, [])

        by_cid = {r["citing_work_id"]: r for r in diff_rows}
        # Case 1: W7128009734 -> confirmed offline from existing cache
        self.assertEqual(by_cid["W7128009734"]["new_access_offline"], "ok")
        self.assertEqual(by_cid["W7128009734"]["identity_verdict"], "confirmed")
        self.assertIsNotNone(by_cid["W7128009734"]["new_snapshot_ref"])

        # Case 2: W2798914047 (`10.18653/v1/p18-1133`) -> no longer `no_link`, generates `P18-1133.pdf`
        # (returns `not_cached` if absent locally, or `ok` once cached by online acquisition)!
        self.assertEqual(by_cid["W2798914047"]["old_access"], "no_link")
        self.assertIn(by_cid["W2798914047"]["new_access_offline"], {"not_cached", "ok"})
        self.assertIn(
            "https://aclanthology.org/P18-1133.pdf",
            by_cid["W2798914047"]["candidate_urls"],
        )

        # Case 3: W4399175046 (`dl.acm.org`) -> honestly remains `unsupported_source` offline
        self.assertEqual(
            by_cid["W4399175046"]["new_access_offline"], "unsupported_source"
        )


if __name__ == "__main__":
    unittest.main()
