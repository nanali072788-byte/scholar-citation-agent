"""T0 Baseline & Repeatable Snapshot / Full-Document PDF Slice Audit Tests.

Covers T0 acceptance gates:
1. Offline zero-network guarantee even when `.env` is configured on disk.
2. Read-only replay & 82/82 full-document PDF slice verification on historical snapshot
   `sjtu_yukai_20261215 / snap_20261215T160540Z` (30 unique PDFs, 580 pages, 38 body,
   28 reference_entry, 13 byline, 3 work_contribution), asserting zero file mutation.
3. Cross-page `in_references` state propagation invariant across multi-page bibliographies.
4. Explicit failure on every fault class (missing archive file, missing cache PDF, tampered PDF
   bytes, dropped/out-of-range page, page hash mismatch, wrong character slice coordinates).
5. CLI exit semantics (`--validate-input-only`, `replay --verify-pdf-slices`, `audit-snapshot`).
6. Frozen 300-candidate / 41-edge baseline manifest & citing-work cross-version blind isolation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import socket
from tempfile import TemporaryDirectory
import unittest

from pypdf import PdfReader, PdfWriter

from backend.storage import CACHE, ROOT, RUNS

from agent.__main__ import main as cli_main
from agent.audit import (
    PdfSliceVerificationError,
    _extract_canonical_work_tokens,
    check_blind_test_isolation,
    compute_agent_source_sha256,
    index_pdf_cache_by_sha256,
    load_dev_isolation_manifest,
    verify_pdf_evidence_against_file,
    verify_snapshot_pdf_slices,
)
from agent.reading import normalize_page_text
from agent.report import SnapshotValidationError
from agent.run import replay
from agent.schemas import Evidence
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()

T0_BASELINE_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "t0_baseline_manifest.json"
)
HIST_STUDY_ID = "sjtu_yukai_20261215"
HIST_SNAPSHOT_ID = "snap_20261215T160540Z"


def _snapshot_tree_digests(snap_dir: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(snap_dir.iterdir())
        if p.is_file()
    }


def _rehash_manifest_in_temp_snapshot(temp_snap_dir: Path) -> None:
    m_path = temp_snap_dir / "manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    for fname in list(manifest["files"].keys()):
        fpath = temp_snap_dir / fname
        if fpath.is_file():
            raw = fpath.read_bytes()
            manifest["files"][fname]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest["files"][fname]["size_bytes"] = len(raw)
    m_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class T0BaselineAndPdfAuditTests(unittest.TestCase):
    def test_offline_guard_blocks_network_even_when_dotenv_exists(self) -> None:
        # Even if `.env` exists in ROOT, outbound sockets are hard-blocked in offline tests!
        with self.assertRaises(AssertionError):
            socket.create_connection(("models.sjtu.edu.cn", 443), timeout=1.0)
        with self.assertRaises(AssertionError):
            socket.socket()

    def test_t0_baseline_manifest_and_dev_isolation_manifest_integrity(self) -> None:
        self.assertTrue(T0_BASELINE_FIXTURE.is_file())
        t0 = json.loads(T0_BASELINE_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(t0["git_baseline"]["branch"], "feature/agent")
        self.assertEqual(t0["git_baseline"]["commit_short"], "3461837")

        hist = t0["historical_snapshot_baseline"]
        self.assertEqual(hist["raw_candidate_rows_total"], 300)
        self.assertEqual(hist["edges_total"], 41)
        self.assertEqual(hist["initial_edges"], 36)
        self.assertEqual(hist["supplement_edges"], 5)
        self.assertEqual(hist["readable_fulltext_edges"], 27)
        self.assertEqual(hist["published_claims_total"], 34)
        self.assertEqual(hist["cached_pdf_pages_parsed_total"], 580)
        self.assertEqual(hist["pdf_char_range_evidences_total"], 82)
        self.assertEqual(
            hist["pdf_char_range_by_kind"],
            {
                "body": 38,
                "reference_entry": 28,
                "byline": 13,
                "work_contribution": 3,
            },
        )
        self.assertEqual(len(hist["frozen_41_edges"]), 41)
        self.assertEqual(
            sum(
                len(pool["rows_summary"])
                for pool in hist["frozen_300_candidates_by_target"].values()
            ),
            300,
        )

        # Deterministic agent_source_sha256 excludes tests/ and hidden files
        digest1, files1 = compute_agent_source_sha256(ROOT)
        digest2, files2 = compute_agent_source_sha256(ROOT)
        self.assertEqual(digest1, digest2)
        self.assertEqual(files1, files2)
        self.assertTrue(all(not k.startswith("agent/tests/") for k in files1))

        # Verify dev-contact blind isolation works across different versions of the same work!
        iso = load_dev_isolation_manifest()
        self.assertGreaterEqual(len(iso["mandatory_blind_exclusions"]), 8)

        # StateNet survey v3 was in fixture; alternate v1 or v2 of `1809.08267` MUST ALSO be isolated!
        ok_v2, reason_v2 = check_blind_test_isolation(
            citing_work_id="W9999990001",
            identifiers=["https://arxiv.org/pdf/1809.08267v2.pdf"],
        )
        self.assertFalse(ok_v2)
        self.assertIn("DEV_FIXTURE_STATENET_SURVEY", reason_v2 or "")

        # CapSpeech v1 (`2506.02863v1`) isolated when DEV-CAP used v2 (`2506.02863v2`)
        ok_cap_v1, reason_cap = check_blind_test_isolation(
            identifiers=["arXiv:2506.02863v1"],
        )
        self.assertFalse(ok_cap_v1)
        self.assertIn("DEV_CASE_CAPSPEECH", reason_cap or "")

        # Historical dev-run work excluded when strict_exclude_historical_run=True
        first_hist_cid = hist["frozen_41_edges"][0]["citing_work_id"]
        ok_strict, reason_strict = check_blind_test_isolation(
            citing_work_id=first_hist_cid,
            strict_exclude_historical_run=True,
        )
        self.assertFalse(ok_strict)
        self.assertTrue(bool(reason_strict))

        # Genuinely unseen paper remains eligible for blind evaluation
        ok_fresh, reason_fresh = check_blind_test_isolation(
            citing_work_id="W1234567890",
            title="A Completely Unseen Acoustic Modeling Paper for Blind Test",
            identifiers=["https://arxiv.org/pdf/2611.99999v1.pdf"],
            strict_exclude_historical_run=True,
        )
        self.assertTrue(ok_fresh)
        self.assertIsNone(reason_fresh)

    def test_historical_snapshot_readonly_replay_and_82_of_82_pdf_slices(self) -> None:
        hist_dir = RUNS / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID
        if not hist_dir.is_dir():
            self.fail(f"Historical baseline snapshot missing: {hist_dir}")

        before_digests = _snapshot_tree_digests(hist_dir)

        sha_map = index_pdf_cache_by_sha256(CACHE)
        if not sha_map:
            self.fail("Local data/cache/ has zero PDFs; cannot run T0 82/82 baseline gate")

        rep = replay(
            HIST_STUDY_ID,
            HIST_SNAPSHOT_ID,
            offline=True,
            verify_pdf_slices=True,
            cache_dir=CACHE,
        )
        self.assertTrue(rep.manifest_valid)
        self.assertTrue(rep.coverage_matches_snapshot)
        self.assertEqual(len(rep.published_claim_ids), 34)
        self.assertEqual(len(rep.published_attribution_ids), 13)
        self.assertIsNotNone(rep.pdf_audit)
        assert rep.pdf_audit is not None

        pa = rep.pdf_audit
        self.assertTrue(pa.ok)
        self.assertEqual(pa.unique_pdfs_referenced, 30)
        self.assertEqual(pa.unique_pdfs_verified, 30)
        self.assertEqual(pa.total_pages_parsed, 580)
        self.assertEqual(pa.total_pdf_evidences, 82)
        self.assertEqual(pa.verified_pdf_evidences, 82)
        self.assertEqual(
            pa.verified_by_kind,
            {
                "body": 38,
                "reference_entry": 28,
                "byline": 13,
                "work_contribution": 3,
            },
        )

        # Confirm cross-page `in_references` state propagation matters on this exact baseline
        ev_data = json.loads((hist_dir / "evidence.json").read_text(encoding="utf-8"))
        naive_hash_mismatches = 0
        readers_by_sha: dict[str, PdfReader] = {}
        for raw_ev in ev_data["evidence"]:
            if raw_ev["locator"]["kind"] != "pdf_char_range":
                continue
            c_sha = raw_ev["content_sha256"]
            reader = readers_by_sha.get(c_sha)
            if reader is None:
                reader = PdfReader(sha_map[c_sha])
                readers_by_sha[c_sha] = reader
            pno = raw_ev["locator"]["page"]
            raw_pg = reader.pages[pno - 1].extract_text() or ""
            naive_snap = normalize_page_text(raw_pg, pno)
            if naive_snap.text_sha256 != raw_ev["locator"]["page_text_sha256"]:
                naive_hash_mismatches += 1
        self.assertEqual(naive_hash_mismatches, 9)

        # Historical snapshot directory MUST remain 100% untouched (read-only)
        after_digests = _snapshot_tree_digests(hist_dir)
        self.assertEqual(before_digests, after_digests)

    def test_fault_injection_missing_archive_cache_tamper_dropped_page_and_bad_coords(
        self,
    ) -> None:
        hist_dir = RUNS / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID
        if not hist_dir.is_dir():
            self.fail(f"Historical baseline snapshot missing: {hist_dir}")
        sha_map = index_pdf_cache_by_sha256(CACHE)
        shared_doc_cache: dict = {}

        with TemporaryDirectory() as tmp_root:
            tmp_out = Path(tmp_root) / "outputs"
            tmp_snap = tmp_out / HIST_STUDY_ID / "agent" / HIST_SNAPSHOT_ID
            shutil.copytree(hist_dir, tmp_snap)

            # 1. Missing archive file (`归档缺失`) -> SnapshotValidationError
            ev_backup = (tmp_snap / "evidence.json").read_bytes()
            (tmp_snap / "evidence.json").unlink()
            with self.assertRaises(SnapshotValidationError):
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    cache_dir=CACHE,
                )
            (tmp_snap / "evidence.json").write_bytes(ev_backup)

            # 2. Cache missing (`缓存缺失`) -> PdfSliceVerificationError(cache_missing)
            empty_cache = Path(tmp_root) / "empty_cache"
            empty_cache.mkdir()
            with self.assertRaises(PdfSliceVerificationError) as ctx_miss:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    cache_dir=empty_cache,
                )
            self.assertEqual(ctx_miss.exception.failures[0].error_kind, "cache_missing")

            # 3. Tampered PDF file bytes (`篡改文件`) -> content_sha256_mismatch
            ev_json = json.loads(ev_backup.decode("utf-8"))
            first_pdf_ev_dict = next(
                e
                for e in ev_json["evidence"]
                if e["locator"]["kind"] == "pdf_char_range"
            )
            first_ev = Evidence.model_validate(first_pdf_ev_dict)
            orig_pdf = sha_map[first_ev.content_sha256]
            tampered_pdf = Path(tmp_root) / "tampered.pdf"
            tampered_pdf.write_bytes(orig_pdf.read_bytes() + b"\n% tampered trailing comment\n")

            tamper_fail = verify_pdf_evidence_against_file(first_ev, tampered_pdf)
            self.assertIsNotNone(tamper_fail)
            assert tamper_fail is not None
            self.assertEqual(tamper_fail.error_kind, "content_sha256_mismatch")

            tampered_map = dict(sha_map)
            tampered_map[first_ev.content_sha256] = tampered_pdf
            with self.assertRaises(PdfSliceVerificationError) as ctx_tamper:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    explicit_pdf_by_sha=tampered_map,
                    parsed_doc_cache=shared_doc_cache,
                )
            self.assertEqual(
                ctx_tamper.exception.failures[0].error_kind,
                "content_sha256_mismatch",
            )

            # 4. Dropped page in PDF (`丢页`) -> page_out_of_range or page_hash_mismatch
            multi_page_ev_dict = next(
                e
                for e in ev_json["evidence"]
                if e["locator"]["kind"] == "pdf_char_range"
                and e["locator"]["page"] >= 2
            )
            reader = PdfReader(sha_map[multi_page_ev_dict["content_sha256"]])
            writer = PdfWriter()
            # Keep only page 1 (dropping page >= 2!)
            writer.add_page(reader.pages[0])
            dropped_pdf = Path(tmp_root) / "dropped_pages.pdf"
            with dropped_pdf.open("wb") as fp:
                writer.write(fp)
            dropped_sha = hashlib.sha256(dropped_pdf.read_bytes()).hexdigest()

            mut_ev_dropped = json.loads(ev_backup.decode("utf-8"))
            for e in mut_ev_dropped["evidence"]:
                if e["evidence_id"] == multi_page_ev_dict["evidence_id"]:
                    e["content_sha256"] = dropped_sha
            (tmp_snap / "evidence.json").write_text(
                json.dumps(mut_ev_dropped, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _rehash_manifest_in_temp_snapshot(tmp_snap)

            dropped_map = dict(sha_map)
            dropped_map[dropped_sha] = dropped_pdf
            with self.assertRaises(PdfSliceVerificationError) as ctx_drop:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    explicit_pdf_by_sha=dropped_map,
                    parsed_doc_cache=shared_doc_cache,
                )
            self.assertEqual(
                ctx_drop.exception.failures[0].error_kind, "page_out_of_range"
            )

            # 5. Page hash mismatch (`错页摘要`) -> page_hash_mismatch
            mut_ev_hash = json.loads(ev_backup.decode("utf-8"))
            target_ev_obj = next(
                e
                for e in mut_ev_hash["evidence"]
                if e["locator"]["kind"] == "pdf_char_range"
            )
            target_ev_obj["locator"]["page_text_sha256"] = "0" * 64
            (tmp_snap / "evidence.json").write_text(
                json.dumps(mut_ev_hash, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _rehash_manifest_in_temp_snapshot(tmp_snap)
            with self.assertRaises(PdfSliceVerificationError) as ctx_phash:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    cache_dir=CACHE,
                    parsed_doc_cache=shared_doc_cache,
                )
            self.assertEqual(
                ctx_phash.exception.failures[0].error_kind, "page_hash_mismatch"
            )

            # 6. Wrong slice coordinates (`错坐标`) -> quote_slice_mismatch & slice_bounds_error
            mut_ev_coord = json.loads(ev_backup.decode("utf-8"))
            coord_ev_obj = next(
                e
                for e in mut_ev_coord["evidence"]
                if e["locator"]["kind"] == "pdf_char_range"
                and e["locator"]["char_end"] - e["locator"]["char_start"] >= 5
            )
            coord_ev_obj["locator"]["char_end"] -= 1
            (tmp_snap / "evidence.json").write_text(
                json.dumps(mut_ev_coord, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _rehash_manifest_in_temp_snapshot(tmp_snap)
            with self.assertRaises(PdfSliceVerificationError) as ctx_coord:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    cache_dir=CACHE,
                    parsed_doc_cache=shared_doc_cache,
                )
            self.assertEqual(
                ctx_coord.exception.failures[0].error_kind, "quote_slice_mismatch"
            )

            mut_ev_oob = json.loads(ev_backup.decode("utf-8"))
            oob_ev_obj = next(
                e
                for e in mut_ev_oob["evidence"]
                if e["locator"]["kind"] == "pdf_char_range"
            )
            oob_ev_obj["locator"]["char_end"] = 9999999
            (tmp_snap / "evidence.json").write_text(
                json.dumps(mut_ev_oob, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _rehash_manifest_in_temp_snapshot(tmp_snap)
            with self.assertRaises(PdfSliceVerificationError) as ctx_oob:
                verify_snapshot_pdf_slices(
                    HIST_STUDY_ID,
                    HIST_SNAPSHOT_ID,
                    output_root=tmp_out,
                    cache_dir=CACHE,
                    parsed_doc_cache=shared_doc_cache,
                )
            self.assertEqual(
                ctx_oob.exception.failures[0].error_kind, "slice_bounds_error"
            )

    def test_cli_exit_semantics_and_audit_snapshot_command(self) -> None:
        rc_val = cli_main(
            ["run", "--config", "agent/config/sjtu.json", "--validate-input-only"]
        )
        self.assertEqual(rc_val, 0)

        rc_replay = cli_main(
            [
                "replay",
                "--study",
                HIST_STUDY_ID,
                "--snapshot",
                HIST_SNAPSHOT_ID,
                "--offline",
            ]
        )
        self.assertEqual(rc_replay, 0)

        rc_audit = cli_main(
            [
                "audit-snapshot",
                "--study",
                HIST_STUDY_ID,
                "--snapshot",
                HIST_SNAPSHOT_ID,
            ]
        )
        self.assertEqual(rc_audit, 0)

        with TemporaryDirectory() as empty_cache:
            rc_fail = cli_main(
                [
                    "audit-snapshot",
                    "--study",
                    HIST_STUDY_ID,
                    "--snapshot",
                    HIST_SNAPSHOT_ID,
                    "--cache-dir",
                    empty_cache,
                ]
            )
            self.assertEqual(rc_fail, 2)

    def test_publisher_doi_never_collides_as_arxiv_and_frozen_27_blind_pool_clean(
        self,
    ) -> None:
        # C1 Regression: IEEE ICASSP DOIs contain `55912.2026`, which previously matched
        # `_ARXIV_BASE_RE` as `arxiv_base:5912.2026` and caused unrelated papers to collide!
        toks_audiogen = _extract_canonical_work_tokens(
            work_id="W4416058506",
            doi="https://doi.org/10.1109/icassp55912.2026.11461581",
        )
        toks_syncspeech = _extract_canonical_work_tokens(
            work_id="W4407690140",
            doi="https://doi.org/10.1109/icassp55912.2026.11460607",
        )
        self.assertFalse(any(t.startswith("arxiv_base:") for t in toks_audiogen))
        self.assertFalse(any(t.startswith("arxiv_base:") for t in toks_syncspeech))
        self.assertEqual(toks_audiogen & toks_syncspeech, set())

        # Genuine arXiv DOIs (`10.48550/arXiv....`) MUST still emit `arxiv_base:...`
        toks_arxiv_doi = _extract_canonical_work_tokens(
            doi="https://doi.org/10.48550/arxiv.2503.20215"
        )
        self.assertIn("arxiv_base:2503.20215", toks_arxiv_doi)
        self.assertIn("doi:10.48550/arxiv.2503.20215", toks_arxiv_doi)

        # All 27/27 items in frozen_blind_pool_p0.json (including locked_version_id & source_url)
        # MUST pass strict blind isolation
        blind_pool_path = ROOT / "outputs" / "p0_audit" / "frozen_blind_pool_p0.json"
        self.assertTrue(blind_pool_path.is_file())
        pool = json.loads(blind_pool_path.read_text(encoding="utf-8"))
        items = pool["items"]
        self.assertEqual(len(items), 27)

        lock_path = ROOT / "outputs" / "p2_semantics" / "blind_material_lock_27.json"
        self.assertTrue(lock_path.is_file())
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock_doc["llm_calls_executed"], 0)
        self.assertFalse(lock_doc["predictions_included"])
        self.assertFalse(lock_doc["human_labels_populated"])
        lock_by_cid = {it["citing_work_id"]: it["locked_material"] for it in lock_doc["items"]}

        for item in items:
            lm = lock_by_cid[item["citing_work_id"]]
            extra_ids = [
                x
                for x in (lm.get("locked_version_id"), lm.get("source_url"))
                if x
            ]
            ok, reason = check_blind_test_isolation(
                citing_work_id=item["citing_work_id"],
                title=item["title"],
                doi=item.get("doi"),
                identifiers=extra_ids,
                strict_exclude_historical_run=True,
            )
            self.assertTrue(
                ok,
                f"Blind pool item {item['citing_work_id']} ({item['title']}) failed isolation: {reason}",
            )


if __name__ == "__main__":
    unittest.main()
