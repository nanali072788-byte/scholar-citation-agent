"""Unit tests: input contract, offline ScholarTools adapter, and zero-strong-claim policy."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from backend.storage import ROOT
from backend.tools import ScholarTools
from backend.tools.http import FetchError

from agent.sources import (
    ObservationRequest,
    ParameterOrderError,
    ScholarToolsAdapter,
    evaluate_shared_only_batch,
    load_study_input,
    observe,
)
from agent.tests._offline_guard import install_offline_network_guard

install_offline_network_guard()


class SourcesContractTests(unittest.TestCase):
    def test_input_contract_from_scholar_and_sjtu_config(self) -> None:
        contract = load_study_input()
        self.assertEqual(contract.scholar_seed.name, "俞凯")
        self.assertEqual(contract.scholar_seed.english_name, "Kai Yu")
        self.assertEqual(contract.scholar_seed.candidate_author_id, "A5043098653")
        self.assertIn(
            "A5043098653", contract.disambiguation.candidate_author_ids
        )

        # Verify SJTU official homepage 3 a priori directions
        direction_names = [
            d.name for d in contract.representative_selection.directions
        ]
        self.assertEqual(
            direction_names,
            [
                "语音处理（ASR/TTS）",
                "口语对话系统",
                "自然语言理解与评测",
            ],
        )
        self.assertFalse(
            contract.representative_selection.sum_citations_across_versions
        )
        self.assertEqual(contract.citation_sampling.initial_pairs_per_work, 12)
        self.assertFalse(contract.citation_sampling.replace_failed_rows)

        # Deterministic digest across repeated loads
        self.assertEqual(
            contract.contract_sha256(),
            load_study_input().contract_sha256(),
        )

        # Misaligned author ID must fail contract validation
        with self.assertRaises(ValidationError):
            load_study_input(
                overrides={
                    "disambiguation": {
                        **contract.disambiguation.model_dump(),
                        "candidate_author_ids": ["A0000000000"],
                    }
                }
            )

    @patch(
        "backend.tools.http.Client.get",
        side_effect=AssertionError("network call forbidden in offline mode"),
    )
    @patch(
        "socket.create_connection",
        side_effect=AssertionError("socket connection forbidden in offline mode"),
    )
    def test_offline_no_network_and_shared_baseline(
        self, mock_socket: object, mock_http: object
    ) -> None:
        # Adapter rejects non-offline ScholarTools when require_offline=True
        with self.assertRaises(ValueError):
            ScholarToolsAdapter(ScholarTools(mode="auto"), require_offline=True)

        with TemporaryDirectory() as empty_cache, patch(
            "backend.tools.scholar.CACHE", Path(empty_cache)
        ):
            adapter = ScholarToolsAdapter()
            batch = observe(
                ObservationRequest(
                    author_id="A5043098653",
                    author_limit=50,
                    target_work_ids=["W2243491634", "W2963641152"],
                    citation_limit=25,
                ),
                adapter=adapter,
            )

        self.assertIsNotNone(batch.author_observation)
        assert batch.author_observation is not None
        self.assertEqual(batch.author_observation.status, "ok")
        self.assertEqual(batch.author_observation.cumulative_unique_count, 50)
        self.assertEqual(batch.author_observation.index_total, 484)

        self.assertEqual(
            batch.citation_observations["W2243491634"].cumulative_unique_count, 25
        )
        self.assertEqual(
            batch.citation_observations["W2963641152"].cumulative_unique_count, 25
        )
        self.assertEqual(len(batch.edges), 50)
        self.assertEqual(len(batch.shared_excerpt_evidence), 8)

        # Verify StateNet citing snapshot (W4205671217 -> W2963641152) metadata integrity
        snap = batch.snapshots["snap:W2963641152:W4205671217"]
        self.assertEqual(snap.access.status, "excerpt_only")
        self.assertEqual(snap.parse.status, "excerpt_only")
        self.assertFalse(snap.parse.readable_fulltext)
        self.assertEqual(snap.pages, [])
        self.assertEqual(
            snap.content_sha256,
            "315dfbb56839d898a958d239f73acde9c7aba38ae3bac915240b2c99c5cccc7d",
        )
        self.assertIsNotNone(snap.url_cache_key)
        self.assertNotEqual(snap.url_cache_key, snap.content_sha256)
        self.assertEqual(snap.hash_producer, "upstream_shared")
        self.assertFalse(snap.hash_independently_verified)

        # A's 3 excluded 2018a suffix conflicts are preserved and tagged backend_rule
        self.assertEqual(
            [m.page for m in snap.excluded_markers], [33, 66, 67]
        )
        self.assertTrue(
            all(
                m.excluded_by == "backend_rule"
                and m.reason == "reference_suffix_conflict"
                and m.expected == "2018b"
                for m in snap.excluded_markers
            )
        )

    def test_prefix_expansion_5_to_20_never_accumulates_to_25(self) -> None:
        adapter = ScholarToolsAdapter()

        # 1. Author papers prefix expansion: 5 -> 20 -> 10
        a5 = adapter.get_author_papers("A5043098653", limit=5)
        self.assertEqual(len(a5.new_work_ids), 5)
        self.assertEqual(a5.cumulative_unique_count, 5)

        a20 = adapter.get_author_papers("A5043098653", limit=20)
        self.assertEqual(len(a20.returned_works), 20)
        self.assertEqual(len(a20.new_work_ids), 15)
        self.assertEqual(a20.cumulative_unique_count, 20)  # Must be 20, NOT 25!
        self.assertEqual(a20.cumulative_work_ids[:5], a5.cumulative_work_ids)

        a10 = adapter.get_author_papers("A5043098653", limit=10)
        self.assertEqual(a10.new_work_ids, [])
        self.assertEqual(a10.cumulative_unique_count, 20)

        # 2. Citations prefix expansion: 5 -> 20 -> 8
        c5 = adapter.get_citations("W2963641152", limit=5)
        self.assertEqual(len(c5.new_citing_ids), 5)
        self.assertEqual(c5.cumulative_unique_count, 5)

        c20 = adapter.get_citations("W2963641152", limit=20)
        self.assertEqual(len(c20.returned_citing), 20)
        self.assertEqual(len(c20.new_citing_ids), 15)
        self.assertEqual(c20.cumulative_unique_count, 20)  # Must be 20, NOT 25!
        self.assertEqual(c20.cumulative_citing_ids[:5], c5.cumulative_citing_ids)

        c8 = adapter.get_citations("W2963641152", limit=8)
        self.assertEqual(c8.new_citing_ids, [])
        self.assertEqual(c8.cumulative_unique_count, 20)

    def test_statuses_missing_partial_unsupported_author_warning_unavailable(
        self,
    ) -> None:
        adapter = ScholarToolsAdapter()

        # Non-target author
        unsupported = adapter.get_author_papers("A9999999999", limit=10)
        self.assertEqual(unsupported.status, "unsupported_author")
        self.assertEqual(unsupported.returned_works, [])

        # Missing work bundle
        missing_cit = adapter.get_citations("W9999999999", limit=10)
        self.assertEqual(missing_cit.status, "missing")
        self.assertEqual(missing_cit.returned_citing, [])

        # Missing candidates.json in an empty shared directory
        with TemporaryDirectory() as empty_shared:
            empty_adapter = ScholarToolsAdapter(shared_dir=Path(empty_shared))
            missing_auth = empty_adapter.get_author_papers("A5043098653", limit=10)
            self.assertEqual(missing_auth.status, "missing")

        # Partial when requested limit exceeds shared sample size (< index_total)
        partial_auth = adapter.get_author_papers("A5043098653", limit=60)
        self.assertEqual(partial_auth.status, "partial")
        self.assertEqual(len(partial_auth.returned_works), 50)

        partial_cit = adapter.get_citations("W2963641152", limit=30)
        self.assertEqual(partial_cit.status, "partial")
        self.assertEqual(len(partial_cit.returned_citing), 25)

        # Auto fallback warning and online unavailable preservation
        with TemporaryDirectory() as run_dir, patch(
            "backend.tools.scholar.new_run", return_value=Path(run_dir)
        ), patch(
            "backend.collect.collect", side_effect=FetchError("http_429")
        ):
            auto_adapter = ScholarToolsAdapter(
                ScholarTools(mode="auto"), require_offline=False
            )
            warned = auto_adapter.get_citations("W2243491634", limit=30)
            self.assertEqual(warned.status, "partial")
            self.assertEqual(warned.warning, "http_429")

            online_adapter = ScholarToolsAdapter(
                ScholarTools(mode="online"), require_offline=False
            )
            unavail = online_adapter.get_citations("W2243491634", limit=10)
            self.assertEqual(unavail.status, "unavailable")
            self.assertEqual(unavail.error, "http_429")

    def test_parameter_order_citing_then_target(self) -> None:
        adapter = ScholarToolsAdapter()
        adapter.get_citations("W2963641152", limit=10)

        # Correct `(citing_id, target_id)` order
        ctx = adapter.get_citation_contexts("W4205671217", "W2963641152")
        self.assertEqual(ctx.status, "matched")
        self.assertEqual(len(ctx.excerpts), 1)
        self.assertEqual(ctx.excerpts[0].page, 43)
        self.assertIn("2018b", ctx.excerpts[0].marker)

        # Legitimate cross-seed citation: W2963641152 (2018) cites W2243491634 (2016)
        cross_ctx = adapter.get_citation_contexts("W2963641152", "W2243491634")
        self.assertEqual(cross_ctx.status, "matched")
        self.assertEqual(cross_ctx.excerpts[0].page, 1)
        self.assertIn("2016a", cross_ctx.excerpts[0].marker)

        # Swapped `(target_id, citing_id)` must raise ParameterOrderError
        with self.assertRaises(ParameterOrderError):
            adapter.get_citation_contexts("W2963641152", "W4205671217")

        # Explicit expected_target_work_id guard catches swapped args even across two seeds
        with self.assertRaises(ParameterOrderError):
            adapter.get_citation_contexts(
                "W2243491634",
                "W2963641152",
                expected_target_work_id="W2243491634",
            )

        # Identical citing and target work ID rejected
        with self.assertRaises(ParameterOrderError):
            adapter.get_citation_contexts("W2963641152", "W2963641152")

        # Verify underlying ScholarTools receives exact `(citing_id, target_id)` positional args
        with patch.object(
            adapter.tools,
            "get_citation_contexts",
            wraps=adapter.tools.get_citation_contexts,
        ) as spy:
            adapter.get_citation_contexts("W2432549722", "W2243491634")
            spy.assert_called_once_with("W2432549722", "W2243491634")

    def test_excerpt_only_and_db_only_yield_zero_strong_conclusions(self) -> None:
        with TemporaryDirectory() as empty_cache, patch(
            "backend.tools.scholar.CACHE", Path(empty_cache)
        ):
            batch = observe(
                ObservationRequest(
                    target_work_ids=["W2243491634", "W2963641152"],
                    citation_limit=25,
                )
            )

        # None of the 50 snapshots may claim substantive fulltext support without cached PDFs
        self.assertEqual(len(batch.snapshots), 50)
        self.assertTrue(
            all(not s.can_support_substantive_claim for s in batch.snapshots.values())
        )
        self.assertTrue(
            all(
                e.review_status == "abstained"
                and bool(e.stop_reason and e.stop_reason.startswith("awaiting_verified_fulltext:"))
                for e in batch.edges
            )
        )

        # Even if candidate claims are proposed from all 8 shared `excerpt_only` hits, 0 publish!
        pub_result = evaluate_shared_only_batch(batch)
        self.assertEqual(len(pub_result.claims), 8)
        self.assertEqual(pub_result.published_claim_ids, [])
        self.assertEqual(pub_result.substantive_positive_claim_ids, [])
        self.assertEqual(pub_result.substantive_positive_citing_work_ids, [])
        self.assertTrue(all(c.status == "abstained" for c in pub_result.claims))


if __name__ == "__main__":
    unittest.main()
