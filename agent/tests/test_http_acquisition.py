"""Domain tests for `agent/http_clients.py`, `agent/acquisition.py`, and `agent/sources.py`."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from backend.storage import ROOT as REPO_ROOT

from agent.acquisition import ingest_pdf_with_strict_identity, verify_document_identity
from agent.audit_norm import normalize_document_pages
from agent.contracts import BudgetConfig, CitationEdge, Claim, Contribution, Work
from agent.ecosystem import analyze_open_source_ecosystem_async
from agent.http_clients import (
    download_authorized_open_pdf,
    map_doi_to_authorized_open_urls,
    normalize_doi,
    resolve_authorized_open_pdf_url,
)
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.selection import audit_author_candidates, select_representative_works
from agent.sources import (
    ParameterOrderError,
    ScholarMaterialAdapter,
    ZeroConfigScholarSeed,
    compile_study_contract_with_llm_async,
    is_zero_config_preset_file,
    load_zero_config_seed_from_file,
)


class TestHttpAcquisitionAndSources(unittest.TestCase):
    def test_doi_normalization_and_open_url_mapping(self) -> None:
        self.assertEqual(normalize_doi("https://doi.org/10.18653/v1/P18-1133."), "10.18653/v1/p18-1133")
        # HAL cover pages wrap DOIs in Unicode mathematical angle brackets ⟨...⟩
        self.assertEqual(normalize_doi("⟨10.1016/j.csl.2009.04.001⟩"), "10.1016/j.csl.2009.04.001")
        mapped = map_doi_to_authorized_open_urls("10.18653/v1/p18-1133")
        self.assertEqual(mapped[0][0], "https://aclanthology.org/P18-1133.pdf")
        self.assertEqual(mapped[0][1], "published")

        arx_mapped = map_doi_to_authorized_open_urls("10.48550/arXiv.2410.06885")
        self.assertEqual(arx_mapped[0][0], "https://arxiv.org/pdf/2410.06885.pdf")
        self.assertEqual(arx_mapped[0][1], "preprint")

        self.assertIsNone(resolve_authorized_open_pdf_url("https://ieeexplore.ieee.org/document/12345"))
        self.assertEqual(
            resolve_authorized_open_pdf_url("https://arxiv.org/abs/2501.00001"),
            "https://arxiv.org/pdf/2501.00001",
        )

    def test_offline_download_blocked_and_magic_bytes_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path, meta = download_authorized_open_pdf(
                "https://arxiv.org/pdf/2501.00001.pdf",
                cache_dir=Path(tmp),
                allow_network=False,
            )
            self.assertIsNone(path)
            self.assertEqual(meta["outcome"], "offline_blocked")

            fake_resp = type("Resp", (), {"status_code": 200, "content": b"<html>not a pdf</html>"})()
            with patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
                path2, meta2 = download_authorized_open_pdf(
                    "https://arxiv.org/pdf/2501.00001.pdf",
                    cache_dir=Path(tmp),
                    allow_network=True,
                    http_get=lambda *_a, **_kw: fake_resp,
                )
            self.assertIsNone(path2)
            self.assertEqual(meta2["outcome"], "invalid_pdf_response")

    def test_rapidfuzz_5_signal_identity_confirmed_vs_mismatch(self) -> None:
        work = Work(
            work_id="W100",
            source_ids={"doi": "10.48550/arxiv.2501.11111"},
            title="Neural Graph Routing for Structured Query Synthesis",
            authors=["Alice Zhang", "David Miller"],
            year=2025,
            role="citing",
        )
        good_pages = normalize_document_pages(
            ["arXiv:2501.11111v1 [cs.CL] 10 Jan 2025\nNeural Graph Routing for Structured Query Synthesis\nAlice Zhang, David Miller\nAbstract"]
        ).pages
        res_ok = verify_document_identity(work=work, pages=good_pages)
        self.assertEqual(res_ok.verdict, "confirmed")

        bad_pages = normalize_document_pages(
            ["arXiv:2409.99999v1 [cs.CV] 1 Sep 2024\nUnrelated Computer Vision Paper\nOther Person\nAbstract"]
        ).pages
        res_bad = verify_document_identity(work=work, pages=bad_pages)
        self.assertEqual(res_bad.verdict, "mismatch")

        # HAL cover-page Unicode angle brackets around DOI must match, never trigger doi_conflict
        hal_work = Work(
            work_id="W101",
            source_ids={"doi": "10.1016/j.csl.2009.04.001"},
            title="The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management",
            authors=["S.J. Young", "Alex Lin"],
            year=2009,
            role="target",
        )
        hal_pages = normalize_document_pages(
            [
                "HAL Id: hal-00598186\n"
                "The Hidden Information State model: A practical framework for POMDP-based spoken dialogue management\n"
                "S.J. Young, Alex Lin\n"
                "DOI: ⟨10.1016/j.csl.2009.04.001⟩\n"
            ]
        ).pages
        res_hal = verify_document_identity(work=hal_work, pages=hal_pages)
        self.assertEqual(res_hal.verdict, "confirmed")
        self.assertEqual(res_hal.embedded_doi, "10.1016/j.csl.2009.04.001")

    def test_ingest_pdf_freezes_version_and_dual_doc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "paper.pdf"
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text(
                (50, 70),
                "arXiv:2502.04321v1 [cs.CL] 14 Feb 2025\n"
                "Structured Query Synthesis with Graph Encoders\n"
                "Alice Zhang, David Miller\nAbstract\nWe evaluate prior methods.",
            )
            doc.save(str(pdf_path))
            doc.close()

            work = Work(
                work_id="W200",
                title="Structured Query Synthesis with Graph Encoders",
                authors=["Alice Zhang", "David Miller"],
                year=2025,
                role="citing",
            )
            ver, snap, pdoc, id_res = ingest_pdf_with_strict_identity(
                pdf_path, work=work, source_url="https://arxiv.org/pdf/2502.04321v1.pdf"
            )
            self.assertEqual(id_res.verdict, "confirmed")
            self.assertEqual(ver.version_id, "arXiv:2502.04321v1")
            self.assertEqual(ver.date_range.date_from, "2025-02-14")
            self.assertTrue(snap.can_support_substantive_claim)
            self.assertIsNotNone(pdoc)
            assert pdoc is not None
            self.assertEqual(pdoc.version_id, ver.version_id)

    def test_scholar_adapter_rejects_swapped_context_args(self) -> None:
        adapter = ScholarMaterialAdapter(mode="shared")
        adapter._known_targets.add("W4412945617")
        with self.assertRaises(ParameterOrderError):
            adapter.get_citation_contexts("W4412945617", "W9999999999")

    def test_zero_config_llm_scholar_compiler_and_presets_load(self) -> None:
        presets_dir = REPO_ROOT / "agent" / "config" / "presets"
        preset_files = sorted(presets_dir.glob("*.json"))
        self.assertEqual(len(preset_files), 3)
        for pf in preset_files:
            self.assertTrue(is_zero_config_preset_file(pf))
            seed_loaded = load_zero_config_seed_from_file(pf)
            self.assertTrue(bool(seed_loaded.name))

        def _fake_oa_get(url: str, params=None, timeout=20.0, headers=None):
            if "/institutions" in url:
                body = {"results": [{"id": "https://openalex.org/I1001"}]}
            elif "/authors" in url:
                body = {
                    "results": [
                        {
                            "id": "https://openalex.org/A1010101",
                            "display_name": "Elena Vance",
                            "works_count": 42,
                            "cited_by_count": 1800,
                            "affiliations": [{"institution": {"display_name": "Stanford University"}, "years": [2018, 2026]}],
                            "topics": [{"display_name": "Distributed Systems"}],
                        }
                    ]
                }
            else:
                body = {
                    "meta": {"count": 2},
                    "results": [
                        {
                            "id": "https://openalex.org/W501",
                            "title": "ConsensusFlow: Fault-Tolerant Replication",
                            "publication_year": 2022,
                            "cited_by_count": 240,
                            "authorships": [{"author": {"id": "https://openalex.org/A1010101", "display_name": "Elena Vance"}, "institutions": [{"display_name": "Stanford University"}]}],
                        },
                        {
                            "id": "https://openalex.org/W502",
                            "title": "ShardVerify: Formal Storage Verification",
                            "publication_year": 2024,
                            "cited_by_count": 110,
                            "authorships": [{"author": {"id": "https://openalex.org/A1010101", "display_name": "Elena Vance"}, "institutions": [{"display_name": "Stanford University"}]}],
                        },
                    ],
                }
            return type("Resp", (), {"status_code": 200, "json": lambda self=None: body})()

        compiler_out = {
            "primary_author_id": "A1010101",
            "chosen_author_ids": ["A1010101", "A9999999"],
            "english_names": ["Elena Vance"],
            "known_institutions": [{"institution": "Stanford University", "aliases": ["Stanford CS"], "year_from": 2018, "year_to": None}],
            "directions": [
                {"direction_id": "consensus_protocols", "name": "分布式共识协议", "description": "容错复制与共识", "basis": "OpenAlex 高被引论文归纳", "keywords": ["consensus", "replication"]},
                {"direction_id": "formal_storage", "name": "存储形式化验证", "description": "分片存储形式化验证", "basis": "OpenAlex 高被引论文归纳", "keywords": ["formal", "verification"]},
            ],
            "confirmed_work_assignments": [
                {"work_id": "W501", "direction_id": "consensus_protocols"},
                {"work_id": "W502", "direction_id": "formal_storage"},
                {"work_id": "W999999", "direction_id": "consensus_protocols"},
            ],
        }
        fake_resp = type(
            "R",
            (),
            {
                "model_dump": lambda self, mode="json": {
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(compiler_out)}}],
                    "usage": {"prompt_tokens": 250, "completion_tokens": 90},
                }
            },
        )()
        fake_client = type(
            "C",
            (),
            {
                "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: asyncio.sleep(0, result=fake_resp))})()})(),
                "close": staticmethod(lambda: asyncio.sleep(0)),
            },
        )()

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
            ledger = StudyLedger(Path(tmp) / "comp.sqlite3")
            ledger.init_ephemeral_study("s_comp", BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_comp", text_client=fake_client)  # type: ignore[arg-type]
            contract = asyncio.run(
                compile_study_contract_with_llm_async(
                    ZeroConfigScholarSeed(name="Elena Vance", english_name="Elena Vance", affiliation="Stanford University"),
                    gateway=gw,
                    allow_network=True,
                    cache_dir=Path(tmp),
                    http_get=_fake_oa_get,
                )
            )
            # Hallucinated A9999999 and W999999 MUST be stripped deterministically!
            self.assertEqual(contract.disambiguation.candidate_author_ids, ["A1010101"])
            self.assertNotIn("W999999", (contract.scholar_seed.model_extra or {}).get("compiled_work_directions", {}))

            adapter = ScholarMaterialAdapter(
                mode="online",
                scholar_affiliation="Stanford University",
                candidate_author_ids=["A1010101"],
                cache_dir=Path(tmp),
                http_get=_fake_oa_get,
            )
            ap = adapter.get_author_papers("A1010101", limit=20)
            audited = audit_author_candidates(ap["works"], contract)
            plan = select_representative_works(audited, contract, index_total=ap["index_total"])
            self.assertEqual(plan.selected_work_ids, ["W501", "W502"])

    def test_ecosystem_pdf_uri_extraction_and_upstream_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"}, clear=False):
            pdf_path = Path(tmp) / "target_eco.pdf"
            doc = pymupdf.open()
            pg = doc.new_page()
            pg.insert_text(
                (50, 70),
                "ConsensusFlow: Fault-Tolerant Replication\n"
                "Code is released at our official link and built on https://github.com/pytorch/pytorch.\n"
                "Pretrained checkpoints: https://huggingface.co/org-alpha/consensus-flow-7b.\n",
            )
            # Insert clickable /URI hyperlink annotation without printing URL in visible text
            pg.insert_link(
                {
                    "kind": pymupdf.LINK_URI,
                    "from": pymupdf.Rect(50, 70, 180, 95),
                    "uri": "https://github.com/org-alpha/consensus-flow",
                }
            )
            doc.save(str(pdf_path))
            doc.close()

            def _fake_eco_get(url: str, params=None, timeout=12.0, headers=None):
                if "api.github.com/repos/org-alpha/consensus-flow/readme" in url:
                    return type("Resp", (), {"status_code": 200, "text": "Official implementation of ConsensusFlow."})()
                if "api.github.com/repos/org-alpha/consensus-flow" in url:
                    return type("Resp", (), {"status_code": 200, "json": lambda self=None: {"stargazers_count": 3200, "forks_count": 290, "description": "Official ConsensusFlow repo", "topics": ["consensus"]}})()
                if "api.github.com/repos/pytorch/pytorch" in url:
                    return type("Resp", (), {"status_code": 200, "text": "PyTorch framework", "json": lambda self=None: {"stargazers_count": 85000, "forks_count": 22000, "description": "Tensors and Neural Networks"}})()
                if "huggingface.co/api/models" in url and params and "filter" in params:
                    return type("Resp", (), {"status_code": 200, "json": lambda self=None: [{"id": "user/deriv-1"}, {"id": "user/deriv-2"}]})()
                if "huggingface.co/api/models/org-alpha/consensus-flow-7b" in url:
                    return type("Resp", (), {"status_code": 200, "json": lambda self=None: {"downloads": 48000, "likes": 190, "tags": ["replication"]}})()
                return type("Resp", (), {"status_code": 404, "json": lambda self=None: {}})()

            eco_decisions = {
                "decisions": [
                    {"repo_key": "github:org-alpha/consensus-flow", "category": "official_artifact", "target_work_id": "W501", "rationale_zh": "代表作内嵌官方代码仓库链接。"},
                    {"repo_key": "hf:org-alpha/consensus-flow-7b", "category": "community_derivative_or_adoption", "target_work_id": "W501", "rationale_zh": "公开预训练模型权重及衍生微调生态。"},
                    {"repo_key": "github:pytorch/pytorch", "category": "upstream_dependency_excluded", "target_work_id": "W501", "rationale_zh": "通用深度学习底层框架依赖，予以剔除。"},
                ]
            }
            fake_resp = type(
                "R",
                (),
                {
                    "model_dump": lambda self, mode="json": {
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(eco_decisions)}}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 80},
                    }
                },
            )()
            fake_client = type(
                "C",
                (),
                {
                    "chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(lambda **kw: asyncio.sleep(0, result=fake_resp))})()})(),
                    "close": staticmethod(lambda: asyncio.sleep(0)),
                },
            )()
            ledger = StudyLedger(Path(tmp) / "eco.sqlite3")
            ledger.init_ephemeral_study("s_eco", BudgetConfig(max_llm_requests=5, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw = LLMGateway(GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="m1")), ledger, study_id="s_eco", text_client=fake_client)  # type: ignore[arg-type]

            tw = Work(work_id="W501", title="ConsensusFlow: Fault-Tolerant Replication", authors=["Elena Vance"], year=2022, role="target")
            eco = asyncio.run(
                analyze_open_source_ecosystem_async(
                    study_id="s_eco",
                    target_works=[tw],
                    contributions=[Contribution(contribution_id="c1", work_id="W501", name="ConsensusFlow")],
                    published_claims=[Claim(claim_id="cl1", edge_id="e1", subject="S", action="adopt", object="ConsensusFlow", scope="Method", sentiment="neutral", text="采用", status="published")],
                    edges_by_id={"e1": CitationEdge(edge_id="e1", target_work_id="W501", citing_work_id="W600")},
                    works_by_id={"W501": tw},
                    pdf_paths_by_work_id={"W501": pdf_path},
                    gateway=gw,
                    ledger=ledger,
                    allow_network=True,
                    cache_dir=Path(tmp),
                    http_get=_fake_eco_get,
                )
            )
            self.assertIsNotNone(eco)
            assert eco is not None
            self.assertEqual(eco["official_artifacts_count"], 1)
            self.assertEqual(eco["community_derivatives_count"], 1)
            self.assertEqual(eco["excluded_upstream_count"], 1)
            repo_ids = [r["repo_id"] for r in eco["repositories"]]
            self.assertIn("org-alpha/consensus-flow", repo_ids)
            self.assertIn("org-alpha/consensus-flow-7b", repo_ids)
            self.assertNotIn("pytorch/pytorch", repo_ids)


if __name__ == "__main__":
    unittest.main()
