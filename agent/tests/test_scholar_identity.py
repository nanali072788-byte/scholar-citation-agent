"""Offline unit tests for discipline-neutral 3-source scholar verification, multilingual bridging, and tool gating."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pymupdf

from agent.bibliography import bind_target_reference
from agent.contracts import BudgetConfig, Work
from agent.http_clients import (
    _extract_structured_homepage_text,
    fetch_openalex_author_works,
    fetch_openalex_scholar_candidates_and_works,
    is_safe_public_homepage_url,
    normalize_orcid_id,
)
from agent.investigator import investigate_paper
from agent.ledger import StudyLedger
from agent.llm import EndpointConfig, GatewayConfig, LLMGateway
from agent.parser import parse_pdf_document
from agent.scholar_identity import (
    ScholarDisambiguationPendingError,
    compile_verified_scholar_contract_async,
    run_standalone_scholar_verification_async,
)
from agent.selection import audit_author_candidates, select_representative_works
from agent.sources import ZeroConfigScholarSeed, load_study_input


def _mock_sequenced_gateway(tmp_dir: Path, payloads: list[dict], *, model_name: str = "mock-text") -> tuple[LLMGateway, list[dict]]:
    recorded_calls: list[dict] = []
    idx = 0

    async def _create(**kw):
        nonlocal idx
        recorded_calls.append(kw)
        chosen = payloads[min(idx, len(payloads) - 1)]
        idx += 1
        return NS(
            model_dump=lambda mode="json", _c=chosen: {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(_c, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 240, "completion_tokens": 140},
            }
        )

    fake_client = NS(
        chat=NS(completions=NS(create=_create)),
        close=staticmethod(lambda: asyncio.sleep(0)),
    )
    ledger = StudyLedger(tmp_dir / f"verify_seq_{os.urandom(4).hex()}.sqlite3")
    ledger.init_ephemeral_study(
        "s_verify",
        BudgetConfig(max_llm_requests=20, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0),
    )
    cfg = GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name=model_name))
    gw = LLMGateway(cfg, ledger, study_id="s_verify", text_client=fake_client)  # type: ignore[arg-type]
    return gw, recorded_calls


class TestScholarIdentityAndDirections(unittest.TestCase):
    def test_sjtu_formal_contract_sha256_remains_bit_identical(self) -> None:
        contract = load_study_input()
        self.assertEqual(
            contract.contract_sha256(),
            "57bc0a31abfe0d7e3fa2d7722fb8992acdaa5409ebe00daca06534ad6f103925",
        )

    def test_orcid_and_homepage_helpers_menu_collapse_and_orcid_hrefs(self) -> None:
        self.assertEqual(
            normalize_orcid_id("https://orcid.org/0000-0001-2345-678x"),
            "0000-0001-2345-678X",
        )
        self.assertIsNone(normalize_orcid_id("not-an-orcid"))
        self.assertTrue(is_safe_public_homepage_url("https://faculty.example.edu/rostova.html"))
        self.assertTrue(is_safe_public_homepage_url("http://rostova-lab.org/"))
        self.assertFalse(is_safe_public_homepage_url("https://openalex.org"))
        self.assertFalse(is_safe_public_homepage_url("http://127.0.0.1:8080/admin"))
        self.assertFalse(is_safe_public_homepage_url("http://localhost/profile"))
        self.assertFalse(is_safe_public_homepage_url("file:///etc/passwd"))

        # Verify menu-bar short-line run collapsing + `<a href="...orcid.org...">` icon extraction
        noisy_html = """
        <html><head><title>Welcome to My Personal Lab Site</title></head>
        <body>
          <div>Home</div><div>Overview</div><div>Faculty</div><div>Students</div><div>Teaching</div><div>Contact</div>
          <a href="https://orcid.org/0000-0001-2345-6789"><img src="orcid_icon.svg" alt="ORCID"/></a>
          <h1>Elena Rostova</h1>
          <p>Elena Rostova leads the Distributed Reliability Group at Pacific Institute of Computing.</p>
          <h2>Focus</h2>
          <p>Consensus protocols and verifiable storage.</p>
        </body></html>
        """
        title, clean_text, orcid_links = _extract_structured_homepage_text(noisy_html)
        self.assertEqual(title, "Welcome to My Personal Lab Site")
        self.assertEqual(orcid_links, ["0000-0001-2345-6789"])
        # The 6 consecutive short menu items must collapse into 1 line instead of 6 separate lines
        self.assertIn("Home | Overview | Faculty | Students | Teaching | Contact", clean_text)
        self.assertIn("Elena Rostova leads the Distributed Reliability Group", clean_text)

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_chinese_institution_without_homepage_cross_language_bridging(self) -> None:
        """Test 1: Pure Chinese name + pure Chinese institution (with sub-school suffix) + NO homepage bridges cleanly to English OpenAlex & ORCID."""
        orcid_record = {
            "person": {
                "name": {"given-names": {"value": "Qi"}, "family-name": {"value": "Lin"}},
                "other-names": {"other-name": []},
            },
            "activities-summary": {
                "employments": {
                    "affiliation-group": [
                        {
                            "summaries": [
                                {
                                    "employment-summary": {
                                        "organization": {"name": "Pacific University of Science"},
                                        "department-name": "School of Materials",
                                        "role-title": "Professor",
                                        "start-date": {"year": {"value": "2016"}},
                                    }
                                }
                            ]
                        }
                    ]
                }
            },
        }

        def fake_get(url: str, params=None, timeout=20, headers=None):
            p = params or {}
            if "/institutions" in url:
                q = str(p.get("search") or "")
                # Sub-school query "太平洋理工大学材料科学与工程学院" misses first, parent "太平洋理工大学" hits!
                if q == "太平洋理工大学材料科学与工程学院":
                    return NS(status_code=200, json=lambda: {"results": []})
                if q == "太平洋理工大学":
                    return NS(
                        status_code=200,
                        json=lambda: {
                            "results": [
                                {
                                    "id": "https://openalex.org/I888",
                                    "display_name": "Pacific University of Science",
                                    "display_name_acronyms": ["PUS"],
                                    "display_name_alternatives": ["太平洋理工大学"],
                                }
                            ]
                        },
                    )
                return NS(status_code=200, json=lambda: {"results": []})
            if "/authors" in url:
                return NS(
                    status_code=200,
                    json=lambda: {
                        "results": [
                            {
                                "id": "https://openalex.org/A7001",
                                "display_name": "Qi Lin",
                                "display_name_alternatives": ["Q. Lin", "林栖"],
                                "orcid": "https://orcid.org/0000-0002-1111-2222",
                                "works_count": 40,
                                "cited_by_count": 2100,
                                "affiliations": [
                                    {"institution": {"display_name": "Pacific University of Science"}, "years": [2016, 2020, 2024]}
                                ],
                                "topics": [{"display_name": "Solid-State Electrolytes"}],
                            }
                        ]
                    },
                )
            if "pub.orcid.org" in url:
                raw_b = json.dumps(orcid_record).encode("utf-8")
                return NS(status_code=200, content=raw_b, json=lambda: orcid_record)
            if "/works" in url:
                rows = [
                    {
                        "id": "https://openalex.org/W6001",
                        "title": "Lithium Garnet Solid-State Electrolytes for High-Density Batteries",
                        "publication_year": 2021,
                        "cited_by_count": 320,
                        "type": "article",
                        "topics": [{"display_name": "Electrochemistry"}],
                        "authorships": [
                            {
                                "author": {"id": "https://openalex.org/A7001", "display_name": "Qi Lin"},
                                "institutions": [{"display_name": "Pacific University of Science"}],
                                "raw_affiliation_strings": ["School of Materials, Pacific University of Science"],
                            }
                        ],
                    },
                    {
                        "id": "https://openalex.org/W6002",
                        "title": "In-Situ Cryo-EM Characterization of Dendrite Interfaces",
                        "publication_year": 2023,
                        "cited_by_count": 190,
                        "type": "article",
                        "topics": [{"display_name": "Materials Characterization"}],
                        "authorships": [
                            {
                                "author": {"id": "https://openalex.org/A7001", "display_name": "Qi Lin"},
                                "institutions": [{"display_name": "Pacific University of Science"}],
                                "raw_affiliation_strings": ["Pacific University of Science"],
                            }
                        ],
                    },
                ]
                return NS(status_code=200, json=lambda: {"meta": {"count": 2}, "results": rows})
            return NS(status_code=200, json=lambda: {"data": [], "search": []})

        compiler_plan = {
            "primary_author_id": "A7001",
            "chosen_author_ids": ["A7001"],
            "english_names": ["Qi Lin"],
            "known_institutions": [
                {"institution": "Pacific University of Science", "aliases": ["PUS"], "year_from": 2016, "year_to": None}
            ],
            "directions": [
                {
                    "direction_id": "solid_state_electrolytes",
                    "name": "固态电解质材料",
                    "description": "石榴石型锂离子固态电解质",
                    "basis": "已确权高被引论文语料归纳",
                    "basis_kind": "corpus_synthesized",
                    "homepage_quote": None,
                    "anchor_work_ids": ["W6001"],
                    "weighted_keywords": [{"term": "solid-state electrolytes", "weight": 9}, {"term": "lithium garnet", "weight": 8}],
                },
                {
                    "direction_id": "interface_characterization",
                    "name": "电极界面冷冻电镜表征",
                    "description": "枝晶与界面原位表征",
                    "basis": "已确权高被引论文语料归纳",
                    "basis_kind": "corpus_synthesized",
                    "homepage_quote": None,
                    "anchor_work_ids": ["W6002"],
                    "weighted_keywords": [{"term": "cryo-em", "weight": 9}, {"term": "dendrite interfaces", "weight": 8}],
                },
            ],
            "confirmed_work_assignments": [
                {"work_id": "W6001", "direction_id": "solid_state_electrolytes"},
                {"work_id": "W6002", "direction_id": "interface_characterization"},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gw, _ = _mock_sequenced_gateway(tpath, [compiler_plan])
            # Pure Chinese name + pure Chinese affiliation with sub-school suffix, NO english_name, NO homepage!
            seed = ZeroConfigScholarSeed(name="林栖", affiliation="太平洋理工大学材料科学与工程学院")
            contract, report = asyncio.run(
                compile_verified_scholar_contract_async(
                    seed,
                    gateway=gw,
                    allow_network=True,
                    cache_dir=tpath,
                    http_get=fake_get,
                )
            )
            self.assertEqual(report.identity_status, "verified_multi_source")
            self.assertEqual(report.verified_sources, ["OpenAlex", "ORCID"])
            self.assertEqual(report.verified_orcid, "0000-0002-1111-2222")
            self.assertIn("Pacific University of Science", report.resolved_institution_aliases)
            self.assertIn("太平洋理工大学", report.resolved_institution_aliases)
            # Confirm Stage 1 attribution succeeds cleanly across the CJK <-> English bridge!
            ap = fetch_openalex_author_works("A7001", scholar_affiliation=seed.affiliation, limit=50, allow_network=True, cache_dir=tpath, http_get=fake_get)
            audited = audit_author_candidates(ap["works"], contract)
            sel = select_representative_works(audited, contract, index_total=2)
            self.assertEqual(sel.confirmed_count, 2)
            self.assertEqual(sel.selected_work_ids, ["W6001", "W6002"])

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_root_path_personal_domain_without_name_in_title_and_second_orcid_fallback(self) -> None:
        """Tests 2 & 3 & Frozen-Candidates:
        - Root URL `https://rostova-group.org/` whose `<title>` is `"Distributed Systems Group"` (does NOT contain scholar's name!)
          MUST still verify via structured owner extraction + verbatim `homepage_identity_quote` grounding + `<a href>` ORCID icon!
        - Candidate #1 on OpenAlex carries a homonym's wrong-university ORCID (`0000-0009-0000-1111` at `unrelated hospital`),
          while Candidate #2 / homepage carries the true scholar's ORCID (`0000-0001-2345-6789` at `Pacific Institute of Computing`)
          — multi-ORCID traversal MUST reject #1 and verify #2!
        - OpenAlex raw `affiliations` on `A9001` contain noisy post-PhD year `2024` on `Northern Tech University`,
          which MUST NOT stretch `Northern Tech University`'s `year_to=2014` tenure window!
        """
        root_personal_html = """
        <html><head><title>Welcome - Distributed Systems Research Lab</title></head>
        <body>
          <a href="https://orcid.org/0000-0001-2345-6789">ORCID Profile</a>
          <p>Dr. Elena Rostova is a Professor at Pacific Institute of Computing (2015–present), after completing her Ph.D. and postdoctoral research at Northern Tech University (2008–2014).</p>
          <h3>Research Themes</h3>
          <ul>
            <li>Byzantine State Machine Replication</li>
            <li>Deterministic Model Checking</li>
            <li>Disaggregated Cloud Storage</li>
          </ul>
        </body></html>
        """.encode("utf-8")

        homonym_orcid_1 = {
            "person": {"name": {"given-names": {"value": "Elena"}, "family-name": {"value": "Rostova"}}},
            "activities-summary": {
                "employments": {
                    "affiliation-group": [
                        {"summaries": [{"employment-summary": {"organization": {"name": "Central Veterinary Clinic"}, "start-date": {"year": {"value": "2019"}}}}]}
                    ]
                }
            },
        }
        true_orcid_2 = {
            "person": {
                "name": {"given-names": {"value": "Elena"}, "family-name": {"value": "Rostova"}},
                "other-names": {"other-name": [{"content": "艾琳娜"}]},
            },
            "activities-summary": {
                "employments": {
                    "affiliation-group": [
                        {"summaries": [{"employment-summary": {"organization": {"name": "Pacific Institute of Computing"}, "start-date": {"year": {"value": "2015"}}}}]}
                    ]
                },
                "educations": {
                    "affiliation-group": [
                        {"summaries": [{"education-summary": {"organization": {"name": "Northern Tech University"}, "start-date": {"year": {"value": "2008"}}, "end-date": {"year": {"value": "2012"}}}}]}
                    ]
                },
            },
        }

        def fake_http_get(url: str, params=None, timeout=20, headers=None):
            if "0000-0009-0000-1111" in url:
                raw_b = json.dumps(homonym_orcid_1).encode("utf-8")
                return NS(status_code=200, content=raw_b, json=lambda: homonym_orcid_1)
            if "0000-0001-2345-6789" in url:
                raw_b = json.dumps(true_orcid_2).encode("utf-8")
                return NS(status_code=200, content=raw_b, json=lambda: true_orcid_2)
            if "rostova-group.org" in url:
                return NS(status_code=200, url=url, content=root_personal_html, headers={"content-type": "text/html; charset=utf-8"})
            if "/institutions" in url:
                return NS(status_code=200, json=lambda: {"results": [{"id": "https://openalex.org/I100", "display_name": "Pacific Institute of Computing"}]})
            if "/authors" in url:
                return NS(
                    status_code=200,
                    json=lambda: {
                        "results": [
                            {
                                # Candidate 1 has a contaminated homonym ORCID!
                                "id": "https://openalex.org/A9001",
                                "display_name": "Elena Rostova",
                                "orcid": "https://orcid.org/0000-0009-0000-1111",
                                "works_count": 50,
                                "cited_by_count": 3000,
                                "affiliations": [
                                    {"institution": {"display_name": "Pacific Institute of Computing"}, "years": [2015, 2020, 2024]},
                                    # Noisy 2024 homonym year on Northern Tech University — MUST NOT expand tenure `year_to`!
                                    {"institution": {"display_name": "Northern Tech University"}, "years": [2009, 2013, 2024]},
                                ],
                                "topics": [{"display_name": "Distributed Systems"}],
                            },
                            {
                                # Candidate 2 split fragment carries the true ORCID!
                                "id": "https://openalex.org/A9002",
                                "display_name": "Elena Rostova",
                                "orcid": "https://orcid.org/0000-0001-2345-6789",
                                "works_count": 12,
                                "cited_by_count": 450,
                                "affiliations": [
                                    {"institution": {"display_name": "Pacific Institute of Computing"}, "years": [2016, 2022]}
                                ],
                                "topics": [{"display_name": "Model Checking"}],
                            },
                        ]
                    },
                )
            if "/works" in url:
                rows = [
                    {
                        "id": "https://openalex.org/W8001",
                        "title": "Byzantine State Machine Replication over WAN",
                        "publication_year": 2019,
                        "cited_by_count": 400,
                        "type": "article",
                        "authorships": [
                            {"author": {"id": "https://openalex.org/A9001", "display_name": "Elena Rostova"}, "institutions": [{"display_name": "Pacific Institute of Computing"}], "raw_affiliation_strings": []},
                            {"author": {"id": "https://openalex.org/A9900", "display_name": "Marco Silva"}, "institutions": [{"display_name": "Pacific Institute of Computing"}], "raw_affiliation_strings": []},
                        ],
                    },
                    {
                        # Transition postdoc paper in 2013 (after 2012 PhD degree, before 2015 seed entry) -> confirmed via pre-seed timeline!
                        "id": "https://openalex.org/W8002",
                        "title": "Deterministic Model Checking for Distributed Protocols",
                        "publication_year": 2013,
                        "cited_by_count": 290,
                        "type": "article",
                        "authorships": [
                            {"author": {"id": "https://openalex.org/A9001", "display_name": "Elena Rostova"}, "institutions": [{"display_name": "Northern Tech University"}], "raw_affiliation_strings": []}
                        ],
                    },
                    {
                        "id": "https://openalex.org/W8003",
                        "title": "Disaggregated Cloud Storage Engine with RDMA",
                        "publication_year": 2022,
                        "cited_by_count": 180,
                        "type": "article",
                        "authorships": [
                            {"author": {"id": "https://openalex.org/A9002", "display_name": "Elena Rostova"}, "institutions": [{"display_name": "Pacific Institute of Computing"}], "raw_affiliation_strings": []}
                        ],
                    },
                ]
                return NS(status_code=200, json=lambda: {"meta": {"count": 3}, "results": rows})
            return NS(status_code=200, json=lambda: {"data": [], "search": []})

        hp_extract_out = {
            "matches_owner": True,
            "homepage_identity_quote": "Dr. Elena Rostova is a Professor at Pacific Institute of Computing (2015–present)",
            "mentioned_orcid": None,
            "publication_title_anchors": [],
            "stated_directions": [
                {"field": "Byzantine Replication", "homepage_quote": "Byzantine State Machine Replication"},
                {"field": "Model Checking", "homepage_quote": "Deterministic Model Checking"},
                {"field": "Cloud Storage", "homepage_quote": "Disaggregated Cloud Storage"},
            ],
        }
        compiler_plan = {
            "primary_author_id": "A9001",
            "chosen_author_ids": ["A9001", "A9002"],
            "english_names": ["Elena Rostova"],
            "known_institutions": [
                {"institution": "Pacific Institute of Computing", "aliases": ["PIC"], "year_from": 2015, "year_to": None},
                {"institution": "Northern Tech University", "aliases": ["NTU"], "year_from": 2008, "year_to": 2012},
            ],
            "directions": [
                {
                    "direction_id": "byzantine_replication",
                    "name": "拜占庭容错复制",
                    "description": "状态机复制",
                    "basis": "个人主页研究方向声明",
                    "basis_kind": "homepage_explicit",
                    "homepage_quote": "Byzantine State Machine Replication",
                    "anchor_work_ids": ["W8001"],
                    "weighted_keywords": [{"term": "byzantine", "weight": 9}, {"term": "state machine replication", "weight": 10}],
                },
                {
                    "direction_id": "model_checking",
                    "name": "确定性模型检测",
                    "description": "协议模型检测",
                    "basis": "个人主页研究方向声明",
                    "basis_kind": "homepage_explicit",
                    "homepage_quote": "Deterministic Model Checking",
                    "anchor_work_ids": ["W8002"],
                    "weighted_keywords": [{"term": "model checking", "weight": 10}],
                },
                {
                    "direction_id": "cloud_storage",
                    "name": "分离式云存储",
                    "description": "云存储引擎",
                    "basis": "幻觉引文降级验证",
                    "basis_kind": "homepage_explicit",
                    "homepage_quote": "NON_EXISTENT_FABRICATED_HOMEPAGE_QUOTE",
                    "anchor_work_ids": ["W8003"],
                    "weighted_keywords": [{"term": "disaggregated", "weight": 9}, {"term": "cloud storage", "weight": 8}],
                },
            ],
            "confirmed_work_assignments": [
                {"work_id": "W8001", "direction_id": "byzantine_replication"},
                {"work_id": "W8002", "direction_id": "model_checking"},
                {"work_id": "W8003", "direction_id": "cloud_storage"},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            # First test: NO homepage passed -> ORCID #1 (`0000-0009-0000-1111` Veterinary Clinic) is rejected,
            # ORCID #2 (`0000-0001-2345-6789` Pacific Institute of Computing) is verified!
            gw_no_hp, _ = _mock_sequenced_gateway(tpath, [compiler_plan])
            seed_no_hp = ZeroConfigScholarSeed(
                name="Elena Rostova",
                affiliation="Pacific Institute of Computing",
            )
            contract_1, report_1 = asyncio.run(
                compile_verified_scholar_contract_async(
                    seed_no_hp,
                    gateway=gw_no_hp,
                    allow_network=True,
                    cache_dir=tpath / "c1",
                    http_get=fake_http_get,
                )
            )
            self.assertEqual(report_1.verified_orcid, "0000-0001-2345-6789")
            # Verify Northern Tech University `year_to` was NOT stretched to 2024 by noisy OpenAlex affiliation years!
            ntu_tenure = next(t for t in contract_1.disambiguation.known_institutions if t.institution == "Northern Tech University")
            self.assertEqual(ntu_tenure.year_to, 2012)

            # Second test: Root-path personal domain `https://rostova-group.org/` (title lacks scholar name!) + `--frozen-candidates`
            frozen_file = tpath / "frozen_candidates.json"
            frozen_file.write_text(
                json.dumps(
                    {
                        "index_total": 3,
                        "works": [
                            {"id": "W8001", "title": "Byzantine State Machine Replication over WAN", "year": 2019, "cited_by_count": 400, "authors": ["Elena Rostova", "Marco Silva"], "identity": {"author_id_match": True, "affiliations": ["Pacific Institute of Computing"]}},
                            {"id": "W8002", "title": "Deterministic Model Checking for Distributed Protocols", "year": 2013, "cited_by_count": 290, "authors": ["Elena Rostova"], "identity": {"author_id_match": True, "affiliations": ["Northern Tech University"]}},
                            {"id": "W8999", "title": "Veterinary Surgery Report", "year": 2024, "cited_by_count": 900, "authors": ["Elena Rostova"], "identity": {"author_id_match": True, "affiliations": ["Northern Tech University"]}},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gw_hp, _ = _mock_sequenced_gateway(tpath, [hp_extract_out, compiler_plan])
            seed_hp = ZeroConfigScholarSeed(
                name="Elena Rostova",
                affiliation="Pacific Institute of Computing",
                official_homepage="https://rostova-group.org/",
            )
            out_bundle = asyncio.run(
                run_standalone_scholar_verification_async(
                    seed_hp,
                    output_dir=tpath / "out_hp",
                    allow_network=True,
                    cache_dir=tpath / "c2",
                    gateway=gw_hp,
                    http_get=fake_http_get,
                    frozen_candidates_path=frozen_file,
                )
            )
            self.assertEqual(out_bundle["identity_status"], "verified_three_source")
            self.assertEqual(out_bundle["verified_homepage_url"], "https://rostova-group.org/")
            self.assertEqual(out_bundle["verified_orcid"], "0000-0001-2345-6789")
            # In frozen regression: W8001 (2019 PIC) & W8002 (2013 NTU <= 2015 seed start) confirmed;
            # W8999 (2024 NTU homonym > 2012 NTU tenure end AND > 2015 seed start, 0 shared co-authors) HELD AMBIGUOUS!
            self.assertEqual(out_bundle["frozen_regression"]["confirmed_count"], 2)
            self.assertEqual(out_bundle["frozen_regression"]["held_ambiguous_count"], 1)

    def test_text_only_gateway_hides_inspect_visual_region_tool_and_checks_l4_heterogeneity(self) -> None:
        """Test 4: `has_vision_capability=False` hides `inspect_visual_region` in `investigate_paper`."""
        cfg_homog = GatewayConfig(text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="deepseek-chat"))
        self.assertFalse(cfg_homog.has_vision_capability)
        self.assertFalse(cfg_homog.is_heterogeneous_l4)

        cfg_hetero_vis = GatewayConfig(
            text=EndpointConfig(base_url="http://mock/v1", api_key="EMPTY", model_name="deepseek-chat"),
            vision=EndpointConfig(base_url="http://mock-vis/v1", api_key="EMPTY", model_name="qwen2.5-vl-72b"),
            l4_verifier=EndpointConfig(base_url="http://mock-l4/v1", api_key="EMPTY", model_name="claude-3-5-sonnet"),
        )
        self.assertTrue(cfg_hetero_vis.has_vision_capability)
        self.assertTrue(cfg_hetero_vis.is_heterogeneous_l4)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            pdf_path = tpath / "text_only.pdf"
            pdf = pymupdf.open()
            p1 = pdf.new_page()
            p1.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "Test Citing Paper\nAlice Smith\nWe adopt ProtoNet [1] as our core encoder.\n",
            )
            p2 = pdf.new_page()
            p2.insert_textbox(
                pymupdf.Rect(40, 40, 550, 760),
                "References\n[1] Bob Jones. 2022. ProtoNet: Fast Encoding. In Proc. ICML.\n",
            )
            pdf.save(str(pdf_path))
            pdf.close()

            target = Work(work_id="W1", title="ProtoNet: Fast Encoding", authors=["Bob Jones"], year=2022, role="target")
            citing = Work(work_id="W2", title="Test Citing Paper", authors=["Alice Smith"], year=2024, role="citing")
            doc = parse_pdf_document(pdf_path, work_id="W2", version_id="v1")
            binding = bind_target_reference(doc, target)

            recorded_tools: list[list[str]] = []

            async def _fake_tool_call(**kw):
                recorded_tools.append([t["function"]["name"] for t in kw.get("tools", [])])
                submit_args = {
                    "claims": [
                        {
                            "object": "ProtoNet",
                            "operation": "adopt",
                            "purpose": "core_method",
                            "modification": "unmodified",
                            "scope": "Core encoder",
                            "statement_zh": "该论文采用 ProtoNet 作为核心编码器。",
                            "evidence_quotes": [{"page": 1, "quote": "We adopt ProtoNet [1] as our core encoder."}],
                        }
                    ]
                }
                return NS(
                    model_dump=lambda mode="json": {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "submit_findings", "arguments": json.dumps(submit_args)},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                    }
                )

            fake_client = NS(
                chat=NS(completions=NS(create=_fake_tool_call)),
                close=staticmethod(lambda: asyncio.sleep(0)),
            )
            ledger = StudyLedger(tpath / "vis_hide.sqlite3")
            ledger.init_ephemeral_study("s_vis", BudgetConfig(max_llm_requests=10, reserved_l4_review_requests=0, reserved_report_synthesis_requests=0))
            gw_text_only = LLMGateway(cfg_homog, ledger, study_id="s_vis", text_client=fake_client)  # type: ignore[arg-type]

            asyncio.run(
                investigate_paper(
                    edge_id="edge:W1<-W2",
                    target=target,
                    citing=citing,
                    doc=doc,
                    binding=binding,
                    gateway=gw_text_only,
                    ledger=ledger,
                    study_id="s_vis",
                    aliases=["ProtoNet"],
                )
            )
            self.assertEqual(recorded_tools[0], ["search_paper", "read_pages", "submit_findings"])
            self.assertNotIn("inspect_visual_region", recorded_tools[0])

    @patch.dict(os.environ, {"AGENT_OFFLINE_ONLY": "0"})
    def test_explicit_orcid_conflict_halts_with_pending_confirmation(self) -> None:
        conflict_orcid = {
            "person": {
                "name": {"given-names": {"value": "Completely"}, "family-name": {"value": "DifferentPerson"}},
                "other-names": {"other-name": []},
            },
            "activities-summary": {},
        }

        def fake_http_get(url: str, params=None, timeout=20, headers=None):
            if "pub.orcid.org" in url:
                raw_b = json.dumps(conflict_orcid).encode("utf-8")
                return NS(status_code=200, content=raw_b, json=lambda: conflict_orcid)
            if "/authors" in url:
                return NS(
                    status_code=200,
                    json=lambda: {
                        "results": [
                            {
                                "id": "https://openalex.org/A9001",
                                "display_name": "Elena Rostova",
                                "works_count": 10,
                                "cited_by_count": 100,
                                "affiliations": [],
                            }
                        ]
                    },
                )
            return NS(status_code=200, json=lambda: {"results": [], "data": [], "search": []})

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            gw, _ = _mock_sequenced_gateway(tpath, [{}])
            seed = ZeroConfigScholarSeed(
                name="Elena Rostova",
                affiliation="Pacific Institute of Computing",
                orcid="0000-0009-9999-999X",
            )
            with self.assertRaises(ScholarDisambiguationPendingError) as ctx:
                asyncio.run(
                    compile_verified_scholar_contract_async(
                        seed,
                        gateway=gw,
                        allow_network=True,
                        cache_dir=tpath,
                        http_get=fake_http_get,
                    )
                )
            self.assertEqual(ctx.exception.report.identity_status, "pending_confirmation")


if __name__ == "__main__":
    unittest.main()
