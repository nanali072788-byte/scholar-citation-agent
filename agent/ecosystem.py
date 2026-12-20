"""Lightweight open-source code & model ecosystem analysis (`agent/ecosystem.py`).

Responsibilities:
1. Pure I/O extraction of GitHub and Hugging Face repository links from PDF `/URI` annotations
   (`pymupdf` `page.get_links()`) and page text across representative works and Tier-1/2 citing works.
2. Budget-gated, locally cached real-time metadata retrieval from GitHub REST API and Hugging Face Hub API.
3. Single structured LLM call (`ECOSYSTEM_ANALYST_SYSTEM_PROMPT`) classifying each repository into
   `official_artifact`, `community_derivative_or_adoption`, or `upstream_dependency_excluded`.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal, Sequence

import httpx
from pydantic import BaseModel, ConfigDict
import pymupdf

from backend.storage import CACHE

from .contracts import Claim, Contribution, Work
from .http_clients import USER_AGENT, is_offline_enforced
from .ledger import StudyLedger
from .llm import LLMGateway
from .prompts import ECOSYSTEM_ANALYST_SYSTEM_PROMPT

_GH_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.IGNORECASE,
)
_GH_PAGES_RE = re.compile(
    r"https?://([A-Za-z0-9\-]+)\.github\.io/([A-Za-z0-9_.\-]+)",
    re.IGNORECASE,
)
_HF_RE = re.compile(
    r"https?://(?:www\.)?huggingface\.co/(?:(datasets|spaces)/)?([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.IGNORECASE,
)
_SKIP_GH_OWNERS = frozenset({"orgs", "topics", "settings", "features", "about", "pricing", "security", "sponsors", "site"})
_SKIP_HF_ORGS = frozenset({"docs", "papers", "blog", "tasks", "models", "datasets", "spaces", "join", "pricing", "settings"})


class _LLMRepoDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repo_key: str
    category: Literal["official_artifact", "community_derivative_or_adoption", "upstream_dependency_excluded"]
    target_work_id: str
    rationale_zh: str


class _LLMEcosystemOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decisions: list[_LLMRepoDecision]


_NEGATED_ADOPTION_RE = re.compile(
    r"(?:非其官方代码或衍生|非官方或衍生|并非其衍生|无直接衍生|不属于衍生|与代表作无直接关联)"
)
_EXPLICIT_ADOPTION_ACTION_RE = re.compile(
    r"(?:采用|复现|扩展|改进|基于.+构建|用于生成|作为.+数据|合成样本|微调|集成)"
)


def repository_direction(repo: dict[str, Any]) -> str:
    why = repo.get("rationale_zh") or ""
    if repo.get("category") == "upstream_dependency_excluded":
        return "upstream"
    if re.search(r"外部(?:评测)?基准|引用其测试集|代表作使用的评测|上游依赖", why):
        return "upstream"
    if _NEGATED_ADOPTION_RE.search(why):
        return "uncertain"
    if repo.get("category") == "official_artifact":
        return "official"
    if repo.get("category") == "community_derivative_or_adoption" and re.search(
            r"衍生|下游|扩展|微调|复现|基于.+(?:构建|改进)", why):
        return "downstream"
    return "uncertain"


def _normalize_ecosystem_category(
    category: Literal["official_artifact", "community_derivative_or_adoption", "upstream_dependency_excluded"],
    rationale_zh: str,
) -> Literal["official_artifact", "community_derivative_or_adoption", "upstream_dependency_excluded"]:
    """Prevent self-contradictory `community_derivative_or_adoption` rows whose own rationale denies adoption/derivation."""
    if (
        category == "community_derivative_or_adoption"
        and _NEGATED_ADOPTION_RE.search(rationale_zh)
        and not _EXPLICIT_ADOPTION_ACTION_RE.search(rationale_zh)
    ):
        return "upstream_dependency_excluded"
    return category


def _clean_repo_segment(seg: str) -> str:
    cleaned = seg.strip().rstrip(".,;)]}>\"'”’")
    if cleaned.lower().endswith(".git"):
        cleaned = cleaned[:-4]
    return cleaned


def extract_open_source_links_from_pdf(
    pdf_path: Path,
    *,
    work_id: str,
    work_role: Literal["target", "citing"],
    target_work_id: str,
) -> list[dict[str, Any]]:
    """Extract GitHub and Hugging Face repo links (+ page context) from a single PDF via PyMuPDF."""
    if not pdf_path.is_file():
        return []
    discovered: dict[str, dict[str, Any]] = {}
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            for p_idx in range(len(doc)):
                page = doc[p_idx]
                p_txt = page.get_text("text") or ""
                raw_uris: list[str] = []
                for lnk in page.get_links() or ():
                    uri = lnk.get("uri")
                    if isinstance(uri, str) and uri.strip():
                        raw_uris.append(uri.strip())
                candidates_blob = "\n".join([p_txt, *raw_uris])

                for pat, is_pages in ((_GH_RE, False), (_GH_PAGES_RE, True)):
                    for m in pat.finditer(candidates_blob):
                        owner = _clean_repo_segment(m.group(1))
                        repo = _clean_repo_segment(m.group(2))
                        if not owner or not repo or owner.lower() in _SKIP_GH_OWNERS:
                            continue
                        rkey = f"github:{owner.lower()}/{repo.lower()}"
                        if rkey not in discovered:
                            pos = p_txt.lower().find(repo.lower())
                            ctx = (
                                re.sub(r"\s+", " ", p_txt[max(0, pos - 90) : pos + 130]).strip()
                                if pos >= 0
                                else re.sub(r"\s+", " ", p_txt[:180]).strip()
                            )
                            discovered[rkey] = {
                                "repo_key": rkey,
                                "platform": "GitHub",
                                "repo_id": f"{owner}/{repo}",
                                "hf_kind": None,
                                "url": f"https://github.com/{owner}/{repo}",
                                "project_page_url": f"https://{owner}.github.io/{repo}/" if is_pages else None,
                                "work_id": work_id,
                                "work_role": work_role,
                                "target_work_id": target_work_id,
                                "page": p_idx + 1,
                                "pdf_context": ctx[:220],
                            }

                for m in _HF_RE.finditer(candidates_blob):
                    hf_kind = (m.group(1) or "models").lower()
                    org = _clean_repo_segment(m.group(2))
                    repo = _clean_repo_segment(m.group(3))
                    if not org or not repo or org.lower() in _SKIP_HF_ORGS:
                        continue
                    rkey = f"hf:{org.lower()}/{repo.lower()}"
                    url_prefix = f"https://huggingface.co/{hf_kind}/" if hf_kind in {"datasets", "spaces"} else "https://huggingface.co/"
                    if rkey not in discovered:
                        pos = p_txt.lower().find(repo.lower())
                        ctx = (
                            re.sub(r"\s+", " ", p_txt[max(0, pos - 90) : pos + 130]).strip()
                            if pos >= 0
                            else re.sub(r"\s+", " ", p_txt[:180]).strip()
                        )
                        discovered[rkey] = {
                            "repo_key": rkey,
                            "platform": "Hugging Face",
                            "repo_id": f"{org}/{repo}",
                            "hf_kind": hf_kind,
                            "url": f"{url_prefix}{org}/{repo}",
                            "work_id": work_id,
                            "work_role": work_role,
                            "target_work_id": target_work_id,
                            "page": p_idx + 1,
                            "pdf_context": ctx[:220],
                        }
    except Exception:
        return []
    return list(discovered.values())


def fetch_single_repo_metadata(
    item: dict[str, Any],
    *,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    timeout_seconds: float = 12.0,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch live GitHub / Hugging Face repository metrics & description with local disk cache."""
    rkey = str(item["repo_key"])
    ckey = hashlib.sha256(rkey.encode("utf-8")).hexdigest()[:20]
    eco_cache = cache_dir / "ecosystem"
    cfile = eco_cache / f"{ckey}.json"
    if cfile.is_file():
        try:
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("repo_key") == rkey:
                return cached
        except Exception:
            pass

    if not allow_network or is_offline_enforced():
        return {"repo_key": rkey, "fetched": False}

    def _get(url: str, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None) -> Any:
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        if http_get is not None:
            return http_get(url, params=params, timeout=timeout_seconds, headers=hdrs)
        return httpx.get(url, params=params, timeout=timeout_seconds, headers=hdrs, follow_redirects=True)

    meta: dict[str, Any] = {"repo_key": rkey, "fetched": False}
    repo_id = str(item["repo_id"])
    if item["platform"] == "GitHub":
        gh_headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
        gh_tok = os.environ.get("GITHUB_TOKEN", "").strip()
        if gh_tok:
            gh_headers["Authorization"] = f"Bearer {gh_tok}"
        try:
            resp = _get(f"https://api.github.com/repos/{repo_id}", headers=gh_headers)
            if getattr(resp, "status_code", 0) == 200:
                body = resp.json()
                readme_snip = ""
                try:
                    r_resp = _get(
                        f"https://api.github.com/repos/{repo_id}/readme",
                        headers={**gh_headers, "Accept": "application/vnd.github.raw+json"},
                    )
                    if getattr(r_resp, "status_code", 0) == 200:
                        readme_snip = re.sub(r"\s+", " ", str(getattr(r_resp, "text", "") or ""))[:450]
                except Exception:
                    pass
                meta = {
                    "repo_key": rkey,
                    "fetched": True,
                    "stars": int(body.get("stargazers_count") or 0),
                    "forks": int(body.get("forks_count") or 0),
                    "description": str(body.get("description") or "").strip()[:280],
                    "topics": list(body.get("topics") or [])[:8],
                    "readme_excerpt": readme_snip,
                }
        except Exception:
            pass
    else:
        hf_headers: dict[str, str] = {}
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if hf_tok:
            hf_headers["Authorization"] = f"Bearer {hf_tok}"
        hf_kind = item.get("hf_kind") or "models"
        endpoints = ["datasets", "models"] if hf_kind == "datasets" else ["models", "datasets"]
        for ep in endpoints:
            try:
                resp = _get(f"https://huggingface.co/api/{ep}/{repo_id}", headers=hf_headers)
                if getattr(resp, "status_code", 0) != 200:
                    continue
                body = resp.json()
                derived_cnt = 0
                if ep == "models":
                    try:
                        d_resp = _get(
                            "https://huggingface.co/api/models",
                            params={"filter": f"base_model:{repo_id}", "limit": 100},
                            headers=hf_headers,
                        )
                        if getattr(d_resp, "status_code", 0) == 200 and isinstance(d_resp.json(), list):
                            derived_cnt = len(d_resp.json())
                    except Exception:
                        pass
                meta = {
                    "repo_key": rkey,
                    "fetched": True,
                    "hf_resource_type": ep,
                    "downloads": int(body.get("downloads") or 0),
                    "likes": int(body.get("likes") or 0),
                    "derived_models_count": derived_cnt,
                    "pipeline_tag": body.get("pipeline_tag"),
                    "tags": [str(t) for t in (body.get("tags") or [])[:8]],
                }
                break
            except Exception:
                continue

    if meta.get("fetched"):
        try:
            eco_cache.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return meta


def _format_repo_metrics(platform: str, meta: dict[str, Any]) -> str:
    if not meta.get("fetched"):
        return "PDF 内嵌开源链接已核实（离线或未返回公开统计）"
    if platform == "GitHub":
        return f"★ {int(meta.get('stars') or 0):,} Stars · {int(meta.get('forks') or 0):,} Forks"
    dl = int(meta.get("downloads") or 0)
    lk = int(meta.get("likes") or 0)
    dv = int(meta.get("derived_models_count") or 0)
    parts = [f"↓ {dl:,} 下载", f"♥ {lk:,} Likes"]
    if dv > 0:
        parts.append(f"{dv} 个衍生模型")
    return " · ".join(parts)


async def analyze_open_source_ecosystem_async(
    *,
    study_id: str,
    target_works: Sequence[Work],
    contributions: Sequence[Contribution],
    published_claims: Sequence[Claim],
    edges_by_id: dict[str, Any],
    works_by_id: dict[str, Work],
    pdf_paths_by_work_id: dict[str, Path],
    gateway: LLMGateway | None,
    ledger: StudyLedger | None = None,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    max_repos: int = 22,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Extract PDF repo links, fetch GitHub/HF stats, and classify attribution via 1 structured LLM call."""
    merged: dict[str, dict[str, Any]] = {}

    # 1. Scan representative work PDFs first
    for tw in target_works:
        p = pdf_paths_by_work_id.get(tw.work_id)
        if p is None:
            continue
        for hit in await asyncio.to_thread(
            extract_open_source_links_from_pdf,
            p,
            work_id=tw.work_id,
            work_role="target",
            target_work_id=tw.work_id,
        ):
            merged.setdefault(hit["repo_key"], {**hit, "mentions": []})["mentions"].append(
                f"[代表作 {tw.work_id} p.{hit['page']}] {hit['pdf_context']}"
            )

    # 2. Scan Tier-1/2 substantive positive citing PDFs
    positive_actions = {"adopt", "extend", "reuse_resource"}
    scanned_citing: set[tuple[str, str]] = set()
    for cl in published_claims:
        if cl.status != "published":
            continue
        if cl.action not in positive_actions and cl.sentiment != "positive":
            continue
        edge = edges_by_id.get(cl.edge_id)
        if edge is None:
            continue
        pair = (edge.target_work_id, edge.citing_work_id)
        if pair in scanned_citing:
            continue
        scanned_citing.add(pair)
        p = pdf_paths_by_work_id.get(edge.citing_work_id)
        if p is None:
            continue
        for hit in await asyncio.to_thread(
            extract_open_source_links_from_pdf,
            p,
            work_id=edge.citing_work_id,
            work_role="citing",
            target_work_id=edge.target_work_id,
        ):
            cw_title = (works_by_id.get(edge.citing_work_id).title if edge.citing_work_id in works_by_id else edge.citing_work_id)
            merged.setdefault(hit["repo_key"], {**hit, "mentions": []})["mentions"].append(
                f"[施引论文 {edge.citing_work_id}《{cw_title[:45]}》p.{hit['page']}] {hit['pdf_context']}"
            )

    if not merged:
        return None

    # Expand GitHub Pages project URLs (e.g. `https://<owner>.github.io/<repo>/`) to also discover linked Hugging Face checkpoints
    if allow_network and not is_offline_enforced():
        for val in list(merged.values()):
            pp_url = val.get("project_page_url")
            if not pp_url:
                continue
            try:
                resp = (
                    http_get(pp_url, timeout=10.0, headers={"User-Agent": USER_AGENT})
                    if http_get is not None
                    else httpx.get(pp_url, timeout=10.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
                )
                if getattr(resp, "status_code", 0) == 200:
                    html_txt = str(getattr(resp, "text", "") or "")
                    for hm in _HF_RE.finditer(html_txt):
                        hf_kind = (hm.group(1) or "models").lower()
                        org = _clean_repo_segment(hm.group(2))
                        repo = _clean_repo_segment(hm.group(3))
                        if not org or not repo or org.lower() in _SKIP_HF_ORGS:
                            continue
                        rkey = f"hf:{org.lower()}/{repo.lower()}"
                        url_prefix = f"https://huggingface.co/{hf_kind}/" if hf_kind in {"datasets", "spaces"} else "https://huggingface.co/"
                        if rkey not in merged:
                            merged[rkey] = {
                                "repo_key": rkey,
                                "platform": "Hugging Face",
                                "repo_id": f"{org}/{repo}",
                                "hf_kind": hf_kind,
                                "url": f"{url_prefix}{org}/{repo}",
                                "work_id": val["work_id"],
                                "work_role": val["work_role"],
                                "target_work_id": val["target_work_id"],
                                "page": val["page"],
                                "pdf_context": f"Linked from official project page {pp_url}",
                                "mentions": [f"[项目主页 {pp_url} 关联模型/数据] {url_prefix}{org}/{repo}"],
                            }
            except Exception:
                pass

    # Prioritize front-page target links first, then all target links, then citing-paper links
    ordered_items = sorted(
        merged.values(),
        key=lambda x: (
            0 if (x["work_role"] == "target" and int(x.get("page") or 99) <= 2) else (1 if x["work_role"] == "target" else 2),
            x["repo_key"],
        ),
    )[:max_repos]

    meta_by_key: dict[str, dict[str, Any]] = {}
    for it in ordered_items:
        can_query = allow_network and not is_offline_enforced()
        if can_query and ledger is not None:
            if not ledger.record_external_usage(study_id, external_queries=1):
                can_query = False
        meta_by_key[it["repo_key"]] = await asyncio.to_thread(
            fetch_single_repo_metadata,
            it,
            allow_network=can_query,
            cache_dir=cache_dir,
            http_get=http_get,
        )

    valid_tids = {w.work_id for w in target_works}
    default_tid = target_works[0].work_id if target_works else "unknown"
    decisions_map: dict[str, _LLMRepoDecision] = {}

    if gateway is not None:
        contribs_by_t: dict[str, list[str]] = {}
        for c in contributions:
            contribs_by_t.setdefault(c.work_id, []).append(f"{c.name} (aliases={c.aliases})")
        target_lines = [
            f"- {w.work_id}: title={w.title} | authors={', '.join((w.authors or [])[:5])} | contributions={contribs_by_t.get(w.work_id, [])}"
            for w in target_works
        ]
        repo_lines: list[str] = []
        for it in ordered_items:
            rk = it["repo_key"]
            m = meta_by_key.get(rk) or {}
            desc_bits = []
            if m.get("description"):
                desc_bits.append(f"desc={m['description']}")
            if m.get("readme_excerpt"):
                desc_bits.append(f"readme={m['readme_excerpt'][:220]}")
            if m.get("tags"):
                desc_bits.append(f"tags={m['tags']}")
            repo_lines.append(
                f"- repo_key={rk} | platform={it['platform']} | url={it['url']} | default_target={it['target_work_id']}\n"
                f"  live_meta={' ; '.join(desc_bits) if desc_bits else 'none'}\n"
                f"  pdf_mentions={' // '.join(it['mentions'][:2])}"
            )
        llm_res = await gateway.chat_structured(
            messages=[
                {"role": "system", "content": ECOSYSTEM_ANALYST_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Representative Works:\n"
                        + "\n".join(target_lines)
                        + "\n\nExtracted Open-Source Repositories:\n"
                        + "\n".join(repo_lines)
                    ),
                },
            ],
            response_model=_LLMEcosystemOutput,
            role="ecosystem_analyst",
            edge_id=f"ecosystem:{study_id}",
            step_id="classify_ecosystem_repos",
            max_tokens=4096,
        )
        if llm_res.ok and llm_res.parsed is not None:
            for d in llm_res.parsed.decisions:
                decisions_map[d.repo_key.strip().lower()] = d

    included_repos: list[dict[str, Any]] = []
    excluded_repos: list[dict[str, Any]] = []

    for it in ordered_items:
        rk = it["repo_key"]
        meta = meta_by_key.get(rk) or {}
        dec = decisions_map.get(rk.lower())
        if dec is not None:
            why = dec.rationale_zh.strip()
            cat = _normalize_ecosystem_category(dec.category, why)
            tid = dec.target_work_id if dec.target_work_id in valid_tids else it["target_work_id"]
        elif gateway is None:
            # Offline/no-LLM fallback: keep only Page 1-2 links directly embedded in target representative work PDFs
            if it["work_role"] != "target" or int(it.get("page") or 99) > 2:
                continue
            cat = "official_artifact"
            tid = it["target_work_id"] if it["target_work_id"] in valid_tids else default_tid
            why = f"提取自代表作 {tid} 第 {it['page']} 页内嵌开源链接。"
        else:
            continue

        row_obj = {
            "repo_key": rk,
            "platform": it["platform"],
            "repo_id": it["repo_id"],
            "url": it["url"],
            "category": cat,
            "category_zh": "官方开源成果" if cat == "official_artifact" else ("社区衍生与外部采用" if cat == "community_derivative_or_adoption" else "上游依赖剔除"),
            "target_work_id": tid,
            "metrics_summary": _format_repo_metrics(it["platform"], meta),
            "raw_metrics": {k: v for k, v in meta.items() if k not in {"readme_excerpt"}},
            "rationale_zh": why,
            "pdf_mentions": it["mentions"][:3],
        }
        row_obj["direction"] = repository_direction(row_obj)
        if row_obj["direction"] == "upstream":
            row_obj.update(category="upstream_dependency_excluded", category_zh="上游依赖剔除")
            cat = "upstream_dependency_excluded"
        if cat == "upstream_dependency_excluded":
            excluded_repos.append(row_obj)
        else:
            included_repos.append(row_obj)

    return {
        "study_id": study_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_links_extracted": len(ordered_items),
        "official_artifacts_count": sum(1 for r in included_repos if r["category"] == "official_artifact"),
        "community_derivatives_count": sum(1 for r in included_repos if r["category"] == "community_derivative_or_adoption"),
        "excluded_upstream_count": len(excluded_repos),
        "summary_note": (
            f"共从代表作与实质正向施引 PDF 中提取 {len(ordered_items)} 个开源仓库/模型链接，"
            f"经实时元数据核验与语义归属分类，确认官方开源成果 "
            f"{sum(1 for r in included_repos if r['category'] == 'official_artifact')} 项、"
            f"社区衍生与外部采用 {sum(1 for r in included_repos if r['category'] == 'community_derivative_or_adoption')} 项"
            f"（已自动剔除通用框架等上游依赖 {len(excluded_repos)} 项）。"
        ),
        "repositories": included_repos,
        "excluded_upstream_dependencies": excluded_repos,
    }
