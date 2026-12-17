"""Unified HTTP client, DOI normalization, and authorized open-PDF helpers (`agent/http_clients.py`).

Consolidates all outbound non-LLM HTTP traffic (OpenAlex API, Semantic Scholar API, and
authorized open-access PDF downloads) onto `httpx` with strict offline gating, redirect
host whitelisting, streaming size caps, and `%PDF-` magic byte verification.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal, Sequence
from urllib.parse import quote, urljoin, urlsplit

import httpx

from backend.storage import CACHE
from backend.tools.pdf import public_url

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_REDIRECT_HOPS = 5
USER_AGENT = "ScholarCitationAgent/2.0 (Academic Research)"

AUTHORIZED_OPEN_PDF_HOSTS: frozenset[str] = frozenset(
    {
        "aclanthology.org",
        "www.aclweb.org",
        "aclweb.org",
        "arxiv.org",
        "export.arxiv.org",
        "www.isca-archive.org",
        "isca-archive.org",
        "proceedings.neurips.cc",
        "papers.nips.cc",
        "hal.science",
        "openreview.net",
        "proceedings.mlr.press",
        "raw.githubusercontent.com",
        "openaccess.thecvf.com",
    }
)


def is_offline_enforced() -> bool:
    return os.environ.get("AGENT_OFFLINE_ONLY") == "1"


def normalize_doi(raw_doi: str | None) -> str | None:
    """Single canonical DOI normalizer used across sources, acquisition, selection, and audit."""
    if not raw_doi:
        return None
    cleaned = str(raw_doi).strip().lstrip("⟨«‹（【《<([{\"'")
    for pfx in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.lower().startswith(pfx):
            cleaned = cleaned[len(pfx) :]
            break
    cleaned = cleaned.strip().rstrip(".,;)]}>\"'⟩»›）】》")
    return cleaned.lower() or None


def resolve_authorized_open_pdf_url(raw_url: str | None) -> str | None:
    """Normalize a legal open-access PDF URL; return `None` if host/scheme is out of scope."""
    if not raw_url or not str(raw_url).strip():
        return None
    trimmed = str(raw_url).strip()
    base = public_url(trimmed)
    if base:
        return base
    try:
        parts = urlsplit(trimmed)
    except ValueError:
        return None
    if parts.scheme not in {"https", "http"}:
        return None
    host = parts.netloc.lower()
    if host not in AUTHORIZED_OPEN_PDF_HOSTS:
        return None
    path_str = parts.path
    if host in {"arxiv.org", "export.arxiv.org"}:
        host = "arxiv.org"
        if path_str.startswith("/abs/"):
            path_str = "/pdf/" + path_str[len("/abs/") :]
    if host in {"www.aclweb.org", "aclweb.org"}:
        m = re.fullmatch(r"/(?:anthology/)?([A-Za-z0-9._\-]+?)(?:\.pdf)?/?", path_str)
        if m:
            return f"https://aclanthology.org/{m.group(1)}.pdf"
    if host == "aclanthology.org":
        m = re.fullmatch(r"/([A-Za-z0-9._\-]+?)(?:\.pdf)?/?", path_str)
        if m:
            return f"https://aclanthology.org/{m.group(1)}.pdf"
    return f"https://{host}{path_str}" + (f"?{parts.query}" if parts.query else "")


def map_doi_to_authorized_open_urls(
    raw_doi: str | None,
) -> list[tuple[str, Literal["published", "preprint", "unknown"], str]]:
    """Deterministic, zero-network open-access DOI mappings (ACL Anthology & arXiv)."""
    doi = normalize_doi(raw_doi)
    if not doi:
        return []
    mapped: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    if doi.startswith("10.18653/v1/"):
        acl_id = doi[len("10.18653/v1/") :].strip("/")
        if re.fullmatch(r"[A-Za-z0-9._\-]+", acl_id):
            if re.fullmatch(r"[a-z]{1,2}\d{2}-\d{3,5}", acl_id):
                dash_idx = acl_id.index("-")
                prefix = acl_id[:dash_idx]
                alpha_part = re.match(r"^[a-z]+", prefix)
                if alpha_part:
                    elen = len(alpha_part.group(0))
                    upper_id = prefix[:elen].upper() + acl_id[elen:]
                    mapped.append((f"https://aclanthology.org/{upper_id}.pdf", "published", f"acl_doi:{doi}->{upper_id}"))
            mapped.append((f"https://aclanthology.org/{acl_id}.pdf", "published", f"acl_doi:{doi}->{acl_id}"))
    elif doi.startswith("10.48550/arxiv."):
        arxiv_id = doi[len("10.48550/arxiv.") :].strip("/")
        if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id):
            mapped.append((f"https://arxiv.org/pdf/{arxiv_id}.pdf", "preprint", f"arxiv_doi:{doi}"))
    return mapped


def infer_stage_from_url(
    url: str | None,
    default: Literal["published", "preprint", "unknown"] = "unknown",
) -> Literal["published", "preprint", "unknown"]:
    if not url:
        return default
    low = url.lower()
    if "arxiv.org/" in low:
        return "preprint"
    if any(
        h in low
        for h in (
            "aclanthology.org/",
            "isca-archive.org/",
            "proceedings.neurips.cc/",
            "proceedings.mlr.press/",
            "openaccess.thecvf.com/",
        )
    ):
        return "published"
    return default


def reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex `abstract_inverted_index`."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                pos_to_word[pos] = str(word)
    if not pos_to_word:
        return ""
    max_pos = max(pos_to_word.keys())
    if max_pos > 4000:
        return " ".join(pos_to_word[k] for k in sorted(pos_to_word.keys()))
    return " ".join(t for t in (pos_to_word.get(i, "") for i in range(max_pos + 1)) if t).strip()


def download_authorized_open_pdf(
    url: str,
    *,
    cache_dir: Path = CACHE,
    allow_network: bool = True,
    timeout_seconds: float = 45.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """Safely download a verified `%PDF-` file from an authorized open host into `cache_dir`."""
    if not allow_network or is_offline_enforced():
        return None, {"outcome": "offline_blocked", "detail": "Network access disabled"}
    norm_url = resolve_authorized_open_pdf_url(url)
    if not norm_url:
        return None, {"outcome": "unsupported_source", "detail": f"Unauthorized host: {url}"}

    chain: list[str] = [norm_url]
    for attempt in range(2):
        curr_url = norm_url
        chain = [norm_url]
        t0 = time.monotonic()
        try:
            if http_get is not None:
                resp = http_get(curr_url, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
                status = getattr(resp, "status_code", 0)
                if status in {429, 500, 502, 503, 504} and attempt == 0:
                    time.sleep(1.0)
                    continue
                if status != 200:
                    return None, {"outcome": "download_failed", "http_status": status, "detail": f"HTTP {status}", "redirect_chain": chain}
                raw_bytes = getattr(resp, "content", b"")
                if not raw_bytes and hasattr(resp, "iter_content"):
                    buf = bytearray()
                    for ch in resp.iter_content(65536):
                        buf.extend(ch)
                        if len(buf) > MAX_PDF_BYTES:
                            return None, {"outcome": "payload_too_large", "http_status": 200, "detail": f"Exceeded {MAX_PDF_BYTES} bytes", "redirect_chain": chain}
                    raw_bytes = bytes(buf)
                if len(raw_bytes) > MAX_PDF_BYTES:
                    return None, {"outcome": "payload_too_large", "http_status": 200, "detail": f"Exceeded {MAX_PDF_BYTES} bytes", "redirect_chain": chain}
            else:
                with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(timeout_seconds, connect=15.0)) as client:
                    raw_bytes = b""
                    for _hop in range(MAX_REDIRECT_HOPS + 1):
                        with client.stream("GET", curr_url, headers={"User-Agent": USER_AGENT}) as resp:
                            status = resp.status_code
                            if status in {301, 302, 303, 307, 308}:
                                loc = resp.headers.get("location")
                                if not loc:
                                    return None, {"outcome": "download_failed", "http_status": status, "detail": "Redirect missing Location", "redirect_chain": chain}
                                next_url = urljoin(curr_url, loc)
                                chain.append(next_url)
                                parts = urlsplit(next_url)
                                if parts.scheme not in {"https", "http"} or parts.netloc.lower() not in AUTHORIZED_OPEN_PDF_HOSTS:
                                    return None, {"outcome": "redirect_out_of_scope", "http_status": status, "detail": f"Redirect escaped authorized hosts to {parts.netloc}", "redirect_chain": chain}
                                curr_url = next_url
                                continue
                            if status in {429, 500, 502, 503, 504}:
                                if attempt == 0:
                                    time.sleep(1.2)
                                    raw_bytes = b"__RETRY__"
                                    break
                                return None, {"outcome": "download_failed", "http_status": status, "detail": f"Transient HTTP {status}", "redirect_chain": chain}
                            if status != 200:
                                return None, {"outcome": "download_failed", "http_status": status, "detail": f"HTTP {status}", "redirect_chain": chain}
                            buf = bytearray()
                            for chunk in resp.iter_bytes(65536):
                                if time.monotonic() - t0 > timeout_seconds:
                                    return None, {"outcome": "download_failed", "http_status": 200, "detail": "Streaming read timed out", "redirect_chain": chain}
                                buf.extend(chunk)
                                if len(buf) > MAX_PDF_BYTES:
                                    return None, {"outcome": "payload_too_large", "http_status": 200, "detail": f"Exceeded {MAX_PDF_BYTES} bytes", "redirect_chain": chain}
                            raw_bytes = bytes(buf)
                            break
                    else:
                        return None, {"outcome": "download_failed", "detail": "Exceeded maximum redirect hops", "redirect_chain": chain}
                    if raw_bytes == b"__RETRY__":
                        continue

            if not raw_bytes.startswith(b"%PDF-"):
                return None, {"outcome": "invalid_pdf_response", "http_status": 200, "detail": f"magic={raw_bytes[:12]!r}", "redirect_chain": chain}

            content_sha = hashlib.sha256(raw_bytes).hexdigest()
            cache_dir.mkdir(parents=True, exist_ok=True)
            url_key = hashlib.sha256(norm_url.encode("utf-8")).hexdigest()
            dest = cache_dir / f"{url_key}.pdf"
            dest.write_bytes(raw_bytes)
            return dest, {
                "outcome": "ok",
                "http_status": 200,
                "local_path": dest.name,
                "content_sha256": content_sha,
                "redirect_chain": chain,
                "detail": f"Downloaded {len(raw_bytes)} bytes",
            }
        except Exception as exc:
            if attempt == 0:
                time.sleep(0.8)
                continue
            return None, {"outcome": "download_failed", "detail": f"{type(exc).__name__}: {exc}", "redirect_chain": chain}

    return None, {"outcome": "download_failed", "detail": "Exhausted download attempts", "redirect_chain": chain}


def fetch_openalex_work_locations(
    work_id: str,
    *,
    allow_network: bool = True,
    timeout_seconds: float = 15.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[list[tuple[str, Literal["published", "preprint", "unknown"], str]], int | None, str]:
    """Query OpenAlex `/works/<id>` for authorized open PDF URLs & mappable DOIs."""
    if not allow_network or is_offline_enforced():
        return [], None, "offline_blocked"
    oa_url = f"https://api.openalex.org/works/{work_id}"
    params: dict[str, str] = {}
    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if oa_key:
        params["api_key"] = oa_key
    try:
        if http_get is not None:
            resp = http_get(oa_url, params=params or None, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        else:
            resp = httpx.get(oa_url, params=params or None, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200:
            return [], resp.status_code, f"HTTP {resp.status_code}"
        payload = resp.json()
    except Exception as exc:
        return [], None, f"{type(exc).__name__}: {exc}"

    out: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    seen: set[str] = set()
    locs = []
    for k in ("best_oa_location", "primary_location"):
        if payload.get(k):
            locs.append(payload[k])
    locs.extend(payload.get("locations") or [])
    for loc in locs:
        for k in ("pdf_url", "landing_page_url"):
            u = resolve_authorized_open_pdf_url(loc.get(k))
            if u and u not in seen:
                seen.add(u)
                out.append((u, infer_stage_from_url(u), f"openalex_locations:{work_id}"))
    ids_obj = payload.get("ids") or {}
    oa_doi = normalize_doi(ids_obj.get("doi") or payload.get("doi"))
    for u, stg, note in map_doi_to_authorized_open_urls(oa_doi):
        if u not in seen:
            seen.add(u)
            out.append((u, stg, f"openalex_{note}"))
    return out, 200, f"Found {len(out)} open candidate(s)"


def fetch_s2_open_pdf_by_doi(
    raw_doi: str,
    *,
    allow_network: bool = True,
    timeout_seconds: float = 15.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[list[tuple[str, Literal["published", "preprint", "unknown"], str]], int | None, str]:
    """Query Semantic Scholar by DOI for `openAccessPdf` and `externalIds.ArXiv`."""
    if not allow_network or is_offline_enforced():
        return [], None, "offline_blocked"
    doi = normalize_doi(raw_doi)
    if not doi:
        return [], None, "empty_doi"
    s2_url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi, safe='')}?fields=title,year,openAccessPdf,externalIds"
    headers = {"User-Agent": USER_AGENT}
    s2_key = os.environ.get("S2_API_KEY", "").strip()
    if s2_key:
        headers["x-api-key"] = s2_key
    try:
        if http_get is not None:
            resp = http_get(s2_url, timeout=timeout_seconds, headers=headers)
        else:
            resp = httpx.get(s2_url, timeout=timeout_seconds, headers=headers)
        if resp.status_code != 200:
            return [], resp.status_code, f"HTTP {resp.status_code}"
        payload = resp.json()
    except Exception as exc:
        return [], None, f"{type(exc).__name__}: {exc}"

    out: list[tuple[str, Literal["published", "preprint", "unknown"], str]] = []
    seen: set[str] = set()
    oa_pdf = (payload.get("openAccessPdf") or {}).get("url")
    norm_oa = resolve_authorized_open_pdf_url(oa_pdf)
    if norm_oa:
        seen.add(norm_oa)
        out.append((norm_oa, infer_stage_from_url(norm_oa), f"s2_openAccessPdf:{doi}"))
    arxiv_id = (payload.get("externalIds") or {}).get("ArXiv")
    if isinstance(arxiv_id, str) and re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id.strip()):
        arx_u = f"https://arxiv.org/pdf/{arxiv_id.strip()}.pdf"
        if arx_u not in seen:
            out.append((arx_u, "preprint", f"s2_arxiv:{arxiv_id.strip()}"))
    return out, 200, f"Found {len(out)} S2 candidate(s)"


def fetch_openalex_abstracts_batch(
    work_ids: Sequence[str],
    *,
    allow_network: bool = True,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], int | None, str]:
    """Fetch a batch (<=50) of OpenAlex work abstracts."""
    if not allow_network or is_offline_enforced():
        return {}, None, "offline_blocked"
    if not work_ids:
        return {}, 200, "empty"
    params: dict[str, Any] = {
        "filter": "openalex:" + "|".join(work_ids),
        "per-page": len(work_ids),
        "select": "id,title,abstract_inverted_index",
    }
    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if oa_key:
        params["api_key"] = oa_key
    try:
        if http_get is not None:
            resp = http_get("https://api.openalex.org/works", params=params, timeout=timeout_seconds)
        else:
            resp = httpx.get("https://api.openalex.org/works", params=params, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        if getattr(resp, "status_code", 0) != 200:
            return {}, getattr(resp, "status_code", None), f"HTTP {getattr(resp, 'status_code', 'err')}"
        data = resp.json()
    except Exception as exc:
        return {}, None, f"{type(exc).__name__}: {exc}"

    out: dict[str, str] = {}
    for item in data.get("results") or []:
        raw_oid = str(item.get("id") or "")
        wid = raw_oid.rstrip("/").rsplit("/", 1)[-1]
        if wid.startswith("W"):
            out[wid] = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
    return out, 200, "ok"
