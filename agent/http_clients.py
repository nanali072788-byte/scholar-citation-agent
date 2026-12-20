"""Unified HTTP client, DOI normalization, and authorized open-PDF helpers (`agent/http_clients.py`).

Consolidates all outbound non-LLM HTTP traffic (OpenAlex API, Semantic Scholar API, and
authorized open-access PDF downloads) onto `httpx` with strict offline gating, redirect
host whitelisting, streaming size caps, and `%PDF-` magic byte verification.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence
import unicodedata
from urllib.parse import quote, urljoin, urlsplit

import httpx

from backend.storage import CACHE
from backend.tools.pdf import public_url

from .defaults import DEFAULTS

# Fallback cap; `defaults.json` `acquisition.max_pdf_mib` overrides it.
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_REDIRECT_HOPS = 5
# Wall-clock ceiling for one streaming download; the per-read timeout is a stall timeout.
MAX_DOWNLOAD_SECONDS = 240.0
USER_AGENT = (
    "ScholarCitationAgent/2.1 "
    "(https://github.com/open-academic-tools/scholar-citation-agent; "
    "mailto:academic-citation-audit@example.org) httpx/0.28"
)

# Open hosts only. The last three are the ICLR proceedings and the two institutional repositories
# (Cambridge Apollo, Glasgow Enlighten) that V3.1 refused; Apollo's legacy URLs are rewritten below.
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
        "proceedings.iclr.cc",
        "api.repository.cam.ac.uk",
        "eprints.gla.ac.uk",
        "zenodo.org",
        "ojs.aaai.org",
        "jmlr.org",
        "www.jair.org",
        "direct.mit.edu",
        "pmc.ncbi.nlm.nih.gov",
        "europepmc.org",
        "core.ac.uk",
        "escholarship.org",
        "spiral.imperial.ac.uk",
    }
)


def is_offline_enforced() -> bool:
    return os.environ.get("AGENT_OFFLINE_ONLY") == "1"


def _acquisition_config() -> dict[str, Any]:
    return DEFAULTS.get("acquisition") or {}


def max_pdf_bytes() -> int:
    """Per-file PDF cap. V3.1 met a 36.7 MiB open PDF, so the cap is configured, not hard-coded."""
    mib = _acquisition_config().get("max_pdf_mib")
    if isinstance(mib, (int, float)) and not isinstance(mib, bool) and mib > 0:
        return int(mib) * 1024 * 1024
    return MAX_PDF_BYTES


class _HostPacer:
    """Per-host spacing for outbound requests, lengthened by `Retry-After`.

    Edge acquisition runs in a thread pool, so requests to one host can overlap. This keeps one
    request per interval per host, and a 429 cools the host down for the callers that follow.
    """

    def __init__(self) -> None:
        self._ready_at: dict[str, float] = {}
        self._lock = threading.Lock()

    def claim(self, host: str, interval: float) -> None:
        """Reserve the next slot on `host` and sleep until it starts."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._ready_at.get(host, now))
            self._ready_at[host] = start + interval
        if start > now:
            time.sleep(start - now)

    def defer(self, host: str, seconds: float) -> None:
        with self._lock:
            self._ready_at[host] = max(self._ready_at.get(host, 0.0), time.monotonic() + seconds)


_PACER = _HostPacer()


def _retry_after_seconds(resp: Any) -> float | None:
    """`Retry-After` of a response in seconds, read the way `agent.llm` reads it (clamped to a minute)."""
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("retry-after") or headers.get("Retry-After")
    try:
        return max(0.5, min(60.0, float(raw)))
    except (TypeError, ValueError):
        return None


def _paced_get(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str] | None,
    timeout: float,
    http_get: Callable[..., Any] | None,
) -> Any:
    """GET a metadata API with per-host pacing and at most one retry that honours `Retry-After`.

    An injected `http_get` is never paced or slept, so offline tests run instantly. A 429 whose
    `Retry-After` exceeds the configured wait is not retried; the host is still deferred.
    """
    host = urlsplit(url).netloc.lower()
    config = _acquisition_config()
    interval = float(
        (config.get("host_min_interval_seconds") or {}).get(host) or config.get("default_host_min_interval_seconds") or 0.0
    )
    get = http_get or httpx.get
    if http_get is None:
        _PACER.claim(host, interval)
    resp = get(url, params=params, headers=headers, timeout=timeout)
    status = getattr(resp, "status_code", 0)
    if status not in {429, 503}:
        return resp
    wait = _retry_after_seconds(resp)
    max_wait = float(config.get("retry_after_max_wait_seconds") or 0.0)
    if wait is not None and wait <= max_wait:
        if http_get is None:
            _PACER.defer(host, wait)
            _PACER.claim(host, interval)
        return get(url, params=params, headers=headers, timeout=timeout)
    _PACER.defer(host, max(wait or 0.0, interval))
    return resp


def _non_200_download(status: int, chain: list[str]) -> dict[str, Any]:
    """A 202 is a bot challenge page, not a transient error: it is reported and never retried."""
    if status == 202:
        return {"outcome": "challenge_page", "http_status": status, "detail": f"HTTP {status}: challenge page, not retried", "redirect_chain": chain}
    return {"outcome": "download_failed", "http_status": status, "detail": f"HTTP {status}", "redirect_chain": chain}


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
    if host in {"www.repository.cam.ac.uk", "repository.cam.ac.uk"}:
        # Apollo moved to DSpace 7: the legacy bitstream path is served by the API host, and the
        # www front end answers an HTTP/1.1 client with 503. This is the server's own redirect target.
        legacy = re.fullmatch(r"/bitstreams/([0-9a-fA-F-]{36})/download/?", parts.path)
        if legacy:
            return f"https://api.repository.cam.ac.uk/server/api/core/bitstreams/{legacy.group(1)}/content"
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
            "proceedings.iclr.cc/",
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
    cap = max_pdf_bytes()
    too_large = {"outcome": "payload_too_large", "http_status": 200, "detail": f"Exceeded {cap} bytes"}
    max_wait = float(_acquisition_config().get("retry_after_max_wait_seconds") or 0.0)
    host = urlsplit(norm_url).netloc.lower()
    if http_get is None:
        _PACER.claim(host, float(_acquisition_config().get("host_min_interval_seconds", {}).get(host) or _acquisition_config().get("default_host_min_interval_seconds") or 0.0))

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
                    return None, _non_200_download(status, chain)
                raw_bytes = getattr(resp, "content", b"")
                if not raw_bytes and hasattr(resp, "iter_content"):
                    buf = bytearray()
                    for ch in resp.iter_content(65536):
                        buf.extend(ch)
                        if len(buf) > cap:
                            return None, dict(too_large, redirect_chain=chain)
                    raw_bytes = bytes(buf)
                if len(raw_bytes) > cap:
                    return None, dict(too_large, redirect_chain=chain)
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
                                # One retry, and only when `Retry-After` asks for a tolerable wait.
                                wait = _retry_after_seconds(resp)
                                if attempt == 0 and (wait is None or wait <= max_wait):
                                    time.sleep(wait or 1.2)
                                    raw_bytes = b"__RETRY__"
                                    break
                                _PACER.defer(urlsplit(curr_url).netloc.lower(), min(wait or 0.0, 60.0))
                                return None, {"outcome": "download_failed", "http_status": status, "detail": f"Transient HTTP {status}", "redirect_chain": chain}
                            if status != 200:
                                return None, _non_200_download(status, chain)
                            buf = bytearray()
                            last_progress = time.monotonic()
                            for chunk in resp.iter_bytes(65536):
                                now = time.monotonic()
                                # The timeout is per stall, so a large file only needs to keep making progress.
                                if now - last_progress > timeout_seconds or now - t0 > MAX_DOWNLOAD_SECONDS:
                                    return None, {"outcome": "download_failed", "http_status": 200, "detail": "Streaming read timed out", "redirect_chain": chain}
                                last_progress = now
                                buf.extend(chunk)
                                if len(buf) > cap:
                                    return None, dict(too_large, redirect_chain=chain)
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
        resp = _paced_get(oa_url, params=params or None, headers={"User-Agent": USER_AGENT}, timeout=timeout_seconds, http_get=http_get)
        status = getattr(resp, "status_code", 0)
        if status != 200:
            return [], status, "rate_limited" if status in {429, 503} else f"HTTP {status}"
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
        resp = _paced_get(s2_url, params=None, headers=headers, timeout=timeout_seconds, http_get=http_get)
        status = getattr(resp, "status_code", 0)
        if status != 200:
            return [], status, "rate_limited" if status in {429, 503} else f"HTTP {status}"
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


def _extract_openalex_work_enrichment(item: dict[str, Any]) -> dict[str, Any]:
    """Extract abstract, alternate open PDF URLs, arXiv ID, and structured authorships from an OpenAlex Work."""
    abs_txt = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
    alt_urls: list[str] = []
    locs = []
    if item.get("best_oa_location"):
        locs.append(item["best_oa_location"])
    if item.get("primary_location"):
        locs.append(item["primary_location"])
    locs.extend(item.get("locations") or [])
    for loc in locs:
        if not isinstance(loc, dict):
            continue
        for k in ("pdf_url", "landing_page_url"):
            u = resolve_authorized_open_pdf_url(loc.get(k))
            if u and u not in alt_urls:
                alt_urls.append(u)

    arxiv_val: str | None = None
    ids_obj = item.get("ids") or {}
    for probe in (
        ids_obj.get("arxiv"),
        *[loc.get(k) for loc in locs if isinstance(loc, dict) for k in ("landing_page_url", "pdf_url")],
    ):
        if probe:
            m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", str(probe), re.IGNORECASE)
            if m:
                arxiv_val = m.group(1)
                arx_pdf = f"https://arxiv.org/pdf/{arxiv_val}.pdf"
                if arx_pdf not in alt_urls:
                    alt_urls.append(arx_pdf)
                break

    authorships_out: list[dict[str, Any]] = []
    for auth in item.get("authorships") or []:
        if not isinstance(auth, dict):
            continue
        a_obj = auth.get("author") or {}
        raw_aid = str(a_obj.get("id") or "")
        aid = raw_aid.rstrip("/").rsplit("/", 1)[-1] if raw_aid else ""
        insts = [
            str(inst.get("display_name") or "").strip()
            for inst in (auth.get("institutions") or [])
            if isinstance(inst, dict) and str(inst.get("display_name") or "").strip()
        ]
        raw_affs = [
            str(s).strip()
            for s in (auth.get("raw_affiliation_strings") or [])
            if isinstance(s, str) and str(s).strip()
        ]
        authorships_out.append(
            {
                "display_name": str(a_obj.get("display_name") or "").strip(),
                "author_id": aid,
                "orcid": str(a_obj.get("orcid") or "").strip() or None,
                "institutions": list(dict.fromkeys([*insts, *raw_affs]))[:4],
            }
        )

    primary = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
    oa = item.get("best_oa_location") if isinstance(item.get("best_oa_location"), dict) else {}
    venue = primary.get("source") or oa.get("source") or {}

    return {
        "abstract": abs_txt,
        "arxiv_id": arxiv_val,
        "alternate_pdf_urls": alt_urls,
        "authorships": authorships_out,
        "work_type": item.get("type"),
        "source_name": venue.get("display_name") if isinstance(venue, dict) else None,
    }


def fetch_openalex_works_enrichment_batch(
    work_ids: Sequence[str],
    *,
    allow_network: bool = True,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], int | None, str]:
    """Fetch a batch (<=50) of OpenAlex works with abstracts, alternate OA locations, IDs, and authorships."""
    if not allow_network or is_offline_enforced():
        return {}, None, "offline_blocked"
    if not work_ids:
        return {}, 200, "empty"
    params: dict[str, Any] = {
        "filter": "openalex:" + "|".join(work_ids),
        "per-page": len(work_ids),
        "select": "id,title,type,abstract_inverted_index,authorships,locations,ids,best_oa_location,primary_location,doi",
    }
    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if oa_key:
        params["api_key"] = oa_key
    try:
        if http_get is not None:
            resp = http_get("https://api.openalex.org/works", params=params, timeout=timeout_seconds)
        else:
            resp = httpx.get(
                "https://api.openalex.org/works",
                params=params,
                timeout=timeout_seconds,
                headers={"User-Agent": USER_AGENT},
            )
        if getattr(resp, "status_code", 0) != 200:
            return {}, getattr(resp, "status_code", None), f"HTTP {getattr(resp, 'status_code', 'err')}"
        data = resp.json()
    except Exception as exc:
        return {}, None, f"{type(exc).__name__}: {exc}"

    out: dict[str, dict[str, Any]] = {}
    for item in data.get("results") or []:
        raw_oid = str(item.get("id") or "")
        wid = raw_oid.rstrip("/").rsplit("/", 1)[-1]
        if wid.startswith("W"):
            out[wid] = _extract_openalex_work_enrichment(item)
    return out, 200, "ok"


def fetch_openalex_abstracts_batch(
    work_ids: Sequence[str],
    *,
    allow_network: bool = True,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], int | None, str]:
    """Fetch a batch (<=50) of OpenAlex work abstracts (thin projection over enrichment batch)."""
    enr_map, code, detail = fetch_openalex_works_enrichment_batch(
        work_ids,
        allow_network=allow_network,
        timeout_seconds=timeout_seconds,
        http_get=http_get,
    )
    return {wid: str(v.get("abstract") or "") for wid, v in enr_map.items()}, code, detail


def _strip_html_to_text(raw_html: str, max_chars: int = 4500) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _extract_wikidata_year(claim_obj: dict[str, Any]) -> str | None:
    quals = claim_obj.get("qualifiers") or {}
    for p585 in quals.get("P585") or []:
        dv = ((p585.get("datavalue") or {}).get("value") or {})
        t_str = str(dv.get("time") or "")
        m = re.search(r"([12]\d{3})", t_str)
        if m:
            return m.group(1)
    return None


def _extract_wikidata_ref_url(claim_obj: dict[str, Any]) -> str | None:
    for ref_block in claim_obj.get("references") or []:
        snaks = ref_block.get("snaks") or {}
        for p854 in snaks.get("P854") or []:
            val = (p854.get("datavalue") or {}).get("value")
            if isinstance(val, str) and val.startswith(("https://", "http://")):
                return val.strip()
    return None


def fetch_author_honor_evidence_bundle(
    author_name: str,
    *,
    affiliation_hint: str = "",
    allow_network: bool = True,
    timeout_seconds: float = 15.0,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
) -> list[dict[str, str]]:
    """Retrieve verifiable online web/encyclopedia documents for an author's scholarly honors.

    Tier A: Search API (`TAVILY_API_KEY` or `SERPER_API_KEY`) when configured in `.env`.
    Tier B: Keyless authoritative knowledge bases (Wikidata P166/P108/P585 + Wikipedia plain-text extract
            + OpenAlex author institution profile).
    """
    if not allow_network or is_offline_enforced() or not author_name.strip():
        return []

    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _get(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        if http_get is not None:
            return http_get(url, params=params, timeout=timeout_seconds, headers=hdrs)
        return httpx.get(url, params=params, timeout=timeout_seconds, headers=hdrs, follow_redirects=True)

    def _post(url: str, *, json_body: dict[str, Any], headers: dict[str, str] | None = None) -> Any:
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        if http_post is not None:
            return http_post(url, json=json_body, timeout=timeout_seconds, headers=hdrs)
        return httpx.post(url, json=json_body, timeout=timeout_seconds, headers=hdrs)

    # Tier A1: Tavily Search API (optional)
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    aff_clause = f' "{affiliation_hint}"' if affiliation_hint.strip() else ""
    query_str = f'"{author_name.strip()}"{aff_clause} (Fellow OR Academician OR 院士 OR "Turing Award" OR "Nobel")'
    if tavily_key:
        try:
            resp = _post(
                "https://api.tavily.com/search",
                json_body={
                    "api_key": tavily_key,
                    "query": query_str,
                    "search_depth": "basic",
                    "max_results": 4,
                },
            )
            if getattr(resp, "status_code", 0) == 200:
                for r in (resp.json().get("results") or [])[:4]:
                    u = str(r.get("url") or "").strip()
                    content = re.sub(r"\s+", " ", str(r.get("content") or "")).strip()
                    title = str(r.get("title") or "").strip()
                    if u.startswith(("https://", "http://")) and len(content) >= 25 and u not in seen_urls:
                        seen_urls.add(u)
                        sources.append(
                            {
                                "provider": "tavily_web_search",
                                "source_url": u,
                                "title": title,
                                "text": f"{title}. {content}"[:4500],
                            }
                        )
        except Exception:
            pass

    # Tier A2: Serper Search API (optional)
    serper_key = os.environ.get("SERPER_API_KEY", "").strip()
    if serper_key and not sources:
        try:
            resp = _post(
                "https://google.serper.dev/search",
                json_body={"q": query_str, "num": 4},
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            )
            if getattr(resp, "status_code", 0) == 200:
                for r in (resp.json().get("organic") or [])[:4]:
                    u = str(r.get("link") or "").strip()
                    snip = re.sub(r"\s+", " ", str(r.get("snippet") or "")).strip()
                    title = str(r.get("title") or "").strip()
                    if u.startswith(("https://", "http://")) and len(snip) >= 20 and u not in seen_urls:
                        seen_urls.add(u)
                        page_txt = f"{title}. {snip}"
                        # Fetch authoritative HTML page text when snippet is brief
                        if len(snip) < 260 and not u.lower().endswith(".pdf"):
                            try:
                                presp = _get(u)
                                if getattr(presp, "status_code", 0) == 200 and "html" in str(getattr(presp, "headers", {}).get("content-type", "")).lower():
                                    stripped = _strip_html_to_text(presp.text)
                                    if len(stripped) >= 60:
                                        page_txt = f"{title}. {snip} {stripped}"[:4500]
                            except Exception:
                                pass
                        sources.append(
                            {
                                "provider": "serper_web_search",
                                "source_url": u,
                                "title": title,
                                "text": page_txt[:4500],
                            }
                        )
        except Exception:
            pass

    # Tier B: Keyless Wikidata (P166 awards + P108 employers + P585 dates) + Wikipedia extracts + OpenAlex authors
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", author_name))
    search_lang = "zh" if has_cjk else "en"
    try:
        wd_search = _get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbsearchentities",
                "search": author_name.strip(),
                "language": search_lang,
                "limit": 3,
                "format": "json",
            },
        )
        qids: list[str] = []
        if getattr(wd_search, "status_code", 0) == 200:
            for hit in (wd_search.json().get("search") or [])[:3]:
                qid = str(hit.get("id") or "").strip()
                if qid.startswith("Q") and qid not in qids:
                    qids.append(qid)
        if qids:
            wd_ent = _get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(qids),
                    "props": "labels|descriptions|claims|sitelinks",
                    "languages": "en|zh",
                    "format": "json",
                },
            )
            if getattr(wd_ent, "status_code", 0) == 200:
                entities = wd_ent.json().get("entities") or {}
                linked_qids: list[str] = []
                for ent in entities.values():
                    claims = ent.get("claims") or {}
                    for prop in ("P166", "P108", "P463"):
                        for st in (claims.get(prop) or [])[:12]:
                            val = (((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {})
                            if isinstance(val, dict) and str(val.get("id") or "").startswith("Q"):
                                lq = str(val["id"])
                                if lq not in linked_qids:
                                    linked_qids.append(lq)
                label_map: dict[str, str] = {}
                if linked_qids:
                    wd_lbl = _get(
                        "https://www.wikidata.org/w/api.php",
                        params={
                            "action": "wbgetentities",
                            "ids": "|".join(linked_qids[:40]),
                            "props": "labels",
                            "languages": "en|zh",
                            "format": "json",
                        },
                    )
                    if getattr(wd_lbl, "status_code", 0) == 200:
                        for lqid, lent in (wd_lbl.json().get("entities") or {}).items():
                            lbls = lent.get("labels") or {}
                            lbl = (lbls.get("en") or lbls.get("zh") or {}).get("value")
                            if lbl:
                                label_map[lqid] = str(lbl)

                for qid in qids:
                    ent = entities.get(qid) or {}
                    lbls = ent.get("labels") or {}
                    descs = ent.get("descriptions") or {}
                    ename = (lbls.get("en") or lbls.get("zh") or {}).get("value") or author_name
                    edesc = (descs.get("en") or descs.get("zh") or {}).get("value") or ""
                    claims = ent.get("claims") or {}

                    employers: list[str] = []
                    for st in (claims.get("P108") or [])[:8]:
                        lq = str((((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}).get("id") or "")
                        if lq in label_map:
                            employers.append(label_map[lq])

                    award_lines: list[str] = []
                    for prop in ("P166", "P463"):
                        for st in (claims.get(prop) or [])[:12]:
                            lq = str((((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}).get("id") or "")
                            if lq not in label_map:
                                continue
                            yr = _extract_wikidata_year(st)
                            ref_u = _extract_wikidata_ref_url(st)
                            yr_clause = f" (awarded/elected {yr})" if yr else ""
                            award_lines.append(f"{ename} received/holds {label_map[lq]}{yr_clause}.")
                            if ref_u and ref_u not in seen_urls:
                                seen_urls.add(ref_u)
                                sources.append(
                                    {
                                        "provider": "wikidata_reference_url",
                                        "source_url": ref_u,
                                        "title": f"{ename} - {label_map[lq]}",
                                        "text": f"{ename} ({edesc}; institutions: {', '.join(employers) or 'unspecified'}): {ename} received/holds {label_map[lq]}{yr_clause}. Reference URL: {ref_u}",
                                    }
                                )

                    if award_lines or employers:
                        wd_url = f"https://www.wikidata.org/wiki/{qid}"
                        if wd_url not in seen_urls:
                            seen_urls.add(wd_url)
                            sources.append(
                                {
                                    "provider": "wikidata_entity",
                                    "source_url": wd_url,
                                    "title": f"Wikidata {qid}: {ename}",
                                    "text": (
                                        f"Wikidata record {qid} for {ename} ({edesc}). "
                                        f"Affiliations/Employers: {', '.join(employers) or 'none listed'}. "
                                        + " ".join(award_lines)
                                    )[:4500],
                                }
                            )

                    sitelinks = ent.get("sitelinks") or {}
                    for wiki_key, wiki_host in (("enwiki", "en.wikipedia.org"), ("zhwiki", "zh.wikipedia.org")):
                        wtitle = (sitelinks.get(wiki_key) or {}).get("title")
                        if not wtitle:
                            continue
                        w_url = f"https://{wiki_host}/wiki/{quote(str(wtitle).replace(' ', '_'))}"
                        if w_url in seen_urls:
                            continue
                        w_resp = _get(
                            f"https://{wiki_host}/w/api.php",
                            params={
                                "action": "query",
                                "prop": "extracts",
                                "explaintext": 1,
                                "titles": str(wtitle),
                                "format": "json",
                            },
                        )
                        if getattr(w_resp, "status_code", 0) == 200:
                            pages_obj = (w_resp.json().get("query") or {}).get("pages") or {}
                            for pobj in pages_obj.values():
                                raw_ext = str(pobj.get("extract") or "").strip()
                                if len(raw_ext) >= 40:
                                    paras = [
                                        re.sub(r"\s+", " ", p).strip()
                                        for p in re.split(r"\n{2,}", raw_ext)
                                        if p.strip()
                                    ]
                                    lead_chunks: list[str] = []
                                    honor_chunks: list[str] = []
                                    lead_len = 0
                                    honor_pat = re.compile(
                                        r"(?i)\b(fellow|award|honor|honour|prize|academ|member|medal|distinction)\b|院士|会士|奖|荣誉"
                                    )
                                    for para in paras:
                                        if lead_len < 2400:
                                            lead_chunks.append(para)
                                            lead_len += len(para)
                                        elif honor_pat.search(para):
                                            honor_chunks.append(para)
                                    combined_ext = " ".join(lead_chunks)
                                    if honor_chunks:
                                        combined_ext = (combined_ext + " ... " + " ".join(honor_chunks))[:6000]
                                    else:
                                        combined_ext = combined_ext[:5000]
                                    seen_urls.add(w_url)
                                    sources.append(
                                        {
                                            "provider": "wikipedia_extract",
                                            "source_url": w_url,
                                            "title": f"Wikipedia: {wtitle}",
                                            "text": combined_ext,
                                        }
                                    )
    except Exception:
        pass

    # Tier B2: Semantic Scholar official author homepage + OpenAlex ORCID public distinctions
    oa_author_profiles: list[dict[str, str]] = []
    discovered_orcids: list[str] = []
    aff_low = affiliation_hint.strip().lower()
    try:
        oa_params: dict[str, Any] = {"search": author_name.strip(), "per-page": 5}
        oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
        if oa_key:
            oa_params["api_key"] = oa_key
        oa_resp = _get("https://api.openalex.org/authors", params=oa_params)
        if getattr(oa_resp, "status_code", 0) == 200:
            oa_items = list(oa_resp.json().get("results") or [])
            if aff_low:
                oa_items.sort(
                    key=lambda a: 0
                    if any(
                        aff_low in str((af.get("institution") or {}).get("display_name") or "").lower()
                        for af in (a.get("affiliations") or [])
                        if isinstance(af, dict)
                    )
                    else 1
                )
            for aitem in oa_items[:2]:
                aid = str(aitem.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
                aname = str(aitem.get("display_name") or "")
                raw_orcid = str(aitem.get("orcid") or "").strip()
                if raw_orcid:
                    clean_orcid = raw_orcid.rstrip("/").rsplit("/", 1)[-1]
                    if re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[0-9X]", clean_orcid) and clean_orcid not in discovered_orcids:
                        discovered_orcids.append(clean_orcid)
                insts = [
                    str((aff.get("institution") or {}).get("display_name") or "")
                    for aff in (aitem.get("affiliations") or [])[:6]
                    if isinstance(aff, dict) and (aff.get("institution") or {}).get("display_name")
                ]
                oa_u = f"https://api.openalex.org/authors/{aid}"
                if aid and insts:
                    oa_author_profiles.append(
                        {
                            "provider": "openalex_author_profile",
                            "source_url": oa_u,
                            "title": f"OpenAlex Author {aid}: {aname}",
                            "text": (
                                f"OpenAlex author {aname} ({aid}), works_count={aitem.get('works_count')}, "
                                f"cited_by_count={aitem.get('cited_by_count')}, known institutions: {', '.join(insts)}."
                            ),
                        }
                    )
    except Exception:
        pass

    # Query keyless ORCID Public API v3.0 for formal distinctions/awards when an ORCID is available
    for orcid_id in discovered_orcids[:2]:
        try:
            orc_u = f"https://pub.orcid.org/v3.0/{orcid_id}/distinctions"
            orc_resp = _get(orc_u, headers={"Accept": "application/json"})
            if getattr(orc_resp, "status_code", 0) == 200:
                orc_json = orc_resp.json()
                dist_lines: list[str] = []
                for ag in (orc_json.get("affiliation-group") or [])[:12]:
                    for summ_wrap in (ag.get("summaries") or [])[:4]:
                        ds = (summ_wrap or {}).get("distinction-summary") or {}
                        role_title = str(ds.get("role-title") or "").strip()
                        org_name = str(((ds.get("organization") or {}).get("name")) or "").strip()
                        yr_val = str((((ds.get("start-date") or {}).get("year") or {}).get("value")) or "").strip()
                        if role_title:
                            yr_part = f" ({yr_val})" if yr_val else ""
                            org_part = f" — {org_name}" if org_name else ""
                            dist_lines.append(f"{author_name.strip()}: {role_title}{org_part}{yr_part}.")
                pub_orc_url = f"https://orcid.org/{orcid_id}"
                if dist_lines and pub_orc_url not in seen_urls:
                    seen_urls.add(pub_orc_url)
                    sources.append(
                        {
                            "provider": "orcid_distinctions",
                            "source_url": pub_orc_url,
                            "title": f"ORCID {orcid_id} Distinctions: {author_name.strip()}",
                            "text": (" ".join(dist_lines))[:4500],
                        }
                    )
        except Exception:
            pass

    # Query Semantic Scholar Author Search for official academic homepage biography
    try:
        s2_hdrs: dict[str, str] = {}
        s2_key = os.environ.get("S2_API_KEY", "").strip()
        if s2_key:
            s2_hdrs["x-api-key"] = s2_key
        s2_resp = _get(
            "https://api.semanticscholar.org/graph/v1/author/search",
            params={
                "query": author_name.strip(),
                "fields": "name,affiliations,homepage,paperCount,citationCount",
                "limit": 4,
            },
            headers=s2_hdrs or None,
        )
        if getattr(s2_resp, "status_code", 0) == 200:
            s2_authors = list(s2_resp.json().get("data") or [])
            if aff_low:
                s2_authors.sort(
                    key=lambda a: 0
                    if any(aff_low in str(af).lower() for af in (a.get("affiliations") or []))
                    else 1
                )
            for s2a in s2_authors[:2]:
                hp = str(s2a.get("homepage") or "").strip()
                if (
                    hp.startswith(("https://", "http://"))
                    and not hp.lower().endswith(".pdf")
                    and hp not in seen_urls
                ):
                    try:
                        hp_resp = _get(hp)
                        ctype = str(getattr(hp_resp, "headers", {}).get("content-type", "")).lower()
                        if getattr(hp_resp, "status_code", 0) == 200 and ("html" in ctype or "<html" in hp_resp.text[:400].lower()):
                            hp_text = _strip_html_to_text(hp_resp.text, max_chars=5500)
                            if len(hp_text) >= 80:
                                seen_urls.add(hp)
                                sources.append(
                                    {
                                        "provider": "author_official_homepage",
                                        "source_url": hp,
                                        "title": f"Official Homepage: {s2a.get('name') or author_name.strip()}",
                                        "text": hp_text,
                                    }
                                )
                                break
                    except Exception:
                        pass
    except Exception:
        pass

    # Fetch actual society pages located by discovery providers. Wikidata
    # reference labels and search-engine snippets are not page text.
    society_domains = ("ieee.org", "computer.org", "acm.org", "isca-speech.org", "aclweb.org", "aaai.org")
    tried = 0
    for item in list(sources):
        if tried >= 2:
            break
        try:
            url = item["source_url"]
            parts = urlsplit(url)
            if parts.scheme != "https" or not any(
                    parts.netloc.lower() == d or parts.netloc.lower().endswith("." + d)
                    for d in society_domains):
                continue
            tried += 1
            response = (http_get or httpx.get)(url, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
            if response.status_code != 200:
                continue
            page = _strip_html_to_text(response.text, max_chars=250000)
            pos = page.casefold().find(author_name.casefold())
            if pos >= 0:
                sources.insert(0, {"provider": "society_directory", "source_url": url,
                                   "title": "Primary directory", "text": page[max(0,pos-700):pos+700]})
        except (ValueError, KeyError, AttributeError, httpx.HTTPError, OSError):
            continue

    # Append OpenAlex author profile ONLY as disambiguation context when at least one honor-capable source exists
    if sources and oa_author_profiles:
        for prof in oa_author_profiles:
            if prof["source_url"] not in seen_urls:
                seen_urls.add(prof["source_url"])
                sources.append(prof)

    return sources[:8]


def _openalex_work_to_paper_dict(
    row: dict[str, Any],
    *,
    scholar_author_ids: set[str] | None = None,
    scholar_affiliation: str = "",
) -> dict[str, Any]:
    """Convert a raw OpenAlex Work JSON object into Layer-B `paper_dict` schema without touching `backend/`."""
    oa = row.get("best_oa_location") or {}
    wid = str(row.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
    urls: list[str] = []
    for loc in [oa, *(row.get("locations") or [])]:
        if not isinstance(loc, dict):
            continue
        u = resolve_authorized_open_pdf_url(loc.get("pdf_url") or loc.get("landing_page_url"))
        if u and u not in urls:
            urls.append(u)
    raw_url = oa.get("pdf_url") if isinstance(oa, dict) else None
    authorships = [a for a in (row.get("authorships") or []) if isinstance(a, dict)]
    primary = row.get("primary_location") if isinstance(row.get("primary_location"), dict) else {}
    venue = (primary.get("source") or (oa.get("source") if isinstance(oa, dict) else None) or {})
    result: dict[str, Any] = {
        "id": wid,
        "doi": row.get("doi"),
        "title": str(row.get("title") or ""),
        "year": row.get("publication_year"),
        "publication_date": row.get("publication_date"),
        "authors": [str((a.get("author") or {}).get("display_name") or "") for a in authorships],
        "cited_by_count": int(row.get("cited_by_count") or 0),
        "pdf_url": urls[0] if urls else raw_url,
        "source": str(row.get("id") or ""),
        # Literature-type signals: the work type and the venue name, as OpenAlex records them.
        "work_type": row.get("type"),
        "source_name": venue.get("display_name") if isinstance(venue, dict) else None,
    }
    if len(urls) > 1:
        result["alternate_pdf_urls"] = urls[1:]

    for probe in [
        (row.get("ids") or {}).get("arxiv"),
        *[loc.get(k) for loc in (row.get("locations") or []) if isinstance(loc, dict) for k in ("landing_page_url", "pdf_url")],
    ]:
        if probe:
            m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", str(probe), re.IGNORECASE)
            if m:
                result["arxiv_id"] = m.group(1)
                break

    if scholar_author_ids:
        matches = [
            a
            for a in authorships
            if str((a.get("author") or {}).get("id") or "").rstrip("/").rsplit("/", 1)[-1] in scholar_author_ids
        ]
        affs = sorted(
            {
                str(s).strip()
                for a in matches
                for s in [
                    *(a.get("raw_affiliation_strings") or []),
                    *[(i.get("display_name") or "") for i in (a.get("institutions") or []) if isinstance(i, dict)],
                ]
                if str(s).strip()
            }
        )
        aff_low = scholar_affiliation.casefold().strip()
        result["identity"] = {
            "author_id_match": bool(matches),
            "affiliations": affs,
            "affiliation_match": bool(aff_low and any(aff_low in s.casefold() for s in affs)),
        }
    return result


def fetch_openalex_author_works(
    author_ids: str | Sequence[str],
    *,
    scholar_affiliation: str = "",
    institution_ids: Sequence[str] = (),
    limit: int = 50,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch top-cited OpenAlex works for arbitrary `A...` author ID(s) (combining institution-scoped & career works)."""
    aids = [author_ids] if isinstance(author_ids, str) else [a for a in author_ids if a]
    aids = [a.strip() for a in aids if a and a.strip()]
    if not aids:
        return {"status": "missing", "works": [], "index_total": 0}
    aid_set = set(aids)
    iids = [i.strip() for i in institution_ids if i and i.strip().startswith("I")]
    cache_key = "_".join(sorted(aids)) + ("_" + "_".join(sorted(iids)) if iids else "") + f"_{limit}"
    cdir = cache_dir / "openalex_scholars"
    cfile = cdir / f"author_works_v3_{cache_key}.json"
    if cfile.is_file():
        try:
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("works"), list):
                return cached
        except Exception:
            pass

    if not allow_network or is_offline_enforced():
        return {"status": "not_cached", "works": [], "index_total": 0}

    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()

    def _query_works(flt: str, per_page: int) -> tuple[int, list[dict[str, Any]]]:
        params: dict[str, Any] = {
            "filter": flt,
            "sort": "cited_by_count:desc",
            "per-page": min(100, max(1, per_page)),
        }
        if oa_key:
            params["api_key"] = oa_key
        if http_get is not None:
            resp = http_get("https://api.openalex.org/works", params=params, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        else:
            resp = httpx.get("https://api.openalex.org/works", params=params, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        if getattr(resp, "status_code", 0) != 200:
            return 0, []
        d = resp.json()
        return int((d.get("meta") or {}).get("count") or 0), list(d.get("results") or [])

    try:
        inst_raw_items: list[dict[str, Any]] = []
        career_raw_items: list[dict[str, Any]] = []
        total = 0
        # If institution IDs are known (or discoverable from affiliation), fetch institution-affiliated works first so common-name merged buckets never evict target institution papers
        eff_iids = list(iids)
        if not eff_iids and scholar_affiliation.strip():
            i_params: dict[str, Any] = {"search": scholar_affiliation.strip(), "per-page": 1}
            if oa_key:
                i_params["api_key"] = oa_key
            try:
                ir = (
                    http_get("https://api.openalex.org/institutions", params=i_params, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
                    if http_get is not None
                    else httpx.get("https://api.openalex.org/institutions", params=i_params, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
                )
                if getattr(ir, "status_code", 0) == 200:
                    for inst in (ir.json().get("results") or [])[:1]:
                        cand_iid = str(inst.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
                        if cand_iid.startswith("I"):
                            eff_iids.append(cand_iid)
            except Exception:
                pass
        if eff_iids:
            inst_tot, inst_rows = _query_works(
                f"author.id:{'|'.join(aids)},institutions.id:{'|'.join(eff_iids)}",
                min(60, max(limit, 40)),
            )
            total = max(total, inst_tot)
            inst_raw_items.extend(inst_rows)
        career_tot, career_rows = _query_works("author.id:" + "|".join(aids), min(60, max(limit, 40)))
        total = max(total, career_tot)
        career_raw_items.extend(career_rows)
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}", "works": [], "index_total": 0}

    seen_ids: set[str] = set()
    inst_works: list[dict[str, Any]] = []
    for raw in inst_raw_items:
        if not isinstance(raw, dict) or not raw.get("id"):
            continue
        p = _openalex_work_to_paper_dict(raw, scholar_author_ids=aid_set, scholar_affiliation=scholar_affiliation)
        if p["id"] in seen_ids:
            continue
        seen_ids.add(p["id"])
        inst_works.append(p)
    inst_works.sort(key=lambda w: (-int(w.get("cited_by_count") or 0), str(w.get("id") or "")))

    career_only_works: list[dict[str, Any]] = []
    for raw in career_raw_items:
        if not isinstance(raw, dict) or not raw.get("id"):
            continue
        p = _openalex_work_to_paper_dict(raw, scholar_author_ids=aid_set, scholar_affiliation=scholar_affiliation)
        if p["id"] in seen_ids:
            continue
        seen_ids.add(p["id"])
        career_only_works.append(p)
    career_only_works.sort(key=lambda w: (-int(w.get("cited_by_count") or 0), str(w.get("id") or "")))

    # Guarantee target-institution works are never evicted by high-citation homonyms in `career_only_works`,
    # while still keeping top prior-career works (e.g. PhD/postdoc classics before joining current institution).
    if inst_works:
        kept_inst = inst_works[: max(limit, min(len(inst_works), 40))]
        career_quota = max(15, limit - len(kept_inst))
        works_out = [*kept_inst, *career_only_works[:career_quota]]
    else:
        works_out = career_only_works[:limit]
    works_out.sort(key=lambda w: (-int(w.get("cited_by_count") or 0), str(w.get("id") or "")))

    payload = {"status": "ok", "source": "openalex_direct", "index_total": total or len(works_out), "works": works_out}
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cfile.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return payload


def fetch_openalex_citing_works(
    target_work_id: str,
    *,
    target_doi: str | None = None,
    target_arxiv_id: str | None = None,
    limit: int = 100,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch OpenAlex citing works (+ optional Semantic Scholar contexts/intents) for any `W...` work."""
    cdir = cache_dir / "openalex_scholars"
    cfile = cdir / f"citing_{target_work_id}_{limit}.json"
    legacy_cached: dict[str, Any] | None = None
    if cfile.is_file():
        try:
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("citing"), list):
                rows = cached["citing"]
                has_lit_meta = not rows or all(
                    isinstance(r, dict) and "work_type" in r and "source_name" in r for r in rows
                )
                if has_lit_meta or not allow_network or is_offline_enforced():
                    return cached
                legacy_cached = cached
        except Exception:
            pass

    if not allow_network or is_offline_enforced():
        return {"status": "not_cached", "citing": [], "index_total": 0}

    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()

    def _get(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
        hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
        if http_get is not None:
            return http_get(url, params=params, timeout=timeout_seconds, headers=hdrs)
        return httpx.get(url, params=params, timeout=timeout_seconds, headers=hdrs)

    params: dict[str, Any] = {
        "filter": f"cites:{target_work_id}",
        "sort": "cited_by_count:desc",
        "per-page": min(100, max(1, limit)),
    }
    if oa_key:
        params["api_key"] = oa_key
    try:
        resp = _get("https://api.openalex.org/works", params=params)
        if getattr(resp, "status_code", 0) != 200:
            if legacy_cached is not None:
                return legacy_cached
            return {"status": "unavailable", "error": f"HTTP {getattr(resp, 'status_code', 'err')}", "citing": [], "index_total": 0}
        data = resp.json()
    except Exception as exc:
        if legacy_cached is not None:
            return legacy_cached
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}", "citing": [], "index_total": 0}

    total = int((data.get("meta") or {}).get("count") or 0)
    seen: set[str] = set()
    citing_rows: list[dict[str, Any]] = []
    for raw in data.get("results") or []:
        if not isinstance(raw, dict) or not raw.get("id"):
            continue
        p = _openalex_work_to_paper_dict(raw)
        if p["id"] in seen:
            continue
        seen.add(p["id"])
        citing_rows.append(p)
        if len(citing_rows) >= limit:
            break

    # Enrich with Semantic Scholar contexts/intents when S2_API_KEY is available
    s2_key = os.environ.get("S2_API_KEY", "").strip()
    if s2_key and citing_rows:
        eff_doi = normalize_doi(target_doi)
        eff_arx = target_arxiv_id
        if not eff_doi and not eff_arx:
            try:
                s_params = {"api_key": oa_key} if oa_key else None
                s_resp = _get(f"https://api.openalex.org/works/{target_work_id}", params=s_params)
                if getattr(s_resp, "status_code", 0) == 200:
                    sp = _openalex_work_to_paper_dict(s_resp.json())
                    eff_doi = normalize_doi(sp.get("doi"))
                    eff_arx = sp.get("arxiv_id")
            except Exception:
                pass
        s2_ids: list[str] = []
        if eff_doi:
            s2_ids.append("DOI:" + quote(eff_doi, safe="/"))
        if eff_arx:
            s2_ids.append("ARXIV:" + str(eff_arx).strip())
        for s2_pid in s2_ids:
            try:
                s2_resp = _get(
                    f"https://api.semanticscholar.org/graph/v1/paper/{s2_pid}/citations",
                    params={"limit": 500, "fields": "externalIds,title,contexts,intents,isInfluential"},
                    headers={"x-api-key": s2_key},
                )
                if getattr(s2_resp, "status_code", 0) != 200:
                    continue
                hints_by_key: dict[str, dict[str, Any]] = {}
                for entry in s2_resp.json().get("data") or []:
                    cp = entry.get("citingPaper") or {}
                    ext = cp.get("externalIds") or {}
                    hint = {
                        "contexts": [str(t).strip()[:600] for t in (entry.get("contexts") or []) if isinstance(t, str) and str(t).strip()][:5],
                        "intents": [str(i) for i in (entry.get("intents") or []) if i],
                        "isInfluential": bool(entry.get("isInfluential")),
                    }
                    c_doi = normalize_doi(ext.get("DOI"))
                    if c_doi:
                        hints_by_key[f"doi:{c_doi}"] = hint
                    c_arx = str(ext.get("ArXiv") or "").strip().lower()
                    if c_arx:
                        hints_by_key[f"arxiv:{c_arx}"] = hint
                for crow in citing_rows:
                    probe_keys = []
                    r_doi = normalize_doi(crow.get("doi"))
                    if r_doi:
                        probe_keys.append(f"doi:{r_doi}")
                        if r_doi.startswith("10.48550/arxiv."):
                            probe_keys.append("arxiv:" + r_doi.removeprefix("10.48550/arxiv."))
                    if crow.get("arxiv_id"):
                        probe_keys.append("arxiv:" + str(crow["arxiv_id"]).lower())
                    matched_h = next((hints_by_key[k] for k in probe_keys if k in hints_by_key), None)
                    if matched_h:
                        if matched_h["contexts"]:
                            crow["s2_contexts"] = matched_h["contexts"]
                        if matched_h["intents"]:
                            crow["s2_intents"] = matched_h["intents"]
                        if matched_h["isInfluential"]:
                            crow["s2_is_influential"] = True
                break
            except Exception:
                continue

    payload = {"status": "ok", "source": "openalex_direct", "index_total": total or len(citing_rows), "citing": citing_rows}
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cfile.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return payload


def fetch_openalex_scholar_candidates_and_works(
    search_name: str,
    *,
    affiliation_hint: str = "",
    orcid: str | None = None,
    explicit_author_id: str | None = None,
    max_authors: int = 35,
    works_per_author: int = 35,
    fetch_works_for_ids: Sequence[str] | None = None,
    allow_network: bool = True,
    cache_dir: Path = CACHE,
    timeout_seconds: float = 20.0,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch OpenAlex candidate author profiles (+ works for selected `fetch_works_for_ids` or top candidates)."""
    f_tag = ",".join(sorted(fetch_works_for_ids)) if fetch_works_for_ids is not None else "auto"
    key_raw = f"v7|{search_name.strip().lower()}|{affiliation_hint.strip().lower()}|{orcid or ''}|{explicit_author_id or ''}|{max_authors}|{f_tag}"
    ckey = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
    cdir = cache_dir / "openalex_scholars"
    cfile = cdir / f"compiler_bundle_{ckey}.json"
    if cfile.is_file():
        try:
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("authors"):
                return cached
        except Exception:
            pass

    if not allow_network or is_offline_enforced():
        return {"authors": [], "works_by_author": {}, "institution_ids": []}

    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()

    def _get(url: str, params: dict[str, Any] | None = None) -> Any:
        p = dict(params or {})
        if oa_key:
            p["api_key"] = oa_key
        if http_get is not None:
            return http_get(url, params=p or None, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})
        return httpx.get(url, params=p or None, timeout=timeout_seconds, headers={"User-Agent": USER_AGENT})

    raw_authors: list[dict[str, Any]] = []
    pinned_aids: set[str] = set()
    inst_ids: list[str] = []
    if explicit_author_id and re.fullmatch(r"A\d+", explicit_author_id.strip()):
        resp = _get(f"https://api.openalex.org/authors/{explicit_author_id.strip()}")
        if getattr(resp, "status_code", 0) == 200:
            a_obj = resp.json()
            raw_authors.append(a_obj)
            pinned_aids.add(explicit_author_id.strip())
    if orcid and orcid.strip():
        clean_orcid = orcid.strip().removeprefix("https://orcid.org/")
        resp = _get("https://api.openalex.org/authors", {"filter": f"orcid:{clean_orcid}", "per-page": 5})
        if getattr(resp, "status_code", 0) == 200:
            for a_obj in resp.json().get("results") or []:
                raw_authors.append(a_obj)
                aid_p = str((a_obj or {}).get("id") or "").rstrip("/").rsplit("/", 1)[-1]
                if aid_p.startswith("A"):
                    pinned_aids.add(aid_p)

    if affiliation_hint.strip():
        try:
            inst_resp = _get("https://api.openalex.org/institutions", {"search": affiliation_hint.strip(), "per-page": 2})
            if getattr(inst_resp, "status_code", 0) == 200:
                for inst in (inst_resp.json().get("results") or [])[:1]:
                    iid = str(inst.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
                    if iid.startswith("I") and iid not in inst_ids:
                        inst_ids.append(iid)
                        # Sort by cited_by_count:desc across larger prefix so split common-name profiles are never truncated by substring matches
                        for flt_key, pp in ((f"affiliations.institution.id:{iid}", 50), (f"last_known_institutions.id:{iid}", 25)):
                            af_resp = _get(
                                "https://api.openalex.org/authors",
                                {
                                    "search": search_name.strip(),
                                    "filter": flt_key,
                                    "sort": "cited_by_count:desc",
                                    "per-page": pp,
                                },
                            )
                            if getattr(af_resp, "status_code", 0) == 200:
                                raw_authors.extend(af_resp.json().get("results") or [])
        except Exception:
            pass

    if len(raw_authors) < 6:
        gen_resp = _get(
            "https://api.openalex.org/authors",
            {"search": search_name.strip(), "sort": "cited_by_count:desc", "per-page": 15},
        )
        if getattr(gen_resp, "status_code", 0) == 200:
            raw_authors.extend(gen_resp.json().get("results") or [])

    # Token-level Latin name guard on `display_name`: fold diacritics ("Lü" -> "lu"), preserve hyphens ("zi-rui" != "rui"),
    # and reject substring/corrupted-alias collisions ("Zirui Wang", "Wei Wang", "Luonan Chen", "Kaiyu Liu").
    def _fold_latin_tokens(raw_name: str) -> list[str]:
        decomposed = "".join(
            ch for ch in unicodedata.normalize("NFKD", raw_name) if not unicodedata.combining(ch)
        ).lower()
        return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", decomposed)

    has_cjk_query = bool(re.search(r"[\u4e00-\u9fff]", search_name))
    req_latin_list = (
        _fold_latin_tokens(search_name)
        if (not has_cjk_query and re.search(r"[A-Za-z]", search_name))
        else []
    )
    req_latin_set = set(req_latin_list)

    def _name_tokens_match(a_dict: dict[str, Any], aid_val: str) -> bool:
        if not req_latin_set or aid_val in pinned_aids:
            return True
        ctoks = _fold_latin_tokens(str(a_dict.get("display_name") or ""))
        cset = set(ctoks)
        if not req_latin_set.issubset(cset):
            return False
        extra = [t for t in ctoks if t not in req_latin_set]
        # Allow exact token match (in any order, e.g. "Chen, Lü" == "Lu Chen") or at most one 1-char middle initial
        return len(extra) == 0 or (len(extra) == 1 and len(extra[0]) == 1)

    authors_out: list[dict[str, Any]] = []
    seen_aids: set[str] = set()
    for a in raw_authors:
        if not isinstance(a, dict):
            continue
        aid = str(a.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
        if not aid.startswith("A") or aid in seen_aids:
            continue
        if not _name_tokens_match(a, aid):
            continue
        seen_aids.add(aid)
        affs_formatted: list[dict[str, Any]] = []
        hint_low = affiliation_hint.strip().lower()
        raw_aff_list = [af for af in (a.get("affiliations") or []) if isinstance(af, dict)]
        raw_aff_list.sort(
            key=lambda af: (
                0 if (hint_low and hint_low in str((af.get("institution") or {}).get("display_name") or "").lower()) else 1,
                -max([int(y) for y in (af.get("years") or []) if isinstance(y, int)] or [0]),
            )
        )
        for aff in raw_aff_list[:10]:
            if not isinstance(aff, dict):
                continue
            inst_name = str((aff.get("institution") or {}).get("display_name") or "").strip()
            yrs = sorted([int(y) for y in (aff.get("years") or []) if isinstance(y, int)])
            if inst_name:
                affs_formatted.append(
                    {
                        "institution": inst_name,
                        "year_from": yrs[0] if yrs else None,
                        "year_to": yrs[-1] if yrs else None,
                    }
                )
        topics = [
            str(t.get("display_name") or "").strip()
            for t in (a.get("topics") or a.get("x_concepts") or [])[:8]
            if isinstance(t, dict) and str(t.get("display_name") or "").strip()
        ]
        authors_out.append(
            {
                "author_id": aid,
                "display_name": str(a.get("display_name") or ""),
                "display_name_alternatives": list(a.get("display_name_alternatives") or [])[:8],
                "orcid": a.get("orcid"),
                "works_count": int(a.get("works_count") or 0),
                "cited_by_count": int(a.get("cited_by_count") or 0),
                "affiliations": affs_formatted,
                "topics": topics,
            }
        )
        if len(authors_out) >= max_authors:
            break

    # Attach sample institution-anchored publications per candidate author in 1 batch query so split profiles vs same-university medical/engineering homonyms are distinguishable
    if inst_ids and authors_out:
        try:
            menu_aids = [a["author_id"] for a in authors_out[:30]]
            sample_resp = _get(
                "https://api.openalex.org/works",
                {
                    "filter": f"author.id:{'|'.join(menu_aids)},institutions.id:{'|'.join(inst_ids)}",
                    "sort": "cited_by_count:desc",
                    "per-page": 80,
                    "select": "id,title,publication_year,cited_by_count,authorships",
                },
            )
            if getattr(sample_resp, "status_code", 0) == 200:
                samples_by_aid: dict[str, list[str]] = {}
                menu_aid_set = set(menu_aids)
                for witem in sample_resp.json().get("results") or []:
                    wtitle = str(witem.get("title") or "").strip()
                    wyr = witem.get("publication_year")
                    wcited = int(witem.get("cited_by_count") or 0)
                    for auth in witem.get("authorships") or []:
                        if not isinstance(auth, dict):
                            continue
                        caid = str((auth.get("author") or {}).get("id") or "").rstrip("/").rsplit("/", 1)[-1]
                        if caid in menu_aid_set and len(samples_by_aid.get(caid, [])) < 3:
                            raw_dept = next(
                                (str(s).strip()[:70] for s in (auth.get("raw_affiliation_strings") or []) if isinstance(s, str) and str(s).strip()),
                                "",
                            )
                            dept_sfx = f" [{raw_dept}]" if raw_dept else ""
                            samples_by_aid.setdefault(caid, []).append(f"{wtitle[:75]} ({wyr}, cited={wcited}){dept_sfx}")
                for prof in authors_out:
                    prof["sample_inst_works"] = samples_by_aid.get(prof["author_id"], [])
                # Prioritize candidate profiles that actually authored top-cited works AT the target institution
                authors_out.sort(
                    key=lambda p: (
                        0 if p["author_id"] in pinned_aids else (1 if p.get("sample_inst_works") else 2),
                        -int(p.get("cited_by_count") or 0),
                    )
                )
        except Exception:
            pass

    works_by_author: dict[str, list[dict[str, Any]]] = {}
    if fetch_works_for_ids is not None:
        target_aids = [aid for aid in fetch_works_for_ids if aid in seen_aids]
    else:
        target_aids = [prof["author_id"] for prof in authors_out[:3]]
    for aid in target_aids:
        w_res = fetch_openalex_author_works(
            aid,
            scholar_affiliation=affiliation_hint,
            institution_ids=inst_ids,
            limit=works_per_author,
            allow_network=True,
            cache_dir=cache_dir,
            timeout_seconds=timeout_seconds,
            http_get=http_get,
        )
        works_by_author[aid] = list(w_res.get("works") or [])

    bundle = {"authors": authors_out, "works_by_author": works_by_author, "institution_ids": inst_ids}
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cfile.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    return bundle


def fetch_bibliographic_open_urls(title: str, year: int | None, *, allow_network: bool = False,
                                  http_get: Callable[..., Any] | None = None):
    """Resolve missing proceedings links via exact title. PDF identity checks still apply."""
    if not allow_network or is_offline_enforced() or len(title.strip()) < 12:
        return [], None, "blocked_or_short_title"
    def compact(s: str) -> str:
        return "".join(c for c in s.casefold() if c.isalnum())

    try:
        resp = _paced_get(
            "https://dblp.org/search/publ/api",
            params={"q": title[:220], "format": "json", "h": 6},
            headers={"User-Agent": USER_AGENT},
            timeout=12,
            http_get=http_get,
        )
        status = getattr(resp, "status_code", 0)
        if status != 200:
            # DBLP answers automated traffic with a bot challenge page (202). It is reported, never retried or bypassed.
            reason = {202: "challenge_page", 403: "challenge_page", 429: "rate_limited", 503: "rate_limited"}.get(status, "bibliographic_query_failed")
            return [], status, reason
        try:
            payload = resp.json()
        except ValueError:
            return [], 200, "challenge_page"
        hits = payload["result"]["hits"].get("hit", [])
        seen = {}
        for hit in hits[:6]:
            info = hit["info"]
            if compact(str(info["title"])) != compact(title):
                continue
            if year and info.get("year") and abs(int(info["year"]) - year) > 1:
                continue
            urls = info.get("ee") or []
            for url in (urls if isinstance(urls, list) else [urls]):
                if isinstance(url, str) and (u := resolve_authorized_open_pdf_url(url)):
                    seen[u] = (u, infer_stage_from_url(u), "bibliographic_title_match")
            for u, stage, note in map_doi_to_authorized_open_urls(info.get("doi")):
                seen[u] = (u, stage, note)
        return list(seen.values())[:3], 200, f"authorized_matches={len(seen)}"
    except Exception as exc:
        return [], None, type(exc).__name__


def _compact_title(s: str) -> str:
    return "".join(c for c in s.casefold() if c.isalnum())


def fetch_unpaywall_open_pdf_by_doi(
    raw_doi: str,
    *,
    allow_network: bool = False,
    http_get: Callable[..., Any] | None = None,
) -> tuple[list[tuple[str, Literal["published", "preprint", "unknown"], str]], int | None, str]:
    """Query Unpaywall (legal green/gold OA by DOI) and resolve authorized repository PDF URLs."""
    doi = normalize_doi(raw_doi)
    if not allow_network or is_offline_enforced() or not doi:
        return [], None, "blocked_or_empty_doi"
    email = (
        os.getenv("UNPAYWALL_EMAIL")
        or os.getenv("OPENALEX_EMAIL")
        or "scholar-citation-audit@example.org"
    )
    try:
        resp = _paced_get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": email},
            headers={"User-Agent": USER_AGENT},
            timeout=12,
            http_get=http_get,
        )
        status = getattr(resp, "status_code", 0)
        if status != 200:
            return [], status, f"unpaywall_http_{status}"
        payload = resp.json()
        locs: list[dict[str, Any]] = []
        best = payload.get("best_oa_location")
        if isinstance(best, dict):
            locs.append(best)
        for loc in payload.get("oa_locations") or []:
            if isinstance(loc, dict):
                locs.append(loc)
        seen: dict[str, tuple[str, Literal["published", "preprint", "unknown"], str]] = {}
        for loc in locs:
            for key in ("url_for_pdf", "url"):
                raw_u = loc.get(key)
                if not isinstance(raw_u, str) or not raw_u.strip():
                    continue
                if key == "url" and "zenodo.org/record" in raw_u:
                    m_z = re.search(r"zenodo\.org/records?/(\d+)", raw_u)
                    if m_z:
                        try:
                            zresp = _paced_get(
                                f"https://zenodo.org/api/records/{m_z.group(1)}",
                                headers={"User-Agent": USER_AGENT},
                                timeout=10,
                                http_get=http_get,
                            )
                            if getattr(zresp, "status_code", 0) == 200:
                                for fobj in (zresp.json().get("files") or []):
                                    fname = str(fobj.get("key") or "")
                                    flink = (fobj.get("links") or {}).get("self")
                                    if fname.lower().endswith(".pdf") and isinstance(flink, str):
                                        if u := resolve_authorized_open_pdf_url(flink):
                                            seen[u] = (u, "preprint", "unpaywall_zenodo_pdf")
                        except Exception:
                            pass
                    continue
                if key == "url" and not raw_u.lower().endswith(".pdf") and "/bitstreams/" not in raw_u and "/download" not in raw_u:
                    continue
                if u := resolve_authorized_open_pdf_url(raw_u):
                    stg: Literal["published", "preprint", "unknown"] = (
                        "published"
                        if str(loc.get("version") or "").lower() == "publishedversion"
                        else infer_stage_from_url(u, default="preprint")
                    )
                    seen[u] = (u, stg, f"unpaywall:{loc.get('host_type') or 'oa'}")
        return list(seen.values())[:4], 200, f"authorized_matches={len(seen)}"
    except Exception as exc:
        return [], None, type(exc).__name__


def fetch_arxiv_open_pdf_by_title(
    title: str,
    year: int | None,
    *,
    allow_network: bool = False,
    http_get: Callable[..., Any] | None = None,
) -> tuple[list[tuple[str, Literal["published", "preprint", "unknown"], str]], int | None, str]:
    """Query arXiv Atom API by exact normalized title (strict title + year guard)."""
    clean_title = " ".join(title.split()).strip()
    if not allow_network or is_offline_enforced() or len(clean_title) < 16:
        return [], None, "blocked_or_short_title"
    target_key = _compact_title(clean_title)
    try:
        q = clean_title.replace('"', " ")[:180]
        resp = _paced_get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f'ti:"{q}"', "max_results": 4},
            headers={"User-Agent": USER_AGENT},
            timeout=12,
            http_get=http_get,
        )
        status = getattr(resp, "status_code", 0)
        if status != 200:
            return [], status, f"arxiv_http_{status}"
        xml_text = getattr(resp, "text", "") or ""
        entries = re.findall(r"<entry>(.*?)</entry>", xml_text, flags=re.DOTALL)
        seen: dict[str, tuple[str, Literal["published", "preprint", "unknown"], str]] = {}
        for entry in entries:
            m_t = re.search(r"<title>(.*?)</title>", entry, flags=re.DOTALL)
            m_id = re.search(r"<id>(https?://arxiv\.org/abs/([^<\s]+))</id>", entry)
            m_pub = re.search(r"<published>(\d{4})-", entry)
            if not m_t or not m_id:
                continue
            if _compact_title(m_t.group(1)) != target_key:
                continue
            if year and m_pub and abs(int(m_pub.group(1)) - year) > 2:
                continue
            if u := resolve_authorized_open_pdf_url(m_id.group(1)):
                seen[u] = (u, "preprint", "arxiv_title_match")
        return list(seen.values())[:2], 200, f"authorized_matches={len(seen)}"
    except Exception as exc:
        return [], None, type(exc).__name__


def fetch_openreview_open_pdf_by_title(
    title: str,
    year: int | None,
    *,
    allow_network: bool = False,
    http_get: Callable[..., Any] | None = None,
) -> tuple[list[tuple[str, Literal["published", "preprint", "unknown"], str]], int | None, str]:
    """Query OpenReview API2 by exact normalized title and return authorized PDF URL."""
    clean_title = " ".join(title.split()).strip()
    if not allow_network or is_offline_enforced() or len(clean_title) < 16:
        return [], None, "blocked_or_short_title"
    target_key = _compact_title(clean_title)
    try:
        resp = _paced_get(
            "https://api2.openreview.net/notes/search",
            params={"term": clean_title[:200], "limit": 5},
            headers={"User-Agent": USER_AGENT},
            timeout=12,
            http_get=http_get,
        )
        status = getattr(resp, "status_code", 0)
        if status != 200:
            return [], status, f"openreview_http_{status}"
        notes = (resp.json() or {}).get("notes") or []
        seen: dict[str, tuple[str, Literal["published", "preprint", "unknown"], str]] = {}
        for note in notes[:5]:
            content = note.get("content") or {}
            raw_t = content.get("title")
            ntitle = raw_t.get("value") if isinstance(raw_t, dict) else raw_t
            if not isinstance(ntitle, str) or _compact_title(ntitle) != target_key:
                continue
            nid = note.get("id")
            if not isinstance(nid, str) or not nid.strip():
                continue
            if u := resolve_authorized_open_pdf_url(f"https://openreview.net/pdf?id={nid.strip()}"):
                seen[u] = (u, "published", "openreview_title_match")
        return list(seen.values())[:2], 200, f"authorized_matches={len(seen)}"
    except Exception as exc:
        return [], None, type(exc).__name__
