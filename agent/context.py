"""Token-budget-aware Context Manager & exact delivered-material tracker (`agent/context`).

Responsibilities (T4.2):
1. Pure, deterministic context assembly (`assemble_context` & compatible `build_context`) for
   `explorer`, `l4_falsifier`, and `person_verifier` roles.
2. Serialized-JSON token budget decision with explicit safety margin (`safety_margin_tokens`):
   - Short papers fitting within the serialized token budget are delivered in full (`full_short_document`)
     — NEVER deleting valid material merely to inflate agent call counts.
   - Long papers (`structured_long_document`) receive full section outline, captions, footnote summary,
     full explicit anchor distribution across sections, unread explicit anchor IDs, anchor previews,
     bound & conflicting reference entries, supporting/limiting/counterexample sentences (batched,
     never silently dropped), open investigation gaps, latest tool results, and compressed history.
3. Exact per-version delivered-ID accounting (`ContextAssembly.delivered_sentence_ids`,
   `delivered_caption_ids`, `delivered_reference_ids`) so downstream verification (`agent/verification`)
   guarantees the model cannot cite a `sentence_id` that exists in the PDF index but was never
   actually delivered in the model's context!
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Sequence

from pydantic import Field

from .biblio import (
    ReadingFindingsState,
    TargetReferenceBinding,
    text_mentions_any_alias,
)
from .reading import (
    IndexedSentence,
    ParsedDocumentIndex,
    bind_target_references,
)
from .retrieval import (
    DEFAULT_TOKEN_ESTIMATOR,
    CalibratedTokenEstimator,
)
from .schemas import (
    Contribution,
    StrictModel,
    Work,
)


MaterialGranularity = Literal["metadata_only", "preview", "partial", "full"]


class MaterialDeliveryRecord(StrictModel):
    """Per-material delivery provenance and granularity record (F5.1 & F5.2)."""

    version_id: str
    material_id: str
    granularity: MaterialGranularity = "full"
    delivered_char_start: int = 0
    delivered_char_end: int | None = None
    total_char_length: int | None = None
    content_sha256: str | None = None
    currently_in_wire_request: bool = True


class MaterialLedger(StrictModel):
    """Per-version granular material visibility ledger (`observed` / `visible` / `preview` / `pinned`).

    Prevents faded-summary and truncated-preview citations:
    - `observed_material_ids`: ever observed (`preview` / `partial` / `full`) in this version session.
    - `visible_material_ids`: ONLY items whose **full** verbatim content is serialized in the current wire request.
    - `preview_or_partial_visible_ids`: items present in the current wire request only as `metadata_only`,
      `preview` (e.g. 240-char table preview), or `partial` slices — citing these triggers a full-read gap!
    - `pinned_material_ids`: critical supporting/limiting/counterexample materials retained across compaction.
    """

    version_id: str
    observed_material_ids: list[str] = Field(default_factory=list)
    visible_material_ids: list[str] = Field(default_factory=list)
    preview_or_partial_visible_ids: list[str] = Field(default_factory=list)
    pinned_material_ids: list[str] = Field(default_factory=list)
    delivery_records: dict[str, MaterialDeliveryRecord] = Field(default_factory=dict)

    def record_delivered(
        self,
        material_ids: Sequence[str],
        *,
        pin: bool = False,
        granularity: MaterialGranularity = "full",
        delivered_char_start: int = 0,
        delivered_char_end: int | None = None,
        total_char_length: int | None = None,
        content_sha256: str | None = None,
    ) -> None:
        for mid in material_ids:
            if not mid:
                continue
            if granularity != "metadata_only" and mid not in self.observed_material_ids:
                self.observed_material_ids.append(mid)
            if granularity == "full":
                if mid not in self.visible_material_ids:
                    self.visible_material_ids.append(mid)
                if mid in self.preview_or_partial_visible_ids:
                    self.preview_or_partial_visible_ids.remove(mid)
            else:
                if mid not in self.visible_material_ids and mid not in self.preview_or_partial_visible_ids:
                    self.preview_or_partial_visible_ids.append(mid)
            if pin and mid not in self.pinned_material_ids:
                self.pinned_material_ids.append(mid)
            prev = self.delivery_records.get(mid)
            if prev is not None and prev.granularity == "full" and granularity != "full" and mid in self.visible_material_ids:
                continue
            self.delivery_records[mid] = MaterialDeliveryRecord(
                version_id=self.version_id,
                material_id=mid,
                granularity=granularity,
                delivered_char_start=delivered_char_start,
                delivered_char_end=delivered_char_end,
                total_char_length=total_char_length,
                content_sha256=content_sha256,
                currently_in_wire_request=True,
            )

    def get_visible_granularity(self, material_id: str) -> MaterialGranularity | None:
        rec = self.delivery_records.get(material_id)
        if rec is None or not rec.currently_in_wire_request:
            return None
        return rec.granularity

    def pin(self, material_ids: Sequence[str]) -> None:
        for mid in material_ids:
            if mid and mid not in self.pinned_material_ids:
                self.pinned_material_ids.append(mid)

    def compact_visible(self, keep_recent_ids: Sequence[str] = ()) -> list[str]:
        """Evict non-pinned, non-recent items from `visible_material_ids` while keeping `observed` intact."""
        keep = set(self.pinned_material_ids) | set(keep_recent_ids)
        evicted = [mid for mid in self.visible_material_ids if mid not in keep]
        self.visible_material_ids = [mid for mid in self.visible_material_ids if mid in keep]
        for mid in evicted:
            if mid in self.delivery_records:
                self.delivery_records[mid].currently_in_wire_request = False
        return evicted

    def needs_verbatim_reload(self, material_id: str) -> bool:
        """True whenever `material_id` is NOT currently `full` verbatim in `visible_material_ids`."""
        return material_id not in set(self.visible_material_ids)

    def evicted_cited_ids(self, cited_ids: Sequence[str]) -> list[str]:
        """Return cited IDs that were observed earlier (or only previewed) and are not `full` visible."""
        obs = set(self.observed_material_ids)
        vis = set(self.visible_material_ids)
        return [mid for mid in cited_ids if mid in obs and mid not in vis]

    def sync_from_wire_payload(
        self,
        payload_for_wire: dict[str, Any],
        *,
        doc: ParsedDocumentIndex,
        layout_overlay: Any | None = None,
        visual_evidence_map: dict[str, Any] | None = None,
        pin_ids: Sequence[str] = (),
    ) -> None:
        """Verify and synchronize `visible_material_ids` strictly from the final serialized wire payload (F5.2)."""
        for rec in self.delivery_records.values():
            rec.currently_in_wire_request = False

        smap = doc.sentence_map()
        cmap = doc.caption_map()
        fmap = doc.footnote_map()
        rmap = doc.reference_map()
        tmap = (
            {t.block_id: t for t in getattr(layout_overlay, "tables", [])}
            if layout_overlay is not None
            else {}
        )
        figmap = (
            {f.block_id: f for f in getattr(layout_overlay, "figure_regions", [])}
            if layout_overlay is not None
            else {}
        )
        vmap = dict(visual_evidence_map or {})
        doc_sha = doc.content_sha256 or doc.text_sha256

        full_ids: list[str] = []
        preview_items: list[tuple[str, MaterialGranularity, int, int, str | None]] = []

        def _mark_full(mid: str, full_txt: str, sha: str | None = doc_sha) -> None:
            if not mid:
                return
            if mid not in full_ids:
                full_ids.append(mid)
            self.record_delivered(
                [mid],
                granularity="full",
                delivered_char_start=0,
                delivered_char_end=len(full_txt),
                total_char_length=len(full_txt),
                content_sha256=sha or hashlib.sha256(full_txt.encode("utf-8")).hexdigest(),
            )

        def _check_text_item(mid: str, delivered_txt: Any, expected_full: str, sha: str | None = doc_sha) -> None:
            if not isinstance(delivered_txt, str) or not delivered_txt:
                preview_items.append((mid, "metadata_only", 0, len(expected_full), sha))
                return
            if delivered_txt.startswith("[ALREADY_VISIBLE_IN_CURRENT_CONTEXT:"):
                return
            if delivered_txt == expected_full:
                _mark_full(mid, expected_full, sha)
            else:
                gran: MaterialGranularity = "preview" if len(delivered_txt) <= 240 else "partial"
                preview_items.append((mid, gran, len(delivered_txt), len(expected_full), sha))

        # 1. Inspect sentence lists in `payload_for_wire`
        for key in (
            "full_sentences",
            "supporting_sentences",
            "read_passages",
            "explicit_anchor_previews",
            "static_expanded_window_sentences",
        ):
            for entry in payload_for_wire.get(key) or []:
                if isinstance(entry, dict) and entry.get("sentence_id") in smap:
                    sid = str(entry["sentence_id"])
                    if "text" in entry:
                        _check_text_item(sid, entry.get("text"), smap[sid].text)

        cl_block = payload_for_wire.get("counter_or_limiting_sentences")
        if isinstance(cl_block, dict):
            for entry in cl_block.get("items") or []:
                if isinstance(entry, dict) and entry.get("sentence_id") in smap and "text" in entry:
                    sid = str(entry["sentence_id"])
                    _check_text_item(sid, entry.get("text"), smap[sid].text)

        # 2. Captions, footnotes, references
        for entry in payload_for_wire.get("captions") or []:
            if isinstance(entry, dict) and entry.get("caption_id") in cmap and "text" in entry:
                cid = str(entry["caption_id"])
                _check_text_item(cid, entry.get("text"), cmap[cid].text)

        for fn_key in ("footnotes", "footnotes_preview"):
            for entry in payload_for_wire.get(fn_key) or []:
                if isinstance(entry, dict) and entry.get("footnote_id") in fmap and "text" in entry:
                    fid = str(entry["footnote_id"])
                    _check_text_item(fid, entry.get("text"), fmap[fid].text)

        for ref_key in ("references", "matched_references"):
            for entry in payload_for_wire.get(ref_key) or []:
                if isinstance(entry, dict) and entry.get("entry_id") in rmap and "text" in entry:
                    rid = str(entry["entry_id"])
                    _check_text_item(rid, entry.get("text"), rmap[rid].effective_text)

        # 3. Full-read tables (`full_read_tables`) vs 240-char table previews (`level_b_layout_summary.tables`)
        for entry in payload_for_wire.get("full_read_tables") or []:
            if isinstance(entry, dict) and entry.get("table_id") in tmap and "text" in entry:
                tid = str(entry["table_id"])
                t_obj = tmap[tid]
                t_sha = hashlib.sha256(t_obj.text.encode("utf-8")).hexdigest()
                _check_text_item(tid, entry.get("text"), t_obj.text, t_sha)

        lvb = payload_for_wire.get("level_b_layout_summary")
        if isinstance(lvb, dict):
            for entry in lvb.get("tables") or []:
                if isinstance(entry, dict) and entry.get("table_id") in tmap:
                    tid = str(entry["table_id"])
                    if tid in full_ids:
                        continue
                    t_obj = tmap[tid]
                    t_sha = hashlib.sha256(t_obj.text.encode("utf-8")).hexdigest()
                    prev_str = entry.get("preview")
                    _check_text_item(tid, prev_str, t_obj.text, t_sha)
            for entry in lvb.get("figure_regions") or []:
                if isinstance(entry, dict) and entry.get("figure_id") in figmap:
                    fid = str(entry["figure_id"])
                    preview_items.append((fid, "metadata_only", 0, len(figmap[fid].text), doc_sha))

        # 4. Inspected visual regions
        for entry in payload_for_wire.get("inspected_visual_regions") or []:
            if isinstance(entry, dict) and entry.get("visual_evidence_id") in vmap:
                vid = str(entry["visual_evidence_id"])
                vev = vmap[vid]
                _check_text_item(vid, entry.get("quote"), vev.quote, vev.locator.region_sha256 or doc_sha)

        # 5. Latest tool result (`search_document`, `read_passages`, `inspect_reference`, `inspect_visual_region`)
        ltr = payload_for_wire.get("latest_tool_result")
        if isinstance(ltr, dict):
            if ltr.get("action") == "inspect_visual_region" and ltr.get("visual_evidence_id") in vmap:
                vid = str(ltr["visual_evidence_id"])
                vev = vmap[vid]
                if ltr.get("visual_observation"):
                    _mark_full(vid, vev.quote, vev.locator.region_sha256 or doc_sha)
            for rblk in ltr.get("reloaded_verbatim_materials") or []:
                if isinstance(rblk, dict) and rblk.get("id") and isinstance(rblk.get("text"), str):
                    rid0 = str(rblk["id"])
                    if rid0 in smap:
                        _check_text_item(rid0, rblk["text"], smap[rid0].text)
                    elif rid0 in cmap:
                        _check_text_item(rid0, rblk["text"], cmap[rid0].text)
                    elif rid0 in tmap:
                        _check_text_item(rid0, rblk["text"], tmap[rid0].text)
            pl = ltr.get("payload")
            if isinstance(pl, dict):
                for s_it in pl.get("sentences") or []:
                    if isinstance(s_it, dict) and s_it.get("sentence_id") in smap and "text" in s_it:
                        sid = str(s_it["sentence_id"])
                        _check_text_item(sid, s_it["text"], smap[sid].text)
                for c_it in pl.get("captions") or []:
                    if isinstance(c_it, dict) and c_it.get("caption_id") in cmap and "text" in c_it:
                        cid = str(c_it["caption_id"])
                        _check_text_item(cid, c_it["text"], cmap[cid].text)
                for t_it in pl.get("tables") or []:
                    if isinstance(t_it, dict) and t_it.get("table_id") in tmap and "text" in t_it:
                        tid = str(t_it["table_id"])
                        t_obj = tmap[tid]
                        _check_text_item(
                            tid,
                            t_it["text"],
                            t_obj.text,
                            hashlib.sha256(t_obj.text.encode("utf-8")).hexdigest(),
                        )
                for r_it in pl.get("references") or []:
                    if isinstance(r_it, dict) and r_it.get("entry_id") in rmap and "text" in r_it:
                        rid = str(r_it["entry_id"])
                        _check_text_item(rid, r_it["text"], rmap[rid].effective_text)
                for h_it in pl.get("hits") or []:
                    if isinstance(h_it, dict) and "text" in h_it:
                        if h_it.get("sentence_id") in smap:
                            sid = str(h_it["sentence_id"])
                            _check_text_item(sid, h_it["text"], smap[sid].text)
                        elif h_it.get("caption_id") in cmap:
                            cid = str(h_it["caption_id"])
                            _check_text_item(cid, h_it["text"], cmap[cid].text)

        self.visible_material_ids = list(dict.fromkeys(full_ids))
        full_set = set(self.visible_material_ids)
        prev_ids_out: list[str] = []
        for mid, gran, d_end, tot_len, sha in preview_items:
            if mid in full_set:
                continue
            if mid not in prev_ids_out:
                prev_ids_out.append(mid)
            self.record_delivered(
                [mid],
                granularity=gran,
                delivered_char_start=0,
                delivered_char_end=d_end,
                total_char_length=tot_len,
                content_sha256=sha,
            )
        self.preview_or_partial_visible_ids = prev_ids_out
        if pin_ids:
            self.pin(pin_ids)


class ReadingTaskSpec(StrictModel):
    edge_id: str
    target_work: Work
    contributions: list[Contribution] = Field(default_factory=list)
    available_versions: list[str] = Field(default_factory=list)
    discovered_aliases: list[str] = Field(default_factory=list)
    chronology_hint: str | None = None


class ReadingContextBudget(StrictModel):
    remaining_rounds: int = 3
    remaining_llm_requests: int = 20
    remaining_input_tokens: int = 200000
    # Max serialized input tokens allowed for a single `full_short_document` payload (excluding safety margin)
    max_full_delivery_tokens: int = 32000
    safety_margin_tokens: int = 4000
    short_doc_char_threshold: int = 75000
    max_anchor_previews: int = 25
    static_equal_budget_tokens: int | None = None
    counterexample_batch_index: int = 0
    counterexample_batch_size: int = 12


class ContextAssembly(StrictModel):
    """Assembled model context payload together with exact delivered-material audit sets."""

    payload: dict[str, Any]
    delivery_mode: Literal[
        "full_short_document",
        "structured_long_document",
        "debiased_l4",
        "no_document",
    ]
    version_id: str | None = None
    estimated_serialized_tokens: int = 0
    delivered_sentence_ids: list[str] = Field(default_factory=list)
    delivered_caption_ids: list[str] = Field(default_factory=list)
    delivered_reference_ids: list[str] = Field(default_factory=list)
    currently_visible_material_ids: list[str] = Field(default_factory=list)
    unread_anchor_sentence_ids: list[str] = Field(default_factory=list)


def estimate_serialized_tokens(
    payload: Any,
    *,
    estimator: CalibratedTokenEstimator = DEFAULT_TOKEN_ESTIMATOR,
) -> int:
    """Unified serialized-JSON token estimate via `CalibratedTokenEstimator`."""
    return estimator.estimate(payload)


def find_explicit_anchor_sentences(
    doc: ParsedDocumentIndex,
    *,
    binding: TargetReferenceBinding | None,
    aliases: Sequence[str],
) -> list[IndexedSentence]:
    """Find all sentences explicitly mentioning bound reference keys or target-exclusive aliases."""
    bound_nums = set(binding.matched_ref_numbers) if binding else set()
    bound_ay_keys = set(binding.matched_author_year_keys) if binding else set()
    conflict_ay_keys = set(binding.conflicting_author_year_keys) if binding else set()
    bound_years = set(binding.matched_year_labels) if binding else set()
    conflict_years = set(binding.conflicting_year_labels) if binding else set()
    excluded_pages_markers = [
        (m.page, (m.marker or "").strip().lower())
        for m in doc.excluded_markers
        if (m.marker or "").strip()
    ]

    anchors: list[IndexedSentence] = []

    for sent in doc.sentences:
        sent_low = sent.text.lower()
        has_bound_ref = False
        has_conflict_ref = False

        for men in sent.mentions:
            if men.style == "numeric" and (set(men.ref_keys) & bound_nums):
                has_bound_ref = True
            elif men.style == "author_year":
                m_keys = set(men.ref_keys)
                if bound_ay_keys and (m_keys & bound_ay_keys):
                    has_bound_ref = True
                elif conflict_ay_keys and (m_keys & conflict_ay_keys):
                    has_conflict_ref = True
                elif (
                    not bound_ay_keys
                    and not bound_nums
                    and men.year_label
                    and men.year_label in conflict_years
                    and men.year_label not in bound_years
                ):
                    has_conflict_ref = True

        hits_backend_excluded = any(
            em in sent_low for p, em in excluded_pages_markers if p == sent.page
        )
        alias_hit = text_mentions_any_alias(sent.text, aliases)

        if hits_backend_excluded and not has_bound_ref and not alias_hit:
            continue
        if has_bound_ref or (
            alias_hit and not has_conflict_ref and not hits_backend_excluded
        ):
            anchors.append(sent)

    return anchors


def _extract_tool_result_ids(
    latest_action_result: dict[str, Any] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Extract `(sentence_ids, caption_ids, reference_ids)` present in `latest_action_result`."""
    if not latest_action_result or not isinstance(latest_action_result, dict):
        return [], [], []
    sids: list[str] = []
    cids: list[str] = []
    rids: list[str] = []
    payload = latest_action_result.get("payload")
    if isinstance(payload, dict):
        for h in payload.get("hits") or []:
            if isinstance(h, dict):
                if h.get("sentence_id"):
                    sids.append(str(h["sentence_id"]))
                if h.get("caption_id"):
                    cids.append(str(h["caption_id"]))
        for s in payload.get("sentences") or []:
            if isinstance(s, dict) and s.get("sentence_id"):
                sids.append(str(s["sentence_id"]))
        for c in payload.get("captions") or []:
            if isinstance(c, dict) and c.get("caption_id"):
                cids.append(str(c["caption_id"]))
        for r in payload.get("references") or []:
            if isinstance(r, dict) and r.get("entry_id"):
                rids.append(str(r["entry_id"]))
    return sids, cids, rids


def assemble_context(
    task: ReadingTaskSpec,
    document: ParsedDocumentIndex | None,
    findings: ReadingFindingsState,
    budget: ReadingContextBudget,
    role: Literal["explorer", "l4_falsifier", "person_verifier"] = "explorer",
) -> ContextAssembly:
    """Assemble deterministic context payload and exact delivered-material audit sets."""
    if role == "l4_falsifier":
        if findings.l4_proposition is None:
            raise ValueError("l4_falsifier role requires findings.l4_proposition")
        prop = findings.l4_proposition
        l4_ctx: dict[str, Any] = {
            "role": "l4_falsifier",
            "mode": "debiased_proposition_falsification",
            "proposition": {
                "proposition_id": prop.proposition_id,
                "subject": prop.subject,
                "action": prop.action,
                "object": prop.object,
                "scope": prop.scope,
                "sentiment": prop.sentiment,
                "sentiment_target": prop.sentiment_target,
                "neutral_statement": prop.neutral_statement,
            },
            "numbered_sentences": [s.model_dump() for s in prop.numbered_sentences],
            "allowed_verdicts": [
                "SUPPORTED",
                "CONTRADICTED",
                "AMBIGUOUS",
                "INSUFFICIENT_CONTEXT",
                "NEEDS_EVIDENCE",
                "RESTRICT_SCOPE",
            ],
            "counterexample_optional": True,
        }
        if (
            prop.target_in_text_markers
            or prop.target_exclusive_aliases
            or prop.non_exclusive_generic_mechanisms
        ):
            l4_ctx["neutral_target_grounding"] = {
                "target_in_text_markers": list(prop.target_in_text_markers),
                "target_exclusive_aliases": list(prop.target_exclusive_aliases),
                "non_exclusive_generic_mechanisms": list(
                    prop.non_exclusive_generic_mechanisms
                ),
            }
        return ContextAssembly(
            payload=l4_ctx,
            delivery_mode="debiased_l4",
            estimated_serialized_tokens=estimate_serialized_tokens(l4_ctx),
            delivered_sentence_ids=[s.sentence_id for s in prop.numbered_sentences],
        )

    target_summary: dict[str, Any] = {
        "work_id": task.target_work.work_id,
        "title": task.target_work.title,
        "year": task.target_work.year,
        "contributions": [
            {
                "contribution_id": c.contribution_id,
                "name": c.name,
                "kind": c.kind,
                "aliases": c.aliases,
                "generic_mechanisms": c.generic_mechanisms,
            }
            for c in task.contributions
        ],
    }
    if task.discovered_aliases:
        target_summary["discovered_in_doc_aliases"] = list(task.discovered_aliases)

    if document is None:
        no_doc_ctx = {
            "role": role,
            "edge_id": task.edge_id,
            "target": target_summary,
            "document_available": False,
            "available_versions": task.available_versions,
            "open_gaps": findings.open_gaps or ["no_readable_fulltext"],
            "budget": {
                "remaining_rounds": budget.remaining_rounds,
                "max_full_delivery_tokens": budget.max_full_delivery_tokens,
                "safety_margin_tokens": budget.safety_margin_tokens,
            },
        }
        return ContextAssembly(
            payload=no_doc_ctx,
            delivery_mode="no_document",
            estimated_serialized_tokens=estimate_serialized_tokens(no_doc_ctx),
        )

    smap = document.sentence_map()
    aliases: list[str] = [task.target_work.title, *task.discovered_aliases]
    for c in task.contributions:
        if c.name not in aliases:
            aliases.append(c.name)
        for al in c.aliases:
            if al not in aliases:
                aliases.append(al)

    binding = findings.binding or bind_target_references(
        document, target_work=task.target_work
    )
    anchors = find_explicit_anchor_sentences(
        document, binding=binding, aliases=aliases
    )

    alias_dist: dict[str, int] = {}
    for a in anchors:
        alias_dist[a.section] = alias_dist.get(a.section, 0) + 1

    # Combine counterexample_sentence_ids, limiting_sentence_ids, and legacy counter_or_limiting_sentence_ids
    merged_counter_limiting: list[str] = []
    for sid in [
        *findings.counter_or_limiting_sentence_ids,
        *findings.limiting_sentence_ids,
        *findings.counterexample_sentence_ids,
    ]:
        if sid in smap and sid not in merged_counter_limiting:
            merged_counter_limiting.append(sid)

    start_c = budget.counterexample_batch_index * budget.counterexample_batch_size
    end_c = start_c + budget.counterexample_batch_size
    counter_batch = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in merged_counter_limiting[start_c:end_c]
    ]

    supporting_view = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in findings.supporting_sentence_ids
        if sid in smap
    ]

    read_view = [
        {
            "sentence_id": sid,
            "page": smap[sid].page,
            "section": smap[sid].section,
            "text": smap[sid].text,
        }
        for sid in findings.read_sentence_ids
        if sid in smap
    ]

    # Decide full-short-document vs structured-long-document using unified CalibratedTokenEstimator!
    total_chars = sum(len(p.normalized_page_text) for p in document.pages)
    approx_full_doc_tokens = estimate_serialized_tokens(
        {"pages_len_proxy": "x" * total_chars}
    ) + 1800
    usable_token_ceiling = max(
        1024,
        min(
            budget.max_full_delivery_tokens,
            budget.remaining_input_tokens - budget.safety_margin_tokens,
        ),
    )
    is_short_doc = (
        budget.static_equal_budget_tokens is None
        and total_chars <= budget.short_doc_char_threshold
        and approx_full_doc_tokens <= usable_token_ceiling
    )

    # Bound `read_view` to the usable token ceiling while avoiding duplicate copies of `supporting_view`
    # and `counter_batch` (which are already serialized in `supporting_sentences` / `counter_or_limiting_sentences`)!
    emitted_sids: set[str] = {item["sentence_id"] for item in supporting_view}
    dedup_counter_batch: list[dict[str, Any]] = []
    for c_it in counter_batch:
        if c_it["sentence_id"] in emitted_sids:
            dedup_counter_batch.append(
                {
                    "sentence_id": c_it["sentence_id"],
                    "page": c_it["page"],
                    "section": c_it["section"],
                    "verbatim_in": "supporting_sentences",
                }
            )
        else:
            dedup_counter_batch.append(c_it)
            emitted_sids.add(c_it["sentence_id"])
    counter_batch = dedup_counter_batch

    pinned_ids = set(findings.supporting_sentence_ids) | set(merged_counter_limiting)
    bounded_read_view: list[dict[str, Any]] = []
    read_tok_budget = max(2000, usable_token_ceiling - 6000)
    used_read_toks = 0
    prioritized_read = [
        r for r in reversed(read_view) if r["sentence_id"] not in emitted_sids
    ]
    for r_item in prioritized_read:
        item_toks = estimate_serialized_tokens(r_item) + 4
        if (
            r_item["sentence_id"] not in pinned_ids
            and bounded_read_view
            and (used_read_toks + item_toks) > read_tok_budget
        ):
            continue
        bounded_read_view.append(r_item)
        emitted_sids.add(r_item["sentence_id"])
        used_read_toks += item_toks
    read_view = bounded_read_view

    def _sanitize_tool_result_against_emitted(
        raw_ltr: dict[str, Any] | None,
        *,
        already_sids: set[str],
        already_cids: set[str],
        already_rids: set[str],
    ) -> dict[str, Any] | None:
        if not isinstance(raw_ltr, dict) or not isinstance(raw_ltr.get("payload"), dict):
            return raw_ltr
        raw_pl = raw_ltr["payload"]
        dedup_pl = dict(raw_pl)
        if isinstance(raw_pl.get("sentences"), list) and already_sids:
            rem_sents = [
                s
                for s in raw_pl["sentences"]
                if isinstance(s, dict) and str(s.get("sentence_id") or "") not in already_sids
            ]
            delivered_in_rp = [
                str(s.get("sentence_id"))
                for s in raw_pl["sentences"]
                if isinstance(s, dict) and str(s.get("sentence_id") or "") in already_sids
            ]
            if delivered_in_rp:
                dedup_pl["sentence_ids_delivered_in_read_passages"] = delivered_in_rp
            if rem_sents:
                dedup_pl["sentences"] = rem_sents
            else:
                dedup_pl.pop("sentences", None)
        if isinstance(raw_pl.get("captions"), list) and already_cids:
            new_caps = []
            for c_it in raw_pl["captions"]:
                if isinstance(c_it, dict) and str(c_it.get("caption_id") or "") in already_cids:
                    new_caps.append(
                        {
                            "caption_id": c_it["caption_id"],
                            "page": c_it.get("page"),
                            "verbatim_in": "captions",
                        }
                    )
                else:
                    new_caps.append(c_it)
            dedup_pl["captions"] = new_caps
        if isinstance(raw_pl.get("references"), list) and already_rids:
            new_refs = []
            for r_it in raw_pl["references"]:
                if isinstance(r_it, dict) and str(r_it.get("entry_id") or "") in already_rids:
                    new_refs.append(
                        {
                            "entry_id": r_it["entry_id"],
                            "ref_number": r_it.get("ref_number"),
                            "verbatim_in": "matched_references",
                        }
                    )
                else:
                    new_refs.append(r_it)
            dedup_pl["references"] = new_refs
        if isinstance(raw_pl.get("hits"), list):
            new_hits = []
            for h_it in raw_pl["hits"]:
                if not isinstance(h_it, dict):
                    continue
                h_sid = str(h_it.get("sentence_id") or "")
                h_cid = str(h_it.get("caption_id") or "")
                if (h_sid and h_sid in already_sids) or (h_cid and h_cid in already_cids):
                    stripped_h = {k: v for k, v in h_it.items() if k != "text"}
                    stripped_h["verbatim_in_context"] = True
                    new_hits.append(stripped_h)
                else:
                    new_hits.append(h_it)
            dedup_pl["hits"] = new_hits
        return {**raw_ltr, "payload": dedup_pl}

    sanitized_latest_tool = findings.latest_action_result

    base_ctx: dict[str, Any] = {
        "role": role,
        "edge_id": task.edge_id,
        "target": target_summary,
        "document_available": True,
        "version_id": document.version_id,
        "available_versions": task.available_versions,
        "page_count": len(document.pages),
        "delivery_mode": (
            "full_short_document" if is_short_doc else "structured_long_document"
        ),
        "reference_binding": binding.model_dump(),
        "backend_excluded_markers": [
            m.model_dump() for m in document.excluded_markers
        ],
        "supporting_sentences": supporting_view,
        "counter_or_limiting_sentences": {
            "total": len(merged_counter_limiting),
            "batch_index": budget.counterexample_batch_index,
            "has_more_batches": end_c < len(merged_counter_limiting),
            "items": counter_batch,
        },
        "open_gaps": findings.open_gaps,
        "history_notes_non_evidentiary": findings.history_summary[-8:],
        "latest_tool_result": sanitized_latest_tool,
        "budget": {
            "remaining_rounds": budget.remaining_rounds,
            "max_full_delivery_tokens": budget.max_full_delivery_tokens,
            "safety_margin_tokens": budget.safety_margin_tokens,
        },
    }

    delivered_sids: list[str] = []
    delivered_cids: list[str] = []
    delivered_rids: list[str] = []
    currently_visible_ids: list[str] = []
    unread_anchor_sids: list[str] = []

    if is_short_doc:
        base_ctx["full_text_already_delivered"] = True
        base_ctx["delivery_mode_instruction"] = (
            "FULL DOCUMENT ALREADY DELIVERED: Every sentence (`full_sentences`), caption (`captions`), "
            "footnote (`footnotes`), and bibliography entry (`references`) of this paper version is already "
            "provided below, along with `explicit_anchor_sentence_ids` and `explicit_anchor_previews`. "
            "Inspect all anchor sentences and surrounding paragraphs directly in `full_sentences` and call "
            "`submit` (or `abstain` / `request_version` / `verify_person`) directly. Do NOT call "
            "`search_document`, `read_passages`, `inspect_outline`, or `inspect_reference` on an already "
            "complete `full_short_document`."
        )
        # In `full_short_document` mode, `full_sentences`, `captions`, and `references` already carry
        # every verbatim string once; replace secondary copies with lightweight ID pointers (F5.3)!
        base_ctx["supporting_sentences"] = [
            {
                "sentence_id": s["sentence_id"],
                "page": s["page"],
                "section": s["section"],
                "verbatim_in": "full_sentences",
            }
            for s in supporting_view
        ]
        base_ctx["counter_or_limiting_sentences"]["items"] = [
            {
                "sentence_id": c["sentence_id"],
                "page": c["page"],
                "section": c["section"],
                "verbatim_in": "full_sentences",
            }
            for c in counter_batch
        ]
        base_ctx["explicit_anchor_sentence_ids"] = [a.sentence_id for a in anchors]
        base_ctx["explicit_anchor_previews"] = [
            {
                "sentence_id": a.sentence_id,
                "paragraph_id": a.paragraph_id,
                "page": a.page,
                "section": a.section,
                "is_grouped_citation": any(m.is_grouped for m in a.mentions),
            }
            for a in anchors
        ]
        base_ctx["matched_references"] = [
            {
                "entry_id": r.entry_id,
                "ref_number": r.ref_number,
                "year_label": r.year_label,
                "page": r.page,
                "verbatim_in": "references",
            }
            for r in document.references
            if r.entry_id in set(binding.matched_entry_ids)
            or r.entry_id in set(binding.conflicting_entry_ids)
        ]
        base_ctx["full_sentences"] = [
            {
                "sentence_id": s.sentence_id,
                "page": s.page,
                "section": s.section,
                "text": s.text,
            }
            for s in document.sentences
        ]
        base_ctx["captions"] = [
            {
                "caption_id": c.caption_id,
                "page": c.page,
                "section": c.section,
                "text": c.text,
            }
            for c in document.captions
        ]
        if document.footnotes:
            base_ctx["footnotes"] = [fn.model_dump() for fn in document.footnotes]
        base_ctx["references"] = [
            {
                "entry_id": r.entry_id,
                "ref_number": r.ref_number,
                "year_label": r.year_label,
                "page": r.page,
                "text": r.effective_text,
            }
            for r in document.references
            if not r.is_cross_page_continuation_tail
        ]

        delivered_sids = [s.sentence_id for s in document.sentences]
        delivered_cids = [c.caption_id for c in document.captions]
        delivered_rids = [r.entry_id for r in document.references]
        base_ctx["latest_tool_result"] = _sanitize_tool_result_against_emitted(
            findings.latest_action_result,
            already_sids=set(delivered_sids),
            already_cids=set(delivered_cids),
            already_rids=set(delivered_rids),
        )
        currently_visible_ids = list(
            dict.fromkeys(
                [
                    *delivered_sids,
                    *delivered_cids,
                    *(fn.footnote_id for fn in document.footnotes),
                    *delivered_rids,
                ]
            )
        )
    else:
        shown_anchors = anchors[: budget.max_anchor_previews]
        shown_captions = document.captions[:20]
        matched_refs = [
            r
            for r in document.references
            if r.entry_id in set(binding.matched_entry_ids)
            or r.entry_id in set(binding.conflicting_entry_ids)
        ]
        tool_sids, tool_cids, tool_rids = _extract_tool_result_ids(
            findings.latest_action_result
        )

        # Compute exact union of sentences actually visible to the model in this version so far
        visible_sids_ordered: list[str] = []
        for sid in [
            *findings.delivered_sentence_ids,
            *(a.sentence_id for a in shown_anchors),
            *(s["sentence_id"] for s in read_view),
            *(s["sentence_id"] for s in supporting_view),
            *(s["sentence_id"] for s in counter_batch),
            *tool_sids,
        ]:
            if sid in smap and sid not in visible_sids_ordered:
                visible_sids_ordered.append(sid)

        visible_set = set(visible_sids_ordered)
        unread_anchor_sids = [
            a.sentence_id for a in anchors if a.sentence_id not in visible_set
        ]

        base_ctx["outline"] = [s.model_dump() for s in document.sections]
        base_ctx["captions"] = [
            {
                "caption_id": c.caption_id,
                "page": c.page,
                "section": c.section,
                "text": c.text,
            }
            for c in shown_captions
        ]
        if document.footnotes:
            base_ctx["footnotes_preview"] = [
                fn.model_dump() for fn in document.footnotes[:15]
            ]
        base_ctx["alias_and_anchor_distribution"] = alias_dist
        base_ctx["explicit_anchors_total"] = len(anchors)
        base_ctx["unread_explicit_anchor_ids"] = unread_anchor_sids
        anchor_previews_dedup: list[dict[str, Any]] = []
        for a in shown_anchors:
            if a.sentence_id in emitted_sids:
                anchor_previews_dedup.append(
                    {
                        "sentence_id": a.sentence_id,
                        "paragraph_id": a.paragraph_id,
                        "page": a.page,
                        "section": a.section,
                        "is_grouped_citation": any(m.is_grouped for m in a.mentions),
                        "verbatim_in": "read_or_supporting",
                    }
                )
            else:
                anchor_previews_dedup.append(
                    {
                        "sentence_id": a.sentence_id,
                        "paragraph_id": a.paragraph_id,
                        "page": a.page,
                        "section": a.section,
                        "text": a.text,
                        "is_grouped_citation": any(m.is_grouped for m in a.mentions),
                    }
                )
                emitted_sids.add(a.sentence_id)

        base_ctx["explicit_anchor_previews"] = anchor_previews_dedup
        base_ctx["matched_references"] = [r.model_dump() for r in matched_refs]
        base_ctx["read_passages"] = read_view
        sanitized_latest_tool = _sanitize_tool_result_against_emitted(
            findings.latest_action_result,
            already_sids=set(emitted_sids),
            already_cids={c.caption_id for c in shown_captions},
            already_rids={r.entry_id for r in matched_refs},
        )
        base_ctx["latest_tool_result"] = sanitized_latest_tool

        # Equal-budget static window expansion (`B: equal_budget_window`):
        # Expand symmetric contiguous neighborhoods around anchors (then sequential document sentences)
        # up to `budget.static_equal_budget_tokens` so Group B matches Group D's input token budget!
        if (
            budget.static_equal_budget_tokens is not None
            and budget.static_equal_budget_tokens > 0
            and document.sentences
        ):
            target_toks = budget.static_equal_budget_tokens
            ordered_doc_sids = [s.sentence_id for s in document.sentences]
            sid_to_idx = {sid: idx for idx, sid in enumerate(ordered_doc_sids)}
            anchor_indices = [
                sid_to_idx[a.sentence_id]
                for a in (shown_anchors or anchors)
                if a.sentence_id in sid_to_idx
            ]
            candidate_order: list[str] = []
            max_rad = len(ordered_doc_sids)
            if anchor_indices:
                for rad in range(1, max_rad + 1):
                    added_at_rad = False
                    for a_idx in anchor_indices:
                        for cand_idx in (a_idx - rad, a_idx + rad):
                            if 0 <= cand_idx < len(ordered_doc_sids):
                                c_sid = ordered_doc_sids[cand_idx]
                                if c_sid not in visible_set and c_sid not in candidate_order:
                                    candidate_order.append(c_sid)
                                    added_at_rad = True
                    if not added_at_rad:
                        break
            for seq_sid in ordered_doc_sids:
                if seq_sid not in visible_set and seq_sid not in candidate_order:
                    candidate_order.append(seq_sid)

            expanded_window_items: list[dict[str, Any]] = []
            base_ctx["static_expanded_window_sentences"] = expanded_window_items
            running_toks = estimate_serialized_tokens(base_ctx)
            for c_sid in candidate_order:
                s_obj = smap[c_sid]
                entry_obj = {
                    "sentence_id": c_sid,
                    "page": s_obj.page,
                    "section": s_obj.section,
                    "text": s_obj.text,
                }
                item_toks = estimate_serialized_tokens(entry_obj) + 2
                if running_toks + item_toks > target_toks and expanded_window_items:
                    break
                expanded_window_items.append(entry_obj)
                visible_sids_ordered.append(c_sid)
                visible_set.add(c_sid)
                running_toks += item_toks
                if running_toks >= target_toks:
                    break

            unread_anchor_sids = [
                a.sentence_id for a in anchors if a.sentence_id not in visible_set
            ]
            base_ctx["unread_explicit_anchor_ids"] = unread_anchor_sids

        delivered_sids = visible_sids_ordered
        delivered_cids = list(
            dict.fromkeys(
                [
                    *findings.delivered_caption_ids,
                    *(c.caption_id for c in shown_captions),
                    *tool_cids,
                ]
            )
        )
        delivered_rids = list(
            dict.fromkeys(
                [
                    *findings.delivered_reference_ids,
                    *(r.entry_id for r in matched_refs),
                    *tool_rids,
                ]
            )
        )
        # Strict current-request serialized visibility (excludes previously evicted historical items!)
        exp_win_sids = [
            it["sentence_id"]
            for it in (base_ctx.get("static_expanded_window_sentences") or [])
            if isinstance(it, dict) and it.get("sentence_id")
        ]
        sanitized_tool_sids, sanitized_tool_cids, sanitized_tool_rids = _extract_tool_result_ids(
            sanitized_latest_tool
        )
        currently_visible_ids = list(
            dict.fromkeys(
                [
                    *(a.sentence_id for a in shown_anchors),
                    *(s["sentence_id"] for s in read_view),
                    *(s["sentence_id"] for s in supporting_view),
                    *(s["sentence_id"] for s in counter_batch),
                    *exp_win_sids,
                    *sanitized_tool_sids,
                    *(c.caption_id for c in shown_captions),
                    *sanitized_tool_cids,
                    *(fn.footnote_id for fn in document.footnotes[:15]),
                    *(r.entry_id for r in matched_refs),
                    *sanitized_tool_rids,
                ]
            )
        )

    est_tokens = estimate_serialized_tokens(base_ctx)
    base_ctx["budget"]["estimated_context_tokens"] = est_tokens

    return ContextAssembly(
        payload=base_ctx,
        delivery_mode=(
            "full_short_document" if is_short_doc else "structured_long_document"
        ),
        version_id=document.version_id,
        estimated_serialized_tokens=est_tokens,
        delivered_sentence_ids=delivered_sids,
        delivered_caption_ids=delivered_cids,
        delivered_reference_ids=delivered_rids,
        currently_visible_material_ids=currently_visible_ids,
        unread_anchor_sentence_ids=unread_anchor_sids,
    )


def build_context(
    task: ReadingTaskSpec,
    document: ParsedDocumentIndex | None,
    findings: ReadingFindingsState,
    budget: ReadingContextBudget,
    role: Literal["explorer", "l4_falsifier", "person_verifier"] = "explorer",
) -> dict[str, Any]:
    """Pure deterministic context builder preserving existing public `build_context` signature."""
    return assemble_context(task, document, findings, budget, role=role).payload
