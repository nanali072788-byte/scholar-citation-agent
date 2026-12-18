"""Python 和 HTTP 共同使用的数据约定。扩展字段原样保留。"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="allow")


class Paper(Record):
    id: str = Field(pattern=r"^W[0-9]+$")
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    source: str
    pdf_url: str | None
    cited_by_count: int | None
    checked_url: str | None = None
    status: str | None = None


class CandidateList(Record):
    schema_version: Literal[1]
    scholar: dict
    index_total: int
    works: list[Paper]


class Context(Record):
    id: str
    citing_id: str
    page: int = Field(ge=1)
    marker: str = Field(min_length=1)
    title_pages: list[int]
    snippet: str


class Coverage(Record):
    index_total: int = Field(ge=0)
    fetched: int = Field(ge=0)
    pdf_links: int = Field(ge=0)
    pdf_checked: int = Field(ge=0)
    marker_hits: int = Field(ge=0)


class Bundle(Record):
    schema_version: Literal[1]
    retrieved_at: str
    scholar: dict
    seed: Paper
    citing: list[Paper]
    contexts: list[Context]
    pending: list[Context] = Field(default_factory=list)
    coverage: Coverage
    evidence: list[dict]
    decisions: list[dict]

    @model_validator(mode="after")
    def validate_links(self):
        papers = {p.id: p for p in self.citing}
        if len(papers) != len(self.citing) or self.coverage.fetched != len(papers):
            raise ValueError("重复论文或获取数量不一致")
        if self.coverage.pdf_links != sum(bool(p.pdf_url) for p in self.citing):
            raise ValueError("PDF 链接数不一致")
        if self.coverage.pdf_checked != sum(bool(p.checked_url) for p in self.citing):
            raise ValueError("PDF 核对数不一致")
        hits = self.contexts + self.pending
        if "pending" in self.model_fields_set:
            ready = {"reference_number", "title_year"}
            if (any(getattr(c, "binding", None) not in ready for c in self.contexts)
                    or any(getattr(c, "binding", None) in ready for c in self.pending)):
                raise ValueError("Invalid context partition")
        if len({c.id for c in hits}) != len(hits) or self.coverage.marker_hits != len(hits):
            raise ValueError("重复上下文或命中数不一致")
        for ctx in hits:
            if ctx.citing_id not in papers or not papers[ctx.citing_id].checked_url:
                raise ValueError("引用上下文缺少已核对来源")
            if ctx.marker not in ctx.snippet:
                raise ValueError("引用标记未出现在片段中")
            offset = getattr(ctx, "snippet_offset", None)
            if offset is not None and (not isinstance(offset, int) or offset < 0
                                       or not ctx.snippet.startswith(ctx.marker, offset)):
                raise ValueError("引文偏移量与片段不符")
            start = getattr(ctx, "start", None)
            if start is not None and (not isinstance(start, int) or start < 0
                                      or getattr(ctx, "end", None) != start + len(ctx.marker)
                                      or ctx.id != f"{ctx.citing_id}-p{ctx.page}-{start}"):
                raise ValueError("引文坐标与 ID 不符")
        return self
