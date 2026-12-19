from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from tender_extraction.chunking import create_chunks
from tender_extraction.extraction import _count_tokens, answer_question
from tender_extraction.ingestion import ingest_document
from tender_extraction.main import discover_document_topic
from tender_extraction.retrieval import HybridRetriever, expand_query
from tender_extraction.schemas import Chunk
from tender_extraction.table_extraction import extract_docx_tables, extract_image_tables, extract_tables
from tender_extraction.vision import release_multimodal_model

logger = logging.getLogger(__name__)

_BOOSTED_RETRIEVALS = (
    (
        ("eligibility", "qualification", "turnover", "experience", "certification", "mse", "udyam"),
        "eligibility qualification minimum turnover experience years certifications MSE Udyam",
    ),
    (
        ("emd", "earnest money", "bid security", "bank guarantee", "exemption"),
        "EMD earnest money deposit bid security bank guarantee exemption amount",
    ),
    (
        ("boq", "bill of quantities", "schedule of requirements", "quantity", "unit"),
        "BOQ bill of quantities schedule of requirements item quantity unit delivery",
    ),
)


class DocumentChatSession:
    """Cached retrieval session for grounded document Q&A."""

    def __init__(self, file_path: str, persist_dir: Optional[str] = None, force_reindex: bool = False):
        self.file_path = str(file_path)
        self.persist_dir = persist_dir
        self.force_reindex = force_reindex
        self.topic = ""
        self._retriever: Optional[HybridRetriever] = None
        self._ready = False

    def build(self) -> "DocumentChatSession":
        if self._ready:
            return self

        chunks: List[Chunk] = []
        topic = ""

        chunks_path = Path(self.file_path).with_name(f"{Path(self.file_path).stem}_chunks.json")
        possible_chunks_paths = [
            chunks_path,
            Path("outputs") / f"{Path(self.file_path).stem}_chunks.json",
        ]

        loaded_chunks = False
        for p in possible_chunks_paths:
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    chunks = [Chunk(**c) for c in data]
                    loaded_chunks = True
                    logger.info("Loaded %d pre-computed chunks from %s", len(chunks), p)
                    break
                except Exception as e:
                    logger.warning("Failed to load chunks from %s: %s", p, e)

        if not loaded_chunks:
            pages = ingest_document(self.file_path)
            suffix = Path(self.file_path).suffix.lower()
            if suffix == ".pdf":
                tables = extract_tables(self.file_path, pages=pages)
            elif suffix == ".docx":
                tables = extract_docx_tables(self.file_path)
            elif suffix in {".jpg", ".jpeg", ".png"}:
                tables = extract_image_tables(self.file_path)
            else:
                tables = []
            release_multimodal_model()
            chunks = create_chunks(pages, tables, use_semantic=False)
            topic = discover_document_topic(pages)
        else:
            if not topic:
                pages = ingest_document(self.file_path)
                topic = discover_document_topic(pages)

        retriever = HybridRetriever(persist_dir=self.persist_dir)
        digest = hashlib.md5(Path(self.file_path).resolve().as_posix().encode("utf-8")).hexdigest()[:10]
        collection_name = f"qa_{Path(self.file_path).stem[:20]}_{digest}"
        retriever.build_index(chunks, collection_name=collection_name, force_rebuild=self.force_reindex)

        self.topic = topic
        self._retriever = retriever
        self._ready = True
        return self

    def ask(
        self,
        question: str,
        extracted_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.build()
        assert self._retriever is not None

        queries: List[str] = [question, expand_query(question)]
        if self.topic:
            queries.append(f"{self.topic} {question}")

        normalized_question = question.casefold()
        for triggers, boosted_query in _BOOSTED_RETRIEVALS:
            if any(trigger in normalized_question for trigger in triggers):
                queries.append(expand_query(boosted_query))

        seen: Dict[str, Dict[str, Any]] = {}
        relevance_terms = tuple(term for group, _ in _BOOSTED_RETRIEVALS for term in group)
        for query in queries:
            for hit in self._retriever.retrieve_question_chunks(query, top_k=10):
                chunk_id = hit["chunk"].chunk_id
                chunk = hit["chunk"]
                chunk_text = (
                    f"{chunk.metadata.section or ''} {chunk.text}"
                ).casefold()
                if any(term in normalized_question for term in relevance_terms) and any(
                    term in chunk_text for term in relevance_terms
                ):
                    hit["score"] *= 1.2
                previous = seen.get(chunk_id)
                if previous is None or hit.get("score", 0.0) > previous.get("score", 0.0):
                    seen[chunk_id] = hit

        merged = sorted(
            seen.values(),
            key=lambda item: item.get("score", 0.0),
            reverse=True,
        )
        digest = _build_structured_digest(extracted_result or {})
        return answer_question(merged[:20], question, self.topic, digest)

    def close(self) -> None:
        if self._retriever is not None:
            self._retriever.close()
            self._retriever = None
        self._ready = False


def _build_structured_digest(extracted_result: Dict[str, Any], max_tokens: int = 450) -> str:
    """Serialize key extracted facts with their source citations for Q&A."""
    def known_fields(value: Any, keys: tuple[str, ...]) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        return {
            key: value[key]
            for key in keys
            if key in value
            and value[key] is not None
            and value[key] != ""
            and value[key] != "NOT_FOUND"
            and value[key] != []
        }

    def compact_source(value: Any) -> Optional[Dict[str, Any]]:
        source = known_fields(value, ("page", "chunk_id", "exact_text"))
        if "exact_text" in source:
            source["exact_text"] = str(source["exact_text"])[:240]
        return source or None

    metadata_data = extracted_result.get("metadata")
    emd_data = extracted_result.get("emd_and_exemptions")
    eligibility_data = extracted_result.get("eligibility_criteria")
    metadata = known_fields(
        metadata_data,
        (
            "tender_id",
            "published_date",
            "submission_deadline",
            "bid_opening_date",
            "bid_validity_days",
            "issuing_authority",
            "department_or_ministry",
            "is_corrigendum",
            "base_tender_id",
        ),
    )
    if metadata:
        metadata["source"] = compact_source(
            metadata_data.get("source") if isinstance(metadata_data, dict) else None
        )

    emd = known_fields(
        emd_data,
        (
            "emd_required",
            "emd_amount",
            "currency",
            "epbg_percentage",
            "mse_exemption_allowed",
            "startup_exemption_allowed",
            "mse_exemption_status",
            "startup_exemption_status",
            "exemption_conditions",
        ),
    )
    if emd:
        emd["source"] = compact_source(
            emd_data.get("source") if isinstance(emd_data, dict) else None
        )

    eligibility = known_fields(
        eligibility_data,
        (
            "min_avg_annual_turnover",
            "turnover_years",
            "mse_turnover_relaxation",
            "mse_turnover_relaxation_status",
            "min_experience_years",
            "similar_work_criteria",
            "mse_experience_relaxation",
            "mse_experience_relaxation_status",
            "required_certifications",
        ),
    )
    if eligibility:
        eligibility["source"] = compact_source(
            eligibility_data.get("source") if isinstance(eligibility_data, dict) else None
        )

    scope = known_fields(
        extracted_result.get("scope_of_work"),
        ("summary", "deliverables", "exclusions", "locations", "references"),
    )
    scope["deliverables"] = scope.get("deliverables", [])[:8]
    scope["exclusions"] = scope.get("exclusions", [])[:5]
    scope["locations"] = scope.get("locations", [])[:5]
    scope["references"] = scope.get("references", [])[:5]
    if "similar_work_criteria" in eligibility:
        eligibility["similar_work_criteria"] = eligibility["similar_work_criteria"][:5]
    if "required_certifications" in eligibility:
        eligibility["required_certifications"] = eligibility["required_certifications"][:10]
    if "exemption_conditions" in emd:
        emd["exemption_conditions"] = emd["exemption_conditions"][:5]

    boq_items = []
    raw_boq = extracted_result.get("boq_items") or []
    for item in raw_boq:
        if not isinstance(item, dict):
            continue
        compact_item = known_fields(
            item,
            (
                "item_name",
                "category",
                "quantity",
                "unit",
                "key_specs",
                "delivery_timeline_days",
                "option_clause_pct",
            ),
        )
        if compact_item:
            source = compact_source(item.get("source"))
            if source:
                compact_item["source"] = source
            boq_items.append(compact_item)

    digest = {
        "metadata": metadata,
        "emd_and_exemptions": emd,
        "eligibility_criteria": eligibility,
        "scope_of_work": scope,
        "boq_item_count": len(raw_boq),
        "boq_items": boq_items,
        "delivery_locations": [
            item
            for value in (extracted_result.get("delivery_locations") or [])
            if isinstance(value, dict)
            for item in [
                {
                    key: value[key]
                    for key in ("location_name", "city", "district", "state", "quantity")
                    if key in value and value[key] is not None and value[key] != ""
                }
            ]
            if item
        ][:10],
    }

    if not any((metadata, emd, eligibility, scope, boq_items, digest["delivery_locations"])):
        return ""

    while True:
        serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
        if _count_tokens(serialized) <= max_tokens:
            return serialized
        if boq_items:
            boq_items.pop()
        elif digest["delivery_locations"]:
            digest["delivery_locations"].pop()
        elif scope.get("deliverables"):
            scope["deliverables"].pop()
        elif scope.get("locations"):
            scope["locations"].pop()
        elif scope.get("references"):
            scope["references"].pop()
        elif eligibility.get("similar_work_criteria"):
            eligibility["similar_work_criteria"].pop()
        elif eligibility.get("required_certifications"):
            eligibility["required_certifications"].pop()
        elif emd.get("exemption_conditions"):
            emd["exemption_conditions"].pop()
        else:
            return serialized
