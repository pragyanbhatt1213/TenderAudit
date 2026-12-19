"""
main.py — End-to-end pipeline orchestration.

Runs the system in a 6-stage sequence:
  1. Ingestion
  2. Table extraction
  3. Chunking
  4. Retrieval
  5. LLM Extraction
  6. Validation

Produces structured XML/JSON output.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import time
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

from tender_extraction.ingestion import ingest_document
from tender_extraction.table_extraction import (
    extract_docx_tables,
    extract_image_tables,
    extract_tables,
    parse_table_to_specs,
)
from tender_extraction.chunking import create_chunks
from tender_extraction.retrieval import HybridRetriever, expand_query
from tender_extraction.extraction import (
    collect_llm_telemetry,
    extract_specifications,
    extract_specifications_and_scope,
    extract_scope_of_work,
    extract_procurement_details,
    resolve_llm_backend,
)
from tender_extraction.validation import _normalize_spec_shape, validate_extractions, validate_schema
from tender_extraction.schemas import ExtractionResult, TechnicalSpecification
from tender_extraction.vision import release_multimodal_model

logger = logging.getLogger("tender_extraction")

_SCANNED_PDF_OCR_ERROR = (
    "OCR could not read scanned pages—ensure Tesseract Hindi/English data "
    "(hin+eng) or PaddleOCR is installed"
)
_INFERENCE_COVERAGE_PATTERNS = {
    "procurement": re.compile(
        r"\b(?:EMD|earnest money|bid security|performance security|tender fee|"
        r"bid\s+(?:number|end date|opening|validity)|turnover|experience|"
        r"eligibility|exemption|relaxation|submission deadline|disqualif\w*|"
        r"blacklist\w*|penalt\w*|compliance|mandatory|NIT|RFP|GeM)\b|"
        r"धरोहर राशि|निविदा शुल्क|पात्रता|अनुभव|छूट|ईएमडी|टर्नओवर|अंतिम तिथि",
        re.I,
    ),
    "specifications": re.compile(
        r"\b(?:technical specification|specifications?|technical requirement|"
        r"capacity|voltage|power|dimensions?|tolerance|material|brand|model|"
        r"standard|rating|performance parameter)\b|"
        r"तकनीकी\s*(?:विनिर्देश|आवश्यकता)|क्षमता|वोल्टेज|शक्ति|आयाम|सामग्री|मानक",
        re.I,
    ),
    "scope": re.compile(
        r"\b(?:scope of work|scope of services|terms of reference|deliverables?|"
        r"work includes|services include|supply and installation|"
        r"to be executed|the contractor shall)\b|"
        r"कार्य\s+का\s+दायरा|कार्य\s+क्षेत्र|सेवा\s+का\s+दायरा|आपूर्ति|स्थापना|वितरण",
        re.I,
    ),
}


def _merge_specs(table_rows, ai_specs):
    """Normalize legacy table columns and prefer table citations for duplicates."""
    merged = []
    seen = set()
    for row in [*table_rows, *ai_specs]:
        spec = (TechnicalSpecification.model_validate(_normalize_spec_shape(row))
                if isinstance(row, dict) else row)
        key = (spec.component.strip().casefold(), tuple(sorted(spec.specs.items())))
        if key not in seen:
            seen.add(key)
            merged.append(spec)
    return merged


def _assess_inference_coverage(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_pages = [
        {
            **page,
            "page": int(page.get("page") or index),
            "text": str(page.get("text") or ""),
        }
        for index, page in enumerate(pages, start=1)
    ]
    text = "\n".join(str(page.get("text") or "") for page in normalized_pages)
    counts = {
        section: sum(1 for _ in pattern.finditer(text))
        for section, pattern in _INFERENCE_COVERAGE_PATTERNS.items()
    }
    result: Dict[str, Any] = {
        section: {"covered": count > 0, "signal_count": count}
        for section, count in counts.items()
    }
    try:
        from tender_extraction.eligibility import extract_structured_requirements
        terms = extract_structured_requirements(normalized_pages, document_id="coverage")
        rows = terms["eligibility_requirements"]
        exemptions = terms["exemptions"]
        verified_requirements = [
            row for row in rows
            if row.get("verification_status") == "source_verified"
        ]
        ambiguous_requirements = [
            row for row in rows
            if row.get("verification_status") == "review_required"
        ]
        unresolved_exemptions = [
            row for row in exemptions
            if row.get("status") in {"ambiguous", "conflict"}
        ]
        conflicting_requirements = [
            row for row in rows
            if row.get("verification_status") == "conflict"
        ]
        conflicting_exemptions = [
            row for row in exemptions
            if row.get("status") == "conflict"
        ]
        detected_text = bool(re.search(
            r"\b(?:turnover|experience|EMD|earnest money|past performance|"
            r"technical qualification|eligibility|exemption|relaxation|bidder)\b"
            r"|ईएमडी|टर्नओवर|पात्रता|अनुभव|छूट|शर्त",
            text,
            re.I,
        ))
        if counts["procurement"] == 0:
            status = "NOT_APPLICABLE"
        elif conflicting_requirements or conflicting_exemptions:
            status = "CONFLICTING"
        elif ambiguous_requirements or unresolved_exemptions:
            status = (
                "PARTIAL"
                if verified_requirements or exemptions
                else "AMBIGUOUS"
            )
        elif rows or exemptions:
            status = "VERIFIED"
        elif detected_text:
            status = "DETECTED_UNPARSED"
        else:
            status = "NOT_DETECTED"
        result["procurement"].update({
            "status": status,
            "detected_requirements": len(rows),
            "verified_requirements": len(verified_requirements),
            "missing_components": (
                ["contradictory_evidence"]
                if conflicting_requirements or conflicting_exemptions
                else ["unresolved_exemption"]
                if unresolved_exemptions
                else ["unverified_requirement"]
                if ambiguous_requirements
                else ["detected_but_unparsed"]
                if status == "DETECTED_UNPARSED"
                else []
            ),
        })
    except (ImportError, RuntimeError, TypeError, ValueError):
        result["procurement"].update({"status": "UNREADABLE", "missing_components": []})
    return result


def _build_inference_plan(
    coverage: Dict[str, Any],
    table_spec_count: int,
) -> Dict[str, Dict[str, str]]:
    procurement = coverage["procurement"]
    procurement_action = (
        "targeted_ai"
        if procurement.get("status") in {
            "PARTIAL", "AMBIGUOUS", "CONFLICTING", "DETECTED_UNPARSED"
        }
        else "skip"
    )
    specifications_action = (
        "deterministic"
        if table_spec_count > 0
        else (
            "targeted_ai"
            if coverage["specifications"]["covered"]
            else "skip"
        )
    )
    scope_action = (
        "targeted_ai"
        if coverage["scope"]["covered"]
        else "skip"
    )
    return {
        "procurement": {
            "action": procurement_action,
            "reason": "all_detected_requirements_verified" if procurement_action == "skip"
            else "unresolved_or_conflicting_source_evidence",
        },
        "technical_specifications": {
            "action": specifications_action,
            "reason": "table_rows_verified" if specifications_action == "deterministic"
            else "meaningful_specification_signals",
        },
        "scope": {
            "action": scope_action,
            "reason": "unstructured_scope_detected" if scope_action == "targeted_ai"
            else "no_supported_scope_signal",
        },
        "eligibility": {
            "action": procurement_action,
            "reason": "deterministic_eligibility_complete" if procurement_action == "skip"
            else "unresolved_eligibility_evidence",
        },
    }


def _validate_ingested_pages(pages: List[Dict[str, Any]], file_path: str) -> None:
    if (
        Path(file_path).suffix.lower() == ".pdf"
        and any(page.get("page_mode") in {"SCANNED_OR_PHOTO", "HYBRID"} for page in pages)
        and not any(str(page.get("text", "")).strip() for page in pages)
    ):
        raise RuntimeError(_SCANNED_PDF_OCR_ERROR)


def discover_document_topic(pages: list[dict]) -> str:
    """
    Read pages 1-5 to find the tender subject.
    Returns a topic string for targeted retrieval.
    """
    early_text = " ".join(p["text"] for p in pages[:5])
    # Extract the subject line — look for patterns like "for Procurement of X"
    patterns = [
        r"(?:procurement|supply|purchase|tender for)[^\n]{0,200}",
        r"(?:name of work|subject)[:\s]+([^\n]{10,150})",
        r"CHAPTER[\s\-]+\d+[^\n]*\n([^\n]{20,200})"
    ]
    for pat in patterns:
        m = re.search(pat, early_text, re.IGNORECASE)
        if m:
            return m.group(0)[:200]
    return early_text[:300]


def build_targeted_queries(topic: str) -> list[str]:
    """Build retrieval queries specific to what this tender is actually about."""
    return [
        topic,
        # Retrieval template focused on scope/spec sections.
        (
            "Find sections related to: Scope of Work, Technical Specifications, "
            "Equipment Specifications, System Requirements, Annexures containing technical data"
        ),
        f"{topic} scope of work work description project scope deliverables",
        f"{topic} technical specifications technical requirements system requirements",
        f"{topic} equipment specifications annexure specifications parameter value unit",
        # Keyword-heavy hybrid booster for BM25
        "scope work technical specifications requirements equipment system annexure",
        "schedule of requirements technical details features parameter value unit tolerance",
        "minimum maximum operating parameters compliance standard IS ASTM",
    ]


class TenderExtractionPipeline:
    """
    Full 6-stage extraction pipeline.

    Usage:
        pipeline = TenderExtractionPipeline()
        result = pipeline.run("dataset/globaltender1576.pdf", output_path="out.json")
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        force_reindex: bool = False,
        job_id: Optional[str] = None,
    ):
        self._retriever: Optional[HybridRetriever] = None
        self._persist_dir = persist_dir
        self._force_reindex = force_reindex
        self._job_id = job_id

    def _collection_name(self, path: Path) -> str:
        return f"tender_{self._job_id}" if self._job_id else path.stem

    def run(
        self,
        file_path: str,
        output_path: Optional[str] = None,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Run all 6 stages on a real document. Produces real JSON output.
        Raises RuntimeError if the LLM model is not available.
        
        Args:
            progress_callback: Optional callable(progress: int, message: str).
                               Called at each stage with 0-100 progress and a message.
        """
        def _update(pct: int, msg: str):
            if progress_callback:
                try:
                    progress_callback(pct, msg)
                except Exception:
                    pass
        overall_start = time.time()
        stage_latencies: Dict[str, float] = {}
        path = Path(file_path)
        logger.info("=" * 60)
        logger.info("TenderAudit -- Processing: %s (%.1f MB)",
                 path.name, path.stat().st_size / (1024 * 1024))
        logger.info("=" * 60)

        try:

            t0 = time.time()
            _update(5, "Ingesting document pages...")
            logger.info("[1/6] Ingesting document ...")
            pages = ingest_document(file_path)
            _validate_ingested_pages(pages, file_path)
            self.ingested_pages = pages
            stage_latencies["ingestion_ocr"] = time.time() - t0
            logger.info(
                "  Ingested: %d pages (%d text, %d OCR) in %.1fs",
                len(pages),
                sum(1 for p in pages if not p["is_ocr"]),
                sum(1 for p in pages if p["is_ocr"]),
                time.time() - t0,
            )

            processing_start = time.time()
            t0 = time.time()
            _update(20, "Extracting tables...")
            logger.info("[2/6] Extracting tables ...")
            tables = []
            table_specs = []
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                tables = extract_tables(file_path, pages=pages)
            elif suffix == ".docx":
                tables = extract_docx_tables(file_path)
            elif suffix in {".jpg", ".jpeg", ".png"}:
                tables = extract_image_tables(file_path)

            if tables:
                for table in tables:
                    table_specs.extend(parse_table_to_specs(table))
                logger.info(
                    "  Found: %d tables, %d table-specs in %.1fs",
                    len(tables), len(table_specs), time.time() - t0,
                )
            else:
                logger.info("  Found: 0 tables in %.1fs", time.time() - t0)

            # Free the optional vision model before retrieval on memory-limited GPUs.
            release_multimodal_model()

            t0 = time.time()
            use_semantic = len(pages) <= 10
            _update(35, "Chunking document text...")
            logger.info("[3/6] Creating chunks ...")
            logger.info("  Semantic chunking: %s", "enabled" if use_semantic else "disabled for long document")
            chunks = create_chunks(pages, tables, use_semantic=use_semantic)
            logger.info("  Created: %d chunks in %.1fs", len(chunks), time.time() - t0)

            if not chunks:
                logger.warning("No chunks created. Returning empty result.")
                stage_latencies["chunking_retrieval"] = time.time() - processing_start
                return _empty_result(output_path, stage_latencies)

            t0 = time.time()
            if output_path:
                chunks_path = Path(output_path).with_name(f"{Path(output_path).stem}_chunks.json")
                with open(chunks_path, "w", encoding="utf-8") as f:
                    json.dump([c.model_dump() for c in chunks], f, indent=2, ensure_ascii=False)
                logger.info("Chunks saved to: %s", chunks_path)

            from tender_extraction.notice_ai import extract_notice, supports_notice
            compact_notice = suffix == ".pdf" and supports_notice(pages)
            coverage = _assess_inference_coverage(pages)
            inference_plan = _build_inference_plan(coverage, len(table_specs))
            topic = discover_document_topic(pages)
            targeted_queries = build_targeted_queries(topic)
            spec_queries = (
                [expand_query(targeted_queries[index]) for index in (0, 1, 3)]
                if inference_plan["technical_specifications"]["action"] == "targeted_ai"
                and not compact_notice
                else []
            )
            scope_queries = (
                [
                    expand_query("detailed scope of work tasks deliverables"),
                    expand_query("project completion schedule milestones timeline"),
                ]
                if inference_plan["scope"]["action"] == "targeted_ai"
                and not compact_notice
                else []
            )
            needs_retrieval = bool(
                spec_queries
                or scope_queries
                or compact_notice
                or inference_plan["procurement"]["action"] == "targeted_ai"
            )
            spec_chunks: List[Dict[str, Any]] = []
            scope_chunks: List[Dict[str, Any]] = []
            procurement_chunks: List[Dict[str, Any]] = []
            if needs_retrieval:
                _update(45, "Building retrieval index (Parent-Child)...")
                logger.info("[4/6] Building retrieval index + querying ...")
                self._retriever = HybridRetriever(persist_dir=self._persist_dir)
                collection_name = self._collection_name(path)
                self._retriever.build_index(
                    chunks,
                    collection_name=collection_name,
                    force_rebuild=self._force_reindex,
                )
                spec_chunks = self._multi_query_retrieve(
                    spec_queries, top_k=10, mode="spec"
                ) if spec_queries else []
                scope_chunks = self._multi_query_retrieve(
                    scope_queries, top_k=10, mode="scope"
                ) if scope_queries else []
            else:
                logger.info("[4/6] Retrieval skipped: deterministic coverage complete")
            procurement_query = expand_query(
                "EMD earnest money deposit धरोहर राशि प्रतिभूति annual turnover "
                "टर्नओवर eligibility experience पात्रता अनुभव submission deadline "
                "अंतिम तिथि MSE exemption"
            )
            if compact_notice:
                procurement_query += " कार्य सेवा प्रमाण पत्र पंजीकरण तकनीकी आपूर्ति निरस्त scope certification"
            needs_procurement = (
                compact_notice
                or (
                    needs_retrieval
                    and inference_plan["procurement"]["action"] == "targeted_ai"
                )
            )
            procurement_hits = (
                self._multi_query_retrieve(
                    [procurement_query], top_k=12, mode="procurement"
                )
                if needs_procurement else []
            )
            procurement_chunks = []
            if needs_procurement:
                early_chunks = sorted(
                    (
                        chunk
                        for chunk in chunks
                        if 1 <= chunk.metadata.page <= 3
                    ),
                    key=lambda chunk: chunk.metadata.page,
                )
                retrieval_priority = max(
                    (float(hit.get("score", 0.0)) for hit in procurement_hits),
                    default=0.0,
                ) + 1.0
                seen_procurement_ids = set()
                for hit in [
                    *(
                        {"chunk": chunk, "score": retrieval_priority}
                        for chunk in early_chunks
                    ),
                    *procurement_hits,
                ]:
                    chunk_id = hit["chunk"].chunk_id
                    if chunk_id not in seen_procurement_ids:
                        seen_procurement_ids.add(chunk_id)
                        procurement_chunks.append(hit)

            logger.info(
                "  Retrieved: %d spec, %d scope, %d procurement chunks in %.1fs",
                len(spec_chunks), len(scope_chunks), len(procurement_chunks),
                time.time() - t0,
            )
            stage_latencies["chunking_retrieval"] = time.time() - processing_start

            t0 = time.time()
            _update(60, "Analyzing bid requirements…")
            logger.info("[5/6] Running local LLM extraction sequentially ...")

            llm_specs = []
            llm_scope = {"summary": "NOT_FOUND", "deliverables": [], "exclusions": [], "locations": [], "references": []}
            llm_proc = {}

            procurement_error = None
            section_errors = []
            selected_clauses = {}
            generation_requested = bool(
                compact_notice
                or procurement_chunks
                or spec_chunks
                or scope_chunks
            )
            backend = resolve_llm_backend() if generation_requested else "not_required"
            combined_hits = []
            seen_combined_ids = set()
            for hit in sorted(
                [*spec_chunks, *scope_chunks],
                key=lambda item: float(item.get("score", 0.0)),
                reverse=True,
            ):
                chunk_id = hit["chunk"].chunk_id
                if chunk_id not in seen_combined_ids:
                    seen_combined_ids.add(chunk_id)
                    combined_hits.append(hit)

            with collect_llm_telemetry(backend) as llm_telemetry:
                _update(62, "LLM extracting procurement and compliance terms...")
                if compact_notice:
                    _update(70, "Selecting cited notice clauses…")
                    try:
                        llm_proc, llm_specs, llm_scope, selected_clauses = extract_notice(
                            procurement_chunks
                        )
                    except ValueError as exc:
                        procurement_error = exc
                        logger.warning(
                            "Notice selection failed validation: %s",
                            type(exc).__name__,
                        )
                else:
                    if procurement_chunks:
                        try:
                            llm_proc = extract_procurement_details(
                                procurement_chunks, topic
                            )
                        except ValueError as exc:
                            # Keep independently detected PDF rows on malformed output.
                            procurement_error = exc
                            logger.warning(
                                "Procurement response failed validation: %s",
                                type(exc).__name__,
                            )

                    has_specs = bool(spec_chunks)
                    has_scope = bool(scope_chunks)
                    if has_specs and has_scope:
                        _update(76, "LLM extracting specifications and scope...")
                        try:
                            llm_specs, llm_scope = extract_specifications_and_scope(
                                combined_hits, topic
                            )
                        except TimeoutError:
                            section_errors.extend([
                                "Technical specifications could not be validated. "
                                "Check the source PDF.",
                                "Scope of work could not be validated. Check the source PDF.",
                            ])
                        except ValueError as exc:
                            logger.warning(
                                "Combined specification/scope validation failed: %s",
                                type(exc).__name__,
                            )
                            section_errors.extend([
                                "Combined technical specification and scope extraction "
                                "failed validation; separate retries were skipped.",
                            ])
                    elif has_specs:
                        _update(76, "LLM extracting technical specifications...")
                        try:
                            llm_specs = extract_specifications(spec_chunks, topic)
                        except (TimeoutError, ValueError) as exc:
                            logger.warning("Specification validation failed: %s", exc)
                            section_errors.append(
                                "Technical specifications could not be validated. "
                                "Check the source PDF."
                            )
                    elif has_scope:
                        _update(86, "LLM extracting scope of work...")
                        try:
                            llm_scope = extract_scope_of_work(scope_chunks, topic)
                        except (TimeoutError, ValueError) as exc:
                            logger.warning("Scope validation failed: %s", exc)
                            section_errors.append(
                                "Scope of work could not be validated. Check the source PDF."
                            )
            stage_latencies["extraction"] = time.time() - t0
            selected_source_ids = sorted({
                hit["chunk"].chunk_id
                for hit in [*procurement_chunks, *spec_chunks, *scope_chunks]
            })
            llm_calls = llm_telemetry["calls"]
            token_counts_available = bool(llm_calls) and all(
                call["prompt_tokens"] is not None
                and call["completion_tokens"] is not None
                for call in llm_calls
            )
            inference_plan = {
                "coverage": coverage,
                "decisions": _build_inference_plan(coverage, len(table_specs)),
                "compact_notice": compact_notice,
                "requested_sections": [
                    section
                    for section, hits in (
                        ("procurement", procurement_chunks),
                        ("specifications", spec_chunks),
                        ("scope", scope_chunks),
                    )
                    if hits
                ],
                "selected_source_ids": selected_source_ids,
                "generation_call_count": len(llm_calls),
            }
            llm_telemetry_summary = {
                "backend": llm_telemetry["backend"],
                "calls": llm_calls,
                "prompt_tokens": (
                    sum(call["prompt_tokens"] for call in llm_calls)
                    if token_counts_available else None
                ),
                "completion_tokens": (
                    sum(call["completion_tokens"] for call in llm_calls)
                    if token_counts_available else None
                ),
                "native_token_counts_available": token_counts_available,
            }

            all_specs = table_specs + llm_specs
            logger.info(
                "  Extracted: %d specs (%d table + %d LLM), %d deliverables in %.1fs",
                len(all_specs), len(table_specs), len(llm_specs),
                len(llm_scope.get("deliverables", [])), time.time() - t0,
            )

            t0 = time.time()
            _update(90, "Validating and grounding extractions...")
            logger.info("[6/6] Validating and grounding ...")

            raw_result = {
                "technical_specifications": llm_specs,
                "scope_of_work": llm_scope,
                **llm_proc,
            }

            all_source_chunks = spec_chunks + scope_chunks + procurement_chunks
            validated = validate_extractions(
                raw_result,
                all_source_chunks,
                require_selected_chunk_id=True,
            )

            from tender_extraction.evidence import reconcile_pdf

            result_model = reconcile_pdf(validate_schema(validated), pages, file_path)
            if table_specs:
                result_model.technical_specifications = _merge_specs(
                    table_specs, result_model.technical_specifications
                )
            for note in validated.get("review_notes", []):
                if note not in result_model.review_notes:
                    result_model.review_notes.append(note)
            if section_errors:
                result_model.review_notes.extend(section_errors)
            if procurement_error:
                if not result_model.evidence:
                    raise procurement_error
                result_model.review_notes.append(
                    "AI procurement extraction failed validation. Only detected PDF rows are shown for bid terms."
                )
            if getattr(self._retriever, "lexical_only", False) is True:
                result_model.review_notes.append(
                    "Embedding weights unavailable. AI extraction used BM25 keyword retrieval only."
                )
            if selected_clauses:
                result_model.review_notes.append(
                    "Qwen selected excerpts from the Hindi notice. Verify their scope and any alternate clauses. "
                    "Amounts and dates come from the PDF evidence."
                )
            final_result = result_model.model_dump()
            final_result["inference_plan"] = inference_plan
            final_result["llm_telemetry"] = llm_telemetry_summary
            if selected_clauses:
                final_result["selected_clauses"] = selected_clauses
            stage_latencies["validation"] = time.time() - t0
            final_result["stage_latencies_seconds"] = stage_latencies
            if (
                section_errors
                or procurement_error
                or any(
                    "citation" in str(note).lower()
                    for note in validated.get("review_notes", [])
                )
            ):
                final_result["incomplete_ai_sections"] = True

            logger.info("  Validation complete in %.1fs", time.time() - t0)

            elapsed = time.time() - overall_start
            n_specs = len(final_result.get("technical_specifications", []))
            n_deliverables = len(final_result.get("scope_of_work", {}).get("deliverables", []))
            n_excl = len(final_result.get("scope_of_work", {}).get("exclusions", []))
            acc_score = final_result.get("accuracy_score", 0.0)

            logger.info("=" * 60)
            logger.info("DONE in %.1fs", elapsed)
            logger.info("  Specs:       %d", n_specs)
            logger.info("  Deliverables:%d", n_deliverables)
            logger.info("  Exclusions:  %d", n_excl)
            logger.info("  Accuracy:    %.2f%%", acc_score)
            logger.info("=" * 60)

            if output_path:
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(final_result, f, indent=2, ensure_ascii=False)
                logger.info("Output written to: %s", output_path)

            return final_result
        finally:
            if self._retriever is not None:
                self._retriever.close()
                self._retriever = None

    def _multi_query_retrieve(
        self,
        queries: List[str],
        top_k: int = 10,
        is_spec: bool = False,
        mode: str = "generic",
    ) -> List[Dict[str, Any]]:
        """
        Run multiple retrieval queries and deduplicate by chunk_id.
        Different query phrasings hit different BM25 keyword matches.
        Per-query reranking is disabled because results are fused by score below.
        """
        seen_ids = set()
        results = []

        for query in queries:
            if is_spec or mode == "spec":
                hits = self._retriever.retrieve_spec_chunks(
                    query, top_k=top_k, rerank=False
                )
            elif mode == "scope":
                hits = self._retriever.retrieve_scope_chunks(
                    query, top_k=top_k, rerank=False
                )
            else:
                hits = self._retriever.retrieve(
                    query, top_k=top_k, rerank=False
                )
            for hit in hits:
                chunk_id = hit["chunk"].chunk_id
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    results.append(hit)

        results.sort(key=lambda hit: hit["score"], reverse=True)
        return results[:top_k]


def _empty_result(
    output_path: Optional[str] = None,
    stage_latencies_seconds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Schema-compliant empty result."""
    result = ExtractionResult().model_dump()
    result["stage_latencies_seconds"] = stage_latencies_seconds
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="tender_extraction",
        description="TenderAudit -- Extract technical specs and scope from tender documents",
    )
    parser.add_argument("file", help="Path to tender document (PDF, DOCX, JPG, PNG)")
    parser.add_argument("--output", "-o", default=None, help="JSON output path (default: stdout)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show pipeline log messages alongside the progress bar")
    parser.add_argument("--reindex", action="store_true", help="Force re-indexing of the vector store")

    args = parser.parse_args()

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    app_level = logging.INFO if args.verbose else logging.ERROR
    logging.basicConfig(
        level=logging.WARNING,          # root logger quiet by default
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("tender_extraction").setLevel(app_level)

    _SUPPRESS = ("pdfminer", "pdfplumber", "PIL", "urllib3", "httpx",
                 "sentence_transformers", "transformers", "torch",
                 "huggingface_hub", "filelock")
    for _name in list(logging.Logger.manager.loggerDict.keys()):
        if any(_name.startswith(p) for p in _SUPPRESS):
            logging.getLogger(_name).setLevel(logging.ERROR)

    try:
        from transformers.utils import logging as _hf_logging
        _hf_logging.set_verbosity_error()
    except Exception:
        pass

    warnings.filterwarnings(
        "ignore",
        message=r"Warning: You are sending unauthenticated requests to the HF Hub.*",
    )
    warnings.filterwarnings("ignore", module=r"huggingface_hub\.utils\._http")

    pipeline = TenderExtractionPipeline(force_reindex=args.reindex)

    try:
        from tqdm import tqdm as _tqdm
        _has_tqdm = True
    except ImportError:
        _has_tqdm = False

    try:
        if _has_tqdm:
            bar = _tqdm(
                total=100,
                desc="Starting",
                unit="%",
                ncols=80,
                bar_format="{desc:<35} {percentage:3.0f}%|{bar}| {elapsed}<{remaining}",
                file=sys.stderr,
                colour="green",
            )
            _last = [0]

            def _progress_cb(pct: int, msg: str):
                inc = max(0, pct - _last[0])
                if inc:
                    bar.update(inc)
                    _last[0] = pct
                bar.set_description(msg[:33])

            with open(os.devnull, "w", encoding="utf-8") as _sink:
                with contextlib.redirect_stdout(_sink):
                    result = pipeline.run(args.file, args.output, progress_callback=_progress_cb)

            remaining = 100 - _last[0]
            if remaining:
                bar.update(remaining)
            bar.set_description("Done")
            bar.close()
        else:
            with open(os.devnull, "w", encoding="utf-8") as _sink:
                with contextlib.redirect_stdout(_sink):
                    result = pipeline.run(args.file, args.output)

        final = result
        n_specs = len(final.get("technical_specifications", []))
        scope = final.get("scope_of_work", {})
        n_del = len(scope.get("deliverables", []))
        n_excl = len(scope.get("exclusions", []))
        acc = final.get("accuracy_score", 0.0)
        print(
            f"\n  Specs: {n_specs}   Deliverables: {n_del}   Exclusions: {n_excl}   "
            f"Accuracy: {acc:.1f}%",
            file=sys.stderr,
        )
        if args.output:
            print(f"  Output: {args.output}", file=sys.stderr)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))

    except FileNotFoundError as exc:
        print(f"Error: File not found — {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
