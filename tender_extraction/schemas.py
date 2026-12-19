"""
schemas.py — Pydantic v2 models with strict validation.

Output schema matches the recommended tender extraction format:
  technical_specifications: list of component + specs-dict + source + confidence
  scope_of_work: summary + deliverables + exclusions + locations + references
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

PermissionStatus = Literal[
    "not_stated", "allowed", "not_allowed", "conditional", "ambiguous", "conflict"
]


class StrictTenderModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class SourceCitation(StrictTenderModel):
    """Where in the document an extraction came from."""
    chunk_id: str = Field(default="NOT_FOUND", description="ID of the source chunk")
    page: int = Field(default=0, description="1-based page number")
    clause: str = Field(default="NOT_FOUND", description="Clause or section number (e.g. '3.1.2')")
    exact_text: str = Field(
        default="NOT_FOUND",
        description="Verbatim quote from the source chunk",
    )
    bbox: Optional[List[float]] = Field(
        default=None,
        description="PDF-coordinate bounds [x0, y0, x1, y1] when available",
    )


class TechnicalSpecification(StrictTenderModel):
    """
    A single extracted technical specification.

    `component` is the name of the part/system/material.
    `specs` is a flat dict of parameter → value-with-units, e.g.
        {"capacity": "10 TR", "power_supply": "415 V 3-phase 50 Hz"}.
    `confidence` is a 0-1 float set by the grounding verifier.
    """
    component: str
    specs: Dict[str, str] = Field(default_factory=dict)
    source: SourceCitation = Field(default_factory=SourceCitation)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("component")
    @classmethod
    def component_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("component cannot be empty or whitespace")
        return v.strip()


class ScopeOfWork(StrictTenderModel):
    """
    Complete scope-of-work section.

    `summary`     — concise description (≤120 words).
    `deliverables`— list of deliverable strings.
    `exclusions`  — list of items explicitly NOT in scope.
    `locations`   — site/building locations mentioned.
    `references`  — clause/page references cited in the scope section.
    """
    summary: str = Field(default="NOT_FOUND")
    deliverables: List[str] = Field(default_factory=list)
    exclusions: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    references: List[str] = Field(default_factory=list)


class TenderMetadata(StrictTenderModel):
    """Core bid metadata from procurement notices (GeM / RFP / NIT)."""
    tender_id: Optional[str] = Field(default=None, description="Tender/Bid ID e.g. GEM/2026/B/...")
    published_date: Optional[str] = Field(default=None, description="Publication or start date")
    submission_deadline: Optional[str] = Field(default=None, description="Bid end date and time")
    bid_opening_date: Optional[str] = Field(default=None, description="Technical opening date and time")
    bid_validity_days: Optional[int] = Field(default=None, description="Validity period in days")
    issuing_authority: Optional[str] = Field(default=None, description="Procuring organization or buyer")
    department_or_ministry: Optional[str] = Field(default=None, description="Department or ministry name")
    buyer: Optional[str] = Field(default=None, description="Purchasing buyer or beneficiary office")
    tender_description: Optional[str] = Field(default=None, description="Item or service category description")
    ministry: Optional[str] = Field(default=None, description="Ministry or state name")
    department: Optional[str] = Field(default=None, description="Department name")
    organization: Optional[str] = Field(default=None, description="Organization name")
    is_corrigendum: bool = Field(default=False, description="Whether this document is a corrigendum/amendment")
    base_tender_id: Optional[str] = Field(default=None, description="Original tender ID if corrigendum")
    beneficiary: Optional[str] = Field(default=None, description="Named beneficiary office for EMD/performance security")
    source: Optional[SourceCitation] = Field(default=None, description="Citation for the tender metadata")


class EMDAndExemptions(StrictTenderModel):
    """Earnest Money Deposit (EMD) and statutory exemption terms."""
    emd_required: Optional[bool] = Field(default=None, description="Whether EMD is required, or null when unstated")
    emd_amount: Optional[float] = Field(default=None, description="EMD amount in tender currency")
    currency: str = Field(default="INR", description="Currency symbol/code")
    epbg_percentage: Optional[float] = Field(default=None, description="Performance bank guarantee %")
    epbg_months: Optional[int] = Field(default=None, description="Performance security validity in months")
    mse_exemption_allowed: Optional[bool] = Field(default=None, description="Whether MSE/Udyam is exempt from EMD; null when unknown")
    startup_exemption_allowed: Optional[bool] = Field(default=None, description="Whether Startups are exempt from EMD; null when unknown")
    mse_exemption_status: Optional[PermissionStatus] = None
    startup_exemption_status: Optional[PermissionStatus] = None
    exemption_conditions: List[str] = Field(default_factory=list, description="Specific terms for EMD exemption")
    source: Optional[SourceCitation] = Field(default=None, description="Citation for EMD and exemption terms")


class EligibilityCriteria(StrictTenderModel):
    """Financial, experience, and regulatory qualification criteria."""
    min_avg_annual_turnover: Optional[float] = Field(default=None, description="Minimum average annual turnover")
    turnover_years: Optional[int] = Field(default=None, description="Number of financial years considered")
    mse_turnover_relaxation: Optional[bool] = Field(default=None, description="Turnover criteria relaxed for MSEs; null when unknown")
    mse_turnover_relaxation_status: Optional[PermissionStatus] = None
    min_experience_years: Optional[int] = Field(default=None, description="Past operational experience years")
    similar_work_criteria: List[str] = Field(default_factory=list, description="Past experience requirements")
    mse_experience_relaxation: Optional[bool] = Field(default=None, description="Experience criteria relaxed for MSEs; null when unknown")
    mse_experience_relaxation_status: Optional[PermissionStatus] = None
    required_certifications: List[str] = Field(default_factory=list, description="Mandatory certifications")
    source: Optional[SourceCitation] = Field(default=None, description="Citation for eligibility criteria")


class BOQLineItem(StrictTenderModel):
    """Bill of Quantities / Schedule of Requirements item."""
    item_name: str = Field(description="Name or title of the item/service")
    category: Optional[str] = Field(default=None, description="Category or classification")
    quantity: Optional[float] = Field(default=None, description="Numeric quantity")
    unit: Optional[str] = Field(default=None, description="Unit of measurement (Nos, MT, Hours, etc.)")
    key_specs: Dict[str, str] = Field(default_factory=dict, description="Key parameters and values")
    delivery_timeline_days: Optional[int] = Field(default=None, description="Execution timeline in days")
    option_clause_pct: Optional[float] = Field(default=None, description="Permissible variation % e.g. 25%")
    source: Optional[SourceCitation] = Field(default=None, description="Citation for the BOQ item")


class DeliveryLocation(StrictTenderModel):
    """Consignee destination and reporting location."""
    location_name: Optional[str] = Field(default=None, description="Consignee or site name")
    city: Optional[str] = Field(default=None, description="City")
    district: Optional[str] = Field(default=None, description="District")
    state: Optional[str] = Field(default=None, description="State/Union Territory")
    quantity: Optional[float] = Field(default=None, description="Allocated quantity for this location")
    source: Optional[SourceCitation] = Field(default=None, description="Citation for the delivery location")


class ComplianceRedFlag(StrictTenderModel):
    """Disqualification risk or stringent compliance requirement."""
    clause_title: str = Field(description="Short title of the requirement")
    severity: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="Risk severity level")
    description: str = Field(description="Details of the red flag or disqualification risk")
    source: Optional[SourceCitation] = Field(default=None, description="Citation pointing to clause/page")


class FieldEvidence(StrictTenderModel):
    field: str
    value: str | int | float | bool
    source: SourceCitation
    calculation: Optional[str] = None
    top: Optional[float] = None
    height: Optional[float] = None
    conflict: bool = False
    ocr: bool = False


class ExtractionResult(StrictTenderModel):
    """Top-level output of the entire pipeline."""
    technical_specifications: List[TechnicalSpecification] = Field(default_factory=list)
    scope_of_work: ScopeOfWork = Field(default_factory=ScopeOfWork)
    evidence: List[FieldEvidence] = Field(default_factory=list)
    review_notes: List[str] = Field(default_factory=list)
    accuracy_score: float = Field(default=0.0, description="Overall grounding score 0-100")

    metadata: Optional[TenderMetadata] = None
    emd_and_exemptions: Optional[EMDAndExemptions] = None
    eligibility_criteria: Optional[EligibilityCriteria] = None
    boq_items: List[BOQLineItem] = Field(default_factory=list)
    delivery_locations: List[DeliveryLocation] = Field(default_factory=list)
    compliance_red_flags: List[ComplianceRedFlag] = Field(default_factory=list)
    # Batch C: structured complex-eligibility payload (additive, backward compatible).
    eligibility_requirements: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured complex requirements (OR/AND alternatives, windows, turnover bases)",
    )
    exemptions: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Clause-scoped MSME/Startup exemption records with explicit statuses",
    )
    checklist_items: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Mandatory-document checklist entries with citations",
    )
    stage_latencies_seconds: Optional[Dict[str, float]] = None


class ProcurementExtraction(StrictTenderModel):
    """Top-level payload returned by the procurement extraction prompt."""
    metadata: Optional[TenderMetadata] = None
    emd_and_exemptions: Optional[EMDAndExemptions] = None
    eligibility_criteria: Optional[EligibilityCriteria] = None
    boq_items: List[BOQLineItem] = Field(default_factory=list)
    delivery_locations: List[DeliveryLocation] = Field(default_factory=list)
    compliance_red_flags: List[ComplianceRedFlag] = Field(default_factory=list)


class ChunkMetadata(BaseModel):
    """Metadata attached to every chunk."""
    section: str = Field(default="Unknown")
    parent_section: str = Field(default="Unknown")
    chunk_type: str = Field(default="paragraph")   # table | paragraph | list | image_ocr
    page: int = Field(default=0)
    table_id: Optional[str] = Field(default=None)
    bbox: Optional[List[float]] = Field(default=None)


class Chunk(BaseModel):
    """A single chunk produced by the chunking stage."""
    chunk_id: str
    text: str
    metadata: ChunkMetadata


if __name__ == "__main__":
    import sys

    spec = TechnicalSpecification(
        component="HVAC Unit",
        specs={"capacity": "10 TR", "power_supply": "415 V 3-phase 50 Hz"},
        source=SourceCitation(chunk_id="chunk_001", page=5, clause="3.2"),
        confidence=0.94,
    )
    assert spec.component == "HVAC Unit"
    assert spec.specs["capacity"] == "10 TR"
    print("Test 1 passed: valid TechnicalSpecification")

    scope = ScopeOfWork(
        summary="Supply and install 10 HVAC units.",
        deliverables=["Supply of 10 HVAC units", "Commissioning"],
        exclusions=["Civil works not included"],
        locations=["Designated delivery site"],
        references=["Clause 2, pages 4-6"],
    )
    assert scope.exclusions[0] == "Civil works not included"
    print("Test 2 passed: valid ScopeOfWork")

    try:
        bad = TechnicalSpecification(component="   ", specs={})
        print("Test 3 FAILED: should have raised ValidationError")
        sys.exit(1)
    except Exception:
        print("Test 3 passed: empty component rejected")


    result = ExtractionResult(
        technical_specifications=[spec],
        scope_of_work=ScopeOfWork(
            summary="Install and commission HVAC units",
            deliverables=["Site prep", "Supply and installation"],
            exclusions=["Civil work"],
            locations=["Designated delivery site"],
            references=["Clause 2"],
        ),
        accuracy_score=95.5,
    )
    data = result.model_dump()
    assert len(data["technical_specifications"]) == 1
    assert data["scope_of_work"]["deliverables"][0] == "Site prep"
    assert data["accuracy_score"] == 95.5
    print("Test 4 passed: full ExtractionResult round-trip")

    print("\nAll schema tests passed.")
