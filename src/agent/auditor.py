"""Multi-Clause Fintech Contract Compliance Auditor with Fail-Closed Obligation Registry."""

import logging
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.nodes import get_llm, get_vector_store
from src.agent.prompts import CLAUSE_DECOMPOSER_PROMPT, CONTRACT_AUDITOR_PROMPT
from src.agent.registry import extract_durations, extract_percentages, get_obligation_registry
from src.agent.verifier import normalize_statutory_text, verify_citation_quote
from src.config import settings
from src.schemas import (
    AuditFindingStatus,
    CitationVerificationStatus,
    ClauseAuditItem,
    ContractAuditReport,
)

logger = logging.getLogger(__name__)

# Dynamic link to structured, version-controlled obligation registry
_registry = get_obligation_registry()
REGULATORY_OBLIGATION_REGISTRY = _registry.get_all_obligations()

_COOLING_OFF_TERM_RE = re.compile(r"\b(?:cooling[- ]?off|look[- ]?up)\b", re.I)
_EXIT_PENALTY_RE = re.compile(r"\b(?:foreclosure|prepayment|pre-payment|exit|penalty|penal|processing)\b", re.I)


def _sanitize_page_number(page: Any) -> Optional[int]:
    """Return a positive integer page number or None when unpaginated/invalid."""
    if isinstance(page, int) and not isinstance(page, bool) and page > 0:
        return page
    return None


def _find_matching_parent(verbatim_rule: str, parents: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return the first active parent containing the verified statutory quote."""
    norm_rule = normalize_statutory_text(verbatim_rule)
    if not norm_rule:
        return None
    for parent in parents:
        if norm_rule in normalize_statutory_text(parent.get("text", "")):
            return parent
    for parent in parents:
        if verify_citation_quote(verbatim_rule, [parent]):
            return parent
    return None


def _split_contract_segment(segment: str) -> List[str]:
    """Split coordination boundaries while keeping cooling-off + exit penalty conditions paired."""
    parts = re.split(
        r",?\s+(?:and\s+)?(?:agrees|consents|undertakes)\s+to\s+"
        r"|,?\s+and\s+(?:imposes|requires|demands)\s+"
        r"|,?\s+and(?=\s+(?:the\s+)?(?:DLA|RE|lender|app|provider)\s+(?:may|shall|must|can|will)\b)",
        segment.strip(),
        flags=re.IGNORECASE,
    )
    if len(parts) > 1:
        return parts

    # Split "subject to" only when it does not attach a fee/penalty condition to cooling-off.
    subject_match = re.search(r",?\s+(?:and\s+is\s+)?subject\s+to\s+", segment, flags=re.IGNORECASE)
    if subject_match:
        left = segment[:subject_match.start()].strip()
        right = segment[subject_match.end():].strip()
        if not (_COOLING_OFF_TERM_RE.search(left) and _EXIT_PENALTY_RE.search(right)):
            return [left, right]
    return [segment]


def decompose_contract_clauses(contract_text: str) -> List[str]:
    """Decompose drafted contract paragraphs into distinct atomic legal obligations."""
    if not contract_text or not contract_text.strip():
        return []

    llm = get_llm(settings.FAST_LLM_MODEL, temperature=0.0)
    if llm:
        messages = [
            SystemMessage(content=CLAUSE_DECOMPOSER_PROMPT),
            HumanMessage(content=f"Drafted Contract Text to decompose:\n{contract_text}"),
        ]
        try:
            resp = llm.invoke(messages)
            raw_text = resp.content if isinstance(resp.content, str) else ""
            raw_lines = [line.strip().lstrip("1234567890.-*•) ") for line in raw_text.split("\n") if line.strip()]
            obligations = [line for line in raw_lines if len(line.split()) >= 3]
            if len(obligations) >= 2 or (len(obligations) == 1 and ";" not in contract_text and "\n" not in contract_text):
                return obligations[:5]
        except Exception as e:
            logger.warning("Clause decomposition LLM call failed: %s", e)

    # Deterministic fallback clause decomposition across semicolons, newlines, and period sentences
    raw_parts = re.split(
        r"[;\n]+|(?<!\d)(?<!\be\.g)(?<!\bi\.e)(?<!\bRs)\.(?!\d)\s+",
        contract_text.strip(),
    )
    obligations: List[str] = []
    for part in raw_parts:
        if not part.strip():
            continue
        for subpart in _split_contract_segment(part):
            subpart_clean = subpart.strip().rstrip(".")
            if len(subpart_clean.split()) >= 3:
                obligations.append(subpart_clean)

    return obligations[:5] if obligations else [contract_text.strip()]


def audit_contract_obligation(
    obligation: str,
    retrieved_parents: List[Dict[str, Any]],
    as_of_date: Optional[str] = None,
) -> ClauseAuditItem:
    """
    Evaluate an atomic contract obligation against the RBI Obligation Registry and retrieved context.
    Enforces FAIL-CLOSED logic: never returns PASS / COMPLIANT without deterministically verified evidence.
    """
    # Step 1: Match against the Version-Controlled RBI Obligation Registry
    reg_eval = _registry.evaluate_clause(obligation, as_of_date=as_of_date)
    if reg_eval:
        return ClauseAuditItem(
            obligation_id=reg_eval["obligation_id"],
            contract_excerpt=obligation,
            compliance_status=reg_eval.get("status", "FAIL"),
            regulatory_source=reg_eval["circular_name"],
            applicable_clause=reg_eval["clause"],
            violated_clause=reg_eval["clause"],
            page_number=_sanitize_page_number(reg_eval.get("page_number")),
            source_location=reg_eval["clause"],
            verbatim_rbi_rule=reg_eval["statutory_rule"],
            remediation_advice=reg_eval["remediation_advice"],
            risk_level=reg_eval.get("risk_level", "HIGH"),
            verification_status="VERIFIED",
        )

    active_parents = [
        p for p in (retrieved_parents or [])
        if p.get("document_status", "ACTIVE") not in ("SUPERSEDED", "REPEALED")
    ]

    # Step 2: If active context exists and LLM is available, invoke structured auditor + verify quote
    llm = get_llm(settings.SYNTHESIS_LLM_MODEL, temperature=0.0, max_tokens=1024) if active_parents else None
    if llm and active_parents:
        context_str = "\n\n".join([
            f"=== Document ID: {p.get('document_id')} | Circular: {p.get('circular_name')} | "
            f"Clause: {p.get('section_clause')} | Page: {p.get('page_number')} | "
            f"Location: {p.get('source_location')} ===\n{p.get('text')}"
            for p in active_parents
        ])
        messages = [
            SystemMessage(content=CONTRACT_AUDITOR_PROMPT),
            HumanMessage(content=f"Contract Obligation:\n{obligation}\n\nRBI Regulations:\n{context_str}"),
        ]
        try:
            structured_llm = llm.with_structured_output(ClauseAuditItem)
            item: ClauseAuditItem = structured_llm.invoke(messages)
            item.contract_excerpt = obligation

            quote_text = (item.verbatim_rbi_rule or "").strip()
            matched_parent = _find_matching_parent(quote_text, active_parents) if quote_text else None
            quote_verified = bool(quote_text and matched_parent and verify_citation_quote(quote_text, [matched_parent]))

            if quote_verified and matched_parent is not None:
                item.verification_status = "VERIFIED"
                item.regulatory_source = matched_parent.get("circular_name") or item.regulatory_source
                item.applicable_clause = item.applicable_clause or matched_parent.get("section_clause")
                item.source_location = item.source_location or matched_parent.get("source_location")
                parent_page = _sanitize_page_number(matched_parent.get("page_number"))
                item.page_number = parent_page if parent_page is not None else None
                if item.compliance_status in ("NON_COMPLIANT", "FAIL") and not item.violated_clause:
                    item.violated_clause = item.applicable_clause
                return item

            # Unverified LLM rule or missing quote -> strict fail-closed downgrade
            item.verification_status = "UNVERIFIED" if quote_text else "INSUFFICIENT_EVIDENCE"
            item.verbatim_rbi_rule = None
            item.page_number = None
            item.compliance_status = "REVIEW_REQUIRED"
            if item.risk_level == "LOW":
                item.risk_level = "MEDIUM"
            if not item.remediation_advice:
                item.remediation_advice = (
                    "Manual compliance review required: cited statutory text could not be "
                    "deterministically verified against active RBI regulations."
                )
            else:
                item.remediation_advice = (
                    f"Manual compliance review required (statutory quote unverified). {item.remediation_advice}"
                )
            return item
        except Exception as e:
            logger.warning("Audit synthesis LLM call failed: %s", e)

    # Step 3: FAIL-CLOSED DEFAULT
    # Never return PASS / COMPLIANT when evidence is absent or unverified!
    if active_parents:
        top_doc = active_parents[0]
        return ClauseAuditItem(
            obligation_id="UNRESOLVED_OBLIGATION",
            contract_excerpt=obligation,
            compliance_status="REVIEW_REQUIRED",
            regulatory_source=top_doc.get("circular_name"),
            applicable_clause=top_doc.get("section_clause"),
            page_number=_sanitize_page_number(top_doc.get("page_number")),
            source_location=top_doc.get("source_location"),
            verbatim_rbi_rule=None,
            remediation_advice="Stipulation does not match known violation patterns, but requires formal legal review to confirm compliance against RBI guidelines.",
            risk_level="MEDIUM",
            verification_status="INSUFFICIENT_EVIDENCE",
        )

    return ClauseAuditItem(
        obligation_id="UNRESOLVED_OBLIGATION",
        contract_excerpt=obligation,
        compliance_status="INSUFFICIENT_EVIDENCE",
        regulatory_source=None,
        applicable_clause=None,
        page_number=None,
        source_location=None,
        verbatim_rbi_rule=None,
        remediation_advice="No governing regulatory provisions found in indexed corpus. Manual legal inspection mandatory.",
        risk_level="UNKNOWN",
        verification_status="INSUFFICIENT_EVIDENCE",
    )


def _retrieve_audit_context(
    vector_store: Any,
    obligation: str,
    entity_type: Optional[str] = None,
    as_of_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve active RBI context for an obligation with graceful fallback."""
    if vector_store is None:
        return []
    search_kwargs: Dict[str, Any] = {
        "query": obligation,
        "document_status": "ACTIVE",
        "top_k": 3,
    }
    if entity_type:
        search_kwargs["entity_type"] = entity_type
    if as_of_date:
        search_kwargs["effective_date"] = as_of_date
    try:
        return vector_store.hybrid_search_and_rerank(**search_kwargs)
    except TypeError:
        # Support simplified test doubles accepting only (query, document_status, top_k)
        return vector_store.hybrid_search_and_rerank(
            query=obligation,
            document_status="ACTIVE",
            top_k=3,
        )
    except Exception as e:
        logger.warning("Contract audit retrieval failed for clause '%s': %s", obligation[:60], e)
        return []


def audit_fintech_contract(
    contract_text: str,
    entity_type: Optional[str] = None,
    as_of_date: Optional[str] = None,
) -> ContractAuditReport:
    """End-to-end multi-clause fintech contract audit pipeline."""
    start_time = time.time()
    obligations = decompose_contract_clauses(contract_text)
    if not obligations:
        return ContractAuditReport(
            overall_verdict="INSUFFICIENT_EVIDENCE",
            summary="No contractual stipulations provided for compliance audit.",
            clause_findings=[],
            verified_obligations_count=0,
            flagged_violations_count=0,
            latency_ms=round((time.time() - start_time) * 1000.0, 2),
        )

    try:
        vector_store = get_vector_store()
    except Exception as e:
        logger.warning("Vector store unavailable during contract audit: %s", e)
        vector_store = None

    findings: List[ClauseAuditItem] = []
    non_compliant_count = 0
    review_required_count = 0
    insufficient_count = 0
    verified_count = 0

    for ob in obligations:
        retrieved_parents = _retrieve_audit_context(
            vector_store,
            ob,
            entity_type=entity_type,
            as_of_date=as_of_date,
        )
        finding = audit_contract_obligation(ob, retrieved_parents, as_of_date=as_of_date)
        findings.append(finding)

        if finding.compliance_status in ["NON_COMPLIANT", "FAIL"]:
            non_compliant_count += 1
        elif finding.compliance_status in ["REVIEW_REQUIRED", "PARTIALLY_COMPLIANT"]:
            review_required_count += 1
        elif finding.compliance_status == "INSUFFICIENT_EVIDENCE":
            insufficient_count += 1

        if finding.verification_status == "VERIFIED":
            verified_count += 1

    if non_compliant_count > 0:
        overall_verdict: AuditFindingStatus = "NON_COMPLIANT"
    elif review_required_count > 0:
        overall_verdict = "REVIEW_REQUIRED"
    elif insufficient_count > 0:
        overall_verdict = "INSUFFICIENT_EVIDENCE"
    elif verified_count == len(obligations) and verified_count > 0:
        overall_verdict = "COMPLIANT"
    else:
        overall_verdict = "INSUFFICIENT_EVIDENCE"

    summary = (
        f"Fintech Contract Audit completed across {len(obligations)} atomic stipulations. "
        f"Overall Verdict: {overall_verdict}. Flagged {non_compliant_count} statutory violations, "
        f"{review_required_count} items requiring manual review, "
        f"{insufficient_count} with insufficient evidence."
    )

    elapsed_ms = (time.time() - start_time) * 1000.0

    return ContractAuditReport(
        overall_verdict=overall_verdict,
        summary=summary,
        clause_findings=findings,
        verified_obligations_count=verified_count,
        flagged_violations_count=non_compliant_count,
        latency_ms=round(elapsed_ms, 2),
    )
