"""Version-controlled regulatory obligations and deterministic clause validation.

The 2025 RBI Digital Lending Directions set a minimum one-day cooling-off
period for every tenor (Direction 10), permit a reasonable one-time fee only
when disclosed upfront, and cap DLG at 5% of total amount disbursed out of the
identified loan portfolio (Direction 23).
"""
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# Single regex to extract decimal/integer percentages and duration quantities
_NUMBER_TOKEN = (
    r"(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|twenty[- ]four|thirty[- ]six|forty[- ]eight|seventy[- ]two|half)"
)
_WORD_NUMBERS = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "twenty-four": 24.0,
    "twenty four": 24.0,
    "thirty-six": 36.0,
    "thirty six": 36.0,
    "forty-eight": 48.0,
    "forty eight": 48.0,
    "seventy-two": 72.0,
    "seventy two": 72.0,
    "half": 0.5,
}


def _number_value(value: str) -> float:
    normalized = re.sub(r"\s+", " ", value.strip().lower())
    if normalized in _WORD_NUMBERS:
        return _WORD_NUMBERS[normalized]
    if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
        return float(normalized)
    return 0.0


PERCENTAGE_REGEX = re.compile(rf"(?i)({_NUMBER_TOKEN})\s*(?:%|percent|per\s+cent\b)")

# Regex for days and hours (numeric and word numbers)
DAYS_REGEX = re.compile(rf"(?i)\b({_NUMBER_TOKEN})\s*[- ]?\s*(?:calendar\s+)?(?:day|days)\b")
HOURS_REGEX = re.compile(rf"(?i)\b({_NUMBER_TOKEN})\s*[- ]?\s*(?:hour|hours)\b")

_REPORTING_CONTEXT_RE = re.compile(
    r"\b(?:report\w*|notif\w*|intimat\w*|escalat\w*|disclos\w*|file|submit|sla|timeline|breach|incident|cert[- ]?in)\b",
    re.I,
)
_RETENTION_CONTEXT_RE = re.compile(
    r"\b(?:retain\w*|retention|archiv\w*|backup\w*|log\s+storage|audit\s+log\s+storage)\b",
    re.I,
)


def _extract_sla_durations(text_lower: str, obligation: Dict[str, Any]) -> Dict[str, List[float]]:
    """Extract day/hour SLAs from reporting clauses while skipping storage retention windows."""
    sentences = [s.strip() for s in re.split(r"(?<=[.;!?])\s+|[;\n]", text_lower) if s.strip()]
    kw_patterns = [re.escape(k) for k in obligation.get("keywords", []) if k]
    kw_re = re.compile("(?:" + "|".join(kw_patterns) + ")", re.I) if kw_patterns else _REPORTING_CONTEXT_RE

    scoped = [
        s for s in sentences
        if (_REPORTING_CONTEXT_RE.search(s) or kw_re.search(s))
        and not (_RETENTION_CONTEXT_RE.search(s) and not re.search(r"\b(?:report\w*|notif\w*|intimat\w*|cert[- ]?in|incident)\b", s, re.I))
    ]
    if not scoped:
        scoped = [text_lower]

    hours: List[float] = []
    days: List[float] = []
    for sent in scoped:
        for regex, target in ((HOURS_REGEX, hours), (DAYS_REGEX, days)):
            for m in regex.finditer(sent):
                window = sent[max(0, m.start() - 35):min(len(sent), m.end() + 25)]
                if _RETENTION_CONTEXT_RE.search(window) and not _REPORTING_CONTEXT_RE.search(window):
                    continue
                target.append(_number_value(m.group(1)))
    return {"hours": hours, "days": days}


def _has_unnegated_penalty(text: str, obligation: Dict[str, Any]) -> bool:
    """Match obligation-defined penalty terms and local negation patterns."""
    terms = obligation.get("penalty_term_patterns", [])
    prefix_negations = obligation.get("penalty_negation_prefix_patterns", [])
    suffix_negations = obligation.get("penalty_negation_suffix_patterns", [])
    if not terms or not prefix_negations or not suffix_negations:
        raise ValueError(f"{obligation.get('obligation_id', 'Penalty obligation')} must define penalty and negation patterns")
    phrase_re = re.compile("(?:" + "|".join(terms) + ")", re.I)
    prefix_re = re.compile("(?:" + "|".join(prefix_negations) + ")", re.I)
    suffix_re = re.compile("(?:" + "|".join(suffix_negations) + ")", re.I)
    for match in phrase_re.finditer(text):
        sentence_start = max((text.rfind(mark, 0, match.start()) for mark in ".;!?"), default=-1) + 1
        preceding = text[sentence_start:match.start()].strip()
        sentence_end = min((p for p in (text.find(mark, match.end()) for mark in ".;!?") if p >= 0), default=len(text))
        following = text[match.end():sentence_end]
        if not prefix_re.search(preceding[-100:]) and not suffix_re.search(following):
            return True
    return False

def extract_percentages(text: str) -> List[float]:
    """
    Extract all percentage numbers from text.
    Handles '5%', '5.0%', '5.5 %', '5 percent', '5 per cent', '0.5%'.
    """
    if not text:
        return []
    matches = PERCENTAGE_REGEX.findall(text)
    return [_number_value(m) for m in matches]


def extract_durations(text: str) -> Dict[str, List[float]]:
    """Extract all day and hour quantities from text."""
    if not text:
        return {"days": [], "hours": []}
    days = [_number_value(m) for m in DAYS_REGEX.findall(text)]
    hours = [_number_value(m) for m in HOURS_REGEX.findall(text)]
    return {"days": days, "hours": hours}


class RegulatoryObligationRegistry:
    """Singleton loader and evaluator for the RBI Regulatory Obligation Registry."""

    _instance: Optional["RegulatoryObligationRegistry"] = None

    def __init__(self, registry_path: str = "data/regulatory_obligations.json"):
        self.registry_path = Path(registry_path)
        self.data: Dict[str, Any] = {}
        self.obligations: List[Dict[str, Any]] = []
        self._load_registry()

    def _load_registry(self):
        """Load and validate the version-controlled registry; never silently disable rules."""
        path = self.registry_path
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        obligations = self.data.get("obligations")
        if not isinstance(obligations, list) or not obligations:
            raise ValueError(f"Regulatory obligation registry has no obligations: {path}")
        identifiers = [item.get("obligation_id") for item in obligations]
        if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError(f"Regulatory obligation IDs must be present and unique: {path}")
        required = {"category", "title", "rule_type", "circular_name", "clause", "statutory_rule", "remediation_advice"}
        for obligation in obligations:
            missing = required.difference(obligation)
            if missing:
                raise ValueError(f"{obligation.get('obligation_id')} missing registry fields: {sorted(missing)}")
        self.registry_path = path
        self.obligations = obligations
        logger.info("Loaded %d obligations from %s", len(self.obligations), path)

    def get_all_obligations(self) -> List[Dict[str, Any]]:
        return self.obligations

    def get_obligation(self, obligation_id: str) -> Optional[Dict[str, Any]]:
        for obl in self.obligations:
            if obl.get("obligation_id") == obligation_id:
                return obl
        return None

    def evaluate_clause(self, clause_text: str, as_of_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Evaluate a clause against the registry.
        Returns a dict of evaluation details if a statutory rule or violation is matched, else None.

        Negation handling: penalty/prohibition keywords preceded by negating phrases
        ("without", "no", "not", "exempt", "waived", "free of") are NOT treated as violations.
        """
        # A contract may state a compliant restriction and then contradict it
        # later in the same paragraph ("shall not access contacts, but may
        # access call logs"). Evaluate contrast-separated segments separately
        # so a compliance phrase cannot mask a different prohibited action.
        segments = [part.strip() for part in re.split(
            r"(?:[;\n]+|\bbut\b|\bhowever\b|\bnevertheless\b|\bwhereas\b|\balthough\b|"
            r"\band(?=\s+(?:the\s+)?(?:DLA|RE|app|provider)?\s*(?:may|can|could|will|shall|must)\s+"
            r"(?:access|collect|scrape|read|use|store|retain|route|charge|levy|apply)\b))",
            clause_text,
            flags=re.I,
        ) if part.strip()]
        if len(segments) > 1:
            for segment in segments:
                result = self._evaluate_clause_segment(segment, as_of_date=as_of_date)
                if result:
                    return result
            return None
        return self._evaluate_clause_segment(clause_text, as_of_date=as_of_date)

    def _evaluate_clause_segment(self, clause_text: str, as_of_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
        text_lower = clause_text.lower()

        for obl in self.obligations:
            keywords = obl.get("keywords", [])
            # Must match at least one trigger keyword
            if not any(k in text_lower for k in keywords):
                continue

            # Check context keywords if specified
            context_keywords = obl.get("context_keywords", [])
            if context_keywords and not any(ck in text_lower for ck in context_keywords):
                continue

            rule_type = obl.get("rule_type")

            # -------------------------------------------------------------
            # 1. Prohibitions (e.g. Contacts scraping, Pool accounts, Biometrics)
            # -------------------------------------------------------------
            if rule_type in {"PROHIBITION", "PENALTY_PROHIBITION"}:
                violation_patterns = obl.get("violation_patterns", [])
                violation_match = any(re.search(pattern, clause_text, re.I) for pattern in violation_patterns)
                if violation_patterns and not violation_match:
                    continue
                # For penalty prohibitions, evaluate negation in the scope of
                # each matching penalty phrase rather than across the whole clause.
                # A compliant clause like
                # "exit without any foreclosure fee" should NOT be flagged FAIL.
                # Generic prohibited actions may define obligation-specific
                # negation phrases; penalty rules use phrase-scoped negation.
                negation_kws = obl.get("negation_keywords", [])
                clause_negated = any(nk in text_lower for nk in negation_kws)
                if rule_type == "PENALTY_PROHIBITION":
                    clause_negated = not _has_unnegated_penalty(clause_text, obl)
                # Exemptions are evaluated only inside this contrast-separated
                # segment. A compliant statement elsewhere cannot cancel an
                # active permission in another segment.
                if any(re.search(pattern, text_lower) for pattern in obl.get("compliance_exemption_patterns", [])):
                    clause_negated = True

                if clause_negated:
                    # Negation detected → not a violation; keep scanning other obligations
                    continue

                return {
                    "obligation_id": obl["obligation_id"],
                    "status": "FAIL",
                    "circular_name": obl["circular_name"],
                    "clause": obl["clause"],
                    "page_number": obl.get("page_number"),
                    "statutory_rule": obl["statutory_rule"],
                    "remediation_advice": obl["remediation_advice"],
                    "risk_level": obl.get("risk_level", "CRITICAL"),
                    "violation_reason": f"Explicit statutory prohibition violated: {obl['title']}"
                }

            # -------------------------------------------------------------
            # 2. Cooling-Off Look-up Period Validation (Direction 10)
            # -------------------------------------------------------------
            if rule_type == "COOLING_OFF_VALIDATION":
                # Check for zero / waived cooling off
                waiver_patterns = obl.get("waiver_patterns", [])
                if not waiver_patterns:
                    raise ValueError(f"{obl['obligation_id']} must define waiver patterns")
                waived = any(re.search(pattern, text_lower, re.I) for pattern in waiver_patterns)
                if waived:
                    return {
                        "obligation_id": obl["obligation_id"],
                        "status": "FAIL",
                        "circular_name": obl["circular_name"],
                        "clause": obl["clause"],
                        "page_number": obl.get("page_number"),
                        "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"],
                        "risk_level": "CRITICAL",
                        "violation_reason": "Statutory cooling-off look-up period cannot be waived or set to zero."
                    }

                # RBI Direction 10(i) applies a one-day minimum regardless of loan tenor.
                # Tenor text is intentionally irrelevant to this threshold.
                cooling_days = None
                day_patterns = obl.get("day_duration_patterns", [])
                hour_patterns = obl.get("hour_duration_patterns", [])
                if not day_patterns or not hour_patterns:
                    raise ValueError(f"{obl['obligation_id']} must define cooling-off duration patterns")
                for pattern in day_patterns:
                    m = re.search(pattern, text_lower, re.I)
                    if m:
                        cooling_days = _number_value(m.group(1))
                        break
                if cooling_days is None:
                    for pattern in hour_patterns:
                        m = re.search(pattern, text_lower, re.I)
                        if m:
                            cooling_days = _number_value(m.group(1)) / 24.0
                            break

                minimum_days = float(obl["minimum_days"])
                if cooling_days is None:
                    return {
                        "obligation_id": obl["obligation_id"], "status": "FAIL",
                        "circular_name": obl["circular_name"], "clause": obl["clause"],
                        "page_number": obl.get("page_number"), "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"], "risk_level": "HIGH",
                        "violation_reason": "The contract does not state a measurable cooling-off period."
                    }
                if cooling_days is not None and cooling_days < minimum_days:
                    return {
                        "obligation_id": obl["obligation_id"], "status": "FAIL",
                        "circular_name": obl["circular_name"], "clause": obl["clause"],
                        "page_number": obl.get("page_number"), "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"], "risk_level": "HIGH",
                        "violation_reason": f"Cooling-off period of {cooling_days} day(s) is below the statutory minimum of {minimum_days:g} calendar day."
                    }

                # --- Check for active (non-negated) penalty during cooling-off ---
                # First check: is there any negation covering penalty language?
                penalty_obligation_id = obl.get("penalty_obligation_id")
                if not penalty_obligation_id:
                    raise ValueError(f"{obl['obligation_id']} must identify its penalty obligation in the registry")
                penalty_obligation = self.get_obligation(penalty_obligation_id)
                if penalty_obligation is None:
                    raise ValueError(f"{penalty_obligation_id} is required to validate cooling-off penalties")
                has_active_penalty = _has_unnegated_penalty(clause_text, penalty_obligation)
                # An allowed processing fee cannot excuse a distinct active penalty
                # elsewhere in the same clause. The penalty matcher excludes an
                # ordinary processing fee, so any active match is a violation.
                fee_triggers = penalty_obligation.get("processing_fee_trigger_patterns", [])
                allowed_fee_patterns = penalty_obligation.get("allowed_processing_fee_patterns", [])
                disallowed_fee_patterns = penalty_obligation.get("disallowed_processing_fee_patterns", [])
                if not fee_triggers or not allowed_fee_patterns:
                    raise ValueError(f"{penalty_obligation_id} must define processing-fee conditions")
                processing_fee_present = any(re.search(pattern, clause_text, re.I) for pattern in fee_triggers)
                permitted_processing_fee = all(re.search(pattern, clause_text, re.I) for pattern in allowed_fee_patterns)
                disallowed_processing_fee = any(re.search(pattern, clause_text, re.I) for pattern in disallowed_fee_patterns)
                if has_active_penalty or (processing_fee_present and (not permitted_processing_fee or disallowed_processing_fee)):
                    return {
                        "obligation_id": penalty_obligation_id,
                        "status": "FAIL",
                        "circular_name": obl["circular_name"],
                        "clause": penalty_obligation["clause"],
                        "page_number": obl.get("page_number"),
                        "statutory_rule": penalty_obligation["violation_statutory_rule"],
                        "remediation_advice": penalty_obligation["violation_remediation_advice"],
                        "risk_level": "CRITICAL",
                        "violation_reason": penalty_obligation["violation_reason"]
                    }

            # -------------------------------------------------------------
            # 3. Default Loss Guarantee (DLG) Cap (Direction 23 - Max 5%)
            # -------------------------------------------------------------
            if rule_type == "PERCENTAGE_CAP":
                if any(re.search(pattern, text_lower, re.I) for pattern in obl.get("compliance_exemption_patterns", [])):
                    continue
                max_pct = float(obl["max_percentage"])
                dlg_terms_pattern = obl.get("percentage_subject_pattern")
                if not dlg_terms_pattern:
                    raise ValueError(f"{obl['obligation_id']} must define a DLG subject pattern")
                dlg_terms = re.compile(dlg_terms_pattern, re.I)
                excluded_pct_pattern = obl.get("excluded_percentage_context_pattern")
                excluded_pct_re = re.compile(excluded_pct_pattern, re.I) if excluded_pct_pattern else None
                sentences = re.split(r"(?<=[.;!?])\s+|[;\n]", clause_text)
                max_distance = int(obl.get("percentage_link_max_distance", 140))
                related_percentages = []
                # Associate each percentage with its nearest DLG mention in the same sentence.
                # Skip percentages explicitly labeled as APR/interest/processing fee.
                for sentence in sentences:
                    dlg_positions = [m.start() for m in dlg_terms.finditer(sentence)]
                    pct_matches = []
                    for pct in PERCENTAGE_REGEX.finditer(sentence):
                        if excluded_pct_re:
                            win = sentence[max(0, pct.start() - 35):min(len(sentence), pct.end() + 25)]
                            if excluded_pct_re.search(win) and not dlg_terms.search(win):
                                continue
                        pct_matches.append(pct)
                    for dlg_position in dlg_positions:
                        if not pct_matches:
                            continue
                        nearest = min(pct_matches, key=lambda pct: abs(pct.start() - dlg_position))
                        if abs(nearest.start() - dlg_position) <= max_distance:
                            related_percentages.append(_number_value(nearest.group(1)))
                if related_percentages:
                    violating_pct = [p for p in related_percentages if p > max_pct]
                    denominator_patterns = obl.get("required_denominator_patterns", [])
                    invalid_denominator_patterns = obl.get("invalid_denominator_patterns", [])
                    if not denominator_patterns or not invalid_denominator_patterns:
                        raise ValueError(f"{obl['obligation_id']} must define DLG denominator patterns")
                    # Denominator language must occur in the DLG percentage's sentence.
                    relevant_sentences = [
                        sentence for sentence in sentences
                        if dlg_terms.search(sentence) and PERCENTAGE_REGEX.search(sentence)
                    ]
                    denominator = any(re.search(p, sentence, re.I) for sentence in relevant_sentences for p in denominator_patterns)
                    wrong_denominator = any(re.search(p, sentence, re.I) for sentence in relevant_sentences for p in invalid_denominator_patterns)
                    if violating_pct or wrong_denominator or not denominator:
                        reason = (
                            f"Default Loss Guarantee of {violating_pct[0]}% exceeds statutory cap of {max_pct}%."
                            if violating_pct else
                            "DLG cap must be calculated against the total amount disbursed out of the identified loan portfolio."
                        )
                        return {
                            "obligation_id": obl["obligation_id"],
                            "status": "FAIL",
                            "circular_name": obl["circular_name"],
                            "clause": obl["clause"],
                            "page_number": obl.get("page_number"),
                            "statutory_rule": obl["statutory_rule"],
                            "remediation_advice": obl["remediation_advice"],
                            "risk_level": obl.get("risk_level", "HIGH"),
                            "violation_reason": reason
                        }

            # -------------------------------------------------------------
            # 4. KYC V-CIP technical prohibition/boundary checks
            # -------------------------------------------------------------
            if rule_type == "TECHNICAL_STANDARD":
                violation_patterns = obl.get("violation_patterns", [])
                if any(re.search(pattern, clause_text, re.I) for pattern in violation_patterns):
                    return {
                        "obligation_id": obl["obligation_id"],
                        "status": "FAIL",
                        "circular_name": obl["circular_name"],
                        "clause": obl["clause"],
                        "page_number": None,
                        "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"],
                        "risk_level": obl.get("risk_level", "HIGH"),
                        "violation_reason": f"Explicit V-CIP deviation identified: {obl['title']}"
                    }

            # -------------------------------------------------------------
            # 5. KYC periodic updation maximum intervals
            # -------------------------------------------------------------
            if rule_type == "SCHEDULE_VALIDATION":
                interval_limits = obl.get("max_intervals_years", {})
                conditional_exemptions = obl.get("conditional_exemption_patterns", [])
                exempt_tiers = {t.lower() for t in obl.get("conditional_exemption_tiers", ["low"])}
                transition_language = any(
                    re.search(pattern, text_lower, re.I) for pattern in conditional_exemptions
                )
                valid_through = obl.get("conditional_exemption_valid_through")
                if transition_language and valid_through:
                    evaluation_date = date.fromisoformat(as_of_date) if as_of_date else date.today()
                    transition_exemption = evaluation_date <= date.fromisoformat(valid_through)
                else:
                    transition_exemption = False
                for tier, limit in interval_limits.items():
                    tier_re = re.escape(tier) + r"[- ]risk(?:\s+customers?)?"
                    patterns = (
                        rf"\b{tier_re}\b.{{0,100}}?\b(?:every|once in every|once every|at least once every|within)\s+({_NUMBER_TOKEN})\s+(years?|months?)\b",
                        rf"\b(?:every|once in every|once every|at least once every|within)\s+({_NUMBER_TOKEN})\s+(years?|months?)\b.{{0,100}}?\b{tier_re}\b",
                    )
                    durations = [
                        _number_value(match.group(1)) / (12.0 if match.group(2).lower().startswith("month") else 1.0)
                        for pattern in patterns
                        for match in re.finditer(pattern, text_lower, re.I)
                    ]
                    duration = max(durations) if durations else None
                    if duration is not None and duration > float(limit) and not (tier.lower() in exempt_tiers and transition_exemption):
                        return {
                            "obligation_id": obl["obligation_id"],
                            "status": "FAIL",
                            "circular_name": obl["circular_name"],
                            "clause": obl["clause"],
                            "page_number": None,
                            "statutory_rule": obl["statutory_rule"],
                            "remediation_advice": obl["remediation_advice"],
                            "risk_level": obl.get("risk_level", "HIGH"),
                            "violation_reason": f"{tier.title()}-risk KYC interval of {duration:g} years exceeds the {float(limit):g}-year maximum."
                        }

            # -------------------------------------------------------------
            # 6. Hourly SLA (e.g. 6-Hour RBI Cyber Incident Reporting Timeline)
            # -------------------------------------------------------------
            if rule_type == "HOURLY_SLA":
                waiver_patterns = obl.get("waiver_patterns", [])
                if waiver_patterns and any(re.search(pattern, text_lower, re.I) for pattern in waiver_patterns):
                    return {
                        "obligation_id": obl["obligation_id"],
                        "status": "FAIL",
                        "circular_name": obl["circular_name"],
                        "clause": obl["clause"],
                        "page_number": obl.get("page_number"),
                        "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"],
                        "risk_level": obl.get("risk_level", "CRITICAL"),
                        "violation_reason": f"Mandatory {obl['title']} cannot be waived or omitted.",
                    }
                max_hours = float(obl["max_hours"])
                durations = _extract_sla_durations(text_lower, obl)
                violating_hours = [h for h in durations["hours"] if h > max_hours]
                violating_days = [d for d in durations["days"] if d * 24.0 > max_hours]
                if violating_hours or violating_days:
                    found_val = f"{violating_hours[0]:g} hours" if violating_hours else f"{violating_days[0]:g} days"
                    return {
                        "obligation_id": obl["obligation_id"],
                        "status": "FAIL",
                        "circular_name": obl["circular_name"],
                        "clause": obl["clause"],
                        "page_number": obl.get("page_number"),
                        "statutory_rule": obl["statutory_rule"],
                        "remediation_advice": obl["remediation_advice"],
                        "risk_level": obl.get("risk_level", "CRITICAL"),
                        "violation_reason": f"Incident reporting timeline of {found_val} exceeds statutory limit of {max_hours:g} hours."
                    }

        return None


# Global singleton helper
_REGISTRY_INSTANCE: Optional[RegulatoryObligationRegistry] = None


def get_obligation_registry() -> RegulatoryObligationRegistry:
    global _REGISTRY_INSTANCE
    if _REGISTRY_INSTANCE is None:
        _REGISTRY_INSTANCE = RegulatoryObligationRegistry()
    return _REGISTRY_INSTANCE
