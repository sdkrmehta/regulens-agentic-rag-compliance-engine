# Regulatory Versioning, Temporal Isolation & Currency

Financial regulations evolve constantly. In regulatory technology, serving repealed regulatory provisions as active statutory mandates is a critical compliance hazard.

ReguLens implements a strict **Temporal Isolation and Versioning Engine** that differentiates active law from historical regulations.

---

## 1. Regulatory Timeline & Circular Hierarchy

```mermaid
timeline
    title RBI Digital Lending & Security Regulatory Evolution
    2016 : Master Direction - KYC Direction, 2016 (updated through August 14, 2025)
    2022 : Guidelines on Digital Lending (RBI/2022-23/111)
    2024 : Master Directions on Cyber Resilience and Digital Payment Security Controls for non-bank PSOs (RBI/DPSS/2024-25/123)
    2025 : Reserve Bank of India (Digital Lending) Directions, 2025 (RBI/2025-26/36)
         : Repeals RBI/2022-23/111
```

---

## 2. Active Directions vs. Repealed Guidelines

### The 2025 Digital Lending Directions (`RBI_DL_2025`)
On **May 8, 2025**, the Reserve Bank of India issued the **Reserve Bank of India (Digital Lending) Directions, 2025** (`RBI/2025-26/36`, `DOR.STR.REC.19/21.07.001/2025-26`).

This Master Direction formally repealed the earlier **Guidelines on Digital Lending** issued on September 02, 2022 (`RBI/2022-23/111`).

Key differences and additions in the 2025 Directions include:
1. **RBI DLA Reporting (Direction 17)**:
   - Regulated Entities (REs) must report all active Digital Lending Apps (DLAs) operated by the RE or its Lending Service Providers (LSPs) to the RBI's Centralised Information Management System (CIMS).
   - REs must publish and continuously update the verified list of DLAs on their public website with authorized download links.
2. **Mobile Resource Prohibition (Direction 12(i))**:
   - Re-affirms and deepens explicit prohibitions against accessing mobile phone resources, contact lists, media storage, call logs, and telephony functions.
   - Restricts one-time permissions strictly to camera/microphone/location solely for onboarding/V-CIP verification.
3. **Standardized Key Fact Statement (KFS) & Cooling-Off Period (Directions 8 & 10)**:
   - Standardized KFS disclosure including all inclusive APR calculations.
   - The Board-determined cooling-off period must be at least one day for every loan tenor. A reasonable one-time processing fee may be retained if disclosed upfront in the KFS.
4. **Default Loss Guarantee (DLG / FLDG) Cap (Direction 23)**:
   - DLG cover on an outstanding identified portfolio must not exceed 5% of the total amount disbursed out of that loan portfolio at any given time.

---

## 3. Regulatory Registry (`data/regulatory_registry.json`)

The source registry uses a `documents` array. The following excerpt shows the key version fields (other provenance fields are omitted):

```json
{
  "documents": [
    {
      "document_id": "RBI_DL_2025",
      "document_title": "Reserve Bank of India (Digital Lending) Directions, 2025",
      "circular_number": "RBI/2025-26/36 (DOR.STR.REC.19/21.07.001/2025-26)",
      "effective_date": "2025-05-08",
      "document_status": "ACTIVE",
      "regulation_category": "DIGITAL_LENDING",
      "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848&Mode=0"
    },
    {
      "document_id": "RBI_DL_2022",
      "document_title": "Guidelines on Digital Lending (2022)",
      "circular_number": "RBI/2022-23/111 (DOR.CRE.REC.66/21.07.001/2022-23)",
      "effective_date": "2022-09-02",
      "document_status": "REPEALED",
      "regulation_category": "DIGITAL_LENDING",
      "source_url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382&Mode=0",
      "superseded_by_document_id": "RBI_DL_2025"
    }
  ]
}
```

---

## 4. Operational Modes: Active vs. Historical

ReguLens supports two operational modes:

### 1. Active Mode (Default)
- **Use Case**: Day-to-day compliance advising, current contract audits, live fintech integration checks.
- **Filtering Behavior**:
  - Automatically injects Qdrant payload filter `document_status == "ACTIVE"`.
  - Excludes all chunks tagged `SUPERSEDED` or `REPEALED`.
  - Any citation referencing a repealed circular is immediately flagged and rejected by the verifier.

### 2. Historical Mode (`historical_mode=True`)
- **Use Case**: Retrospective audits, forensic legal reviews, evaluating historical loan agreements executed between September 2022 and May 2025.
- **Filtering Behavior**:
  - Relaxes the active filter, allowing point-in-time analysis of repealed circulars while explicitly tagging the historical provenance in audit findings.

## Current corpus verification

The checked-in processed Digital Lending Markdown contains cooling-off and DLG provisions that conflict with the 2025 Directions. Official-content anchor checks therefore reject the local snapshot, and corpus indexing/citation verification fail closed. Do not use that processed file as a current legal source until it has been reconciled against the official RBI publication.
