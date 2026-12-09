#!/usr/bin/env python3
"""Spec-Authentic Wire Parsers & Conformance Validators (Pure Python 3.9+ Stdlib).

Implements strict, offline structural & mathematical validation for:
  1. ANSI X12 5010 835 (Health Care Claim Payment/Advice — Provider RCM lane)
     - Dynamic ISA element/segment delimiters
     - Envelope control number & SE segment-count verification
     - Exact financial balance proof: CLP03 (billed) == CLP04 (paid) + sum(CAS amounts)
       and line-level SVC02 == SVC03 + sum(line CAS amounts)
     - Structured-only CARC/RARC/CPT/HCPCS extraction (zero untrusted prose scraping)
  2. ANSI X12 5010 278 (Health Care Services Review — Payer Prior Auth lane)
     - Envelope validation, UM/HI/DTP/SV1/MSG parsing, structured CPT/ICD-10 extraction
  3. HL7 FHIR R4 Da Vinci PAS Bundle (Payer Prior Auth / Coverage lane)
     - Enforces genuine FHIR R4 Bundle (`resourceType: "Bundle"`, `type`, `entry[].resource`)
     - Enforces FHIR R4 `CodeableConcept` for `ClaimResponse.total[].category`
     - Rejects non-existent `Claim.insurance[].subscriberId` (must live on `Coverage`)
     - Proper ISO date comparisons for `billablePeriod` vs `Coverage.period`
     - Structured-only clinical/payer code extraction (strictly excluding `processNote`)
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
VALID_CAS_GROUPS = {"CO", "PR", "OA", "PI", "CR"}
VALID_BUNDLE_TYPES = {"collection", "message", "transaction", "document", "batch", "searchset"}


def _parse_finite_decimal(raw: str) -> Optional[Decimal]:
    try:
        d = Decimal((raw or "").strip())
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    return d


def _parse_finite_json_number(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _parse_iso_date(raw: str) -> Optional[date]:
    text = (raw or "").strip()
    m = ISO_DATE_RE.match(text)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _parse_x12_date(raw: str) -> Optional[date]:
    cleaned = (raw or "").strip()
    if len(cleaned) < 8 or not cleaned[:8].isdigit():
        return None
    try:
        return datetime.strptime(cleaned[:8], "%Y%m%d").date()
    except ValueError:
        return None


def _split_x12_segments(raw_edi: str) -> Tuple[Optional[str], Optional[str], Optional[str], List[List[str]], List[str]]:
    """Parse ANSI X12 delimiters dynamically from ISA and return segments + syntax errors."""
    errors: List[str] = []
    text = (raw_edi or "").strip()
    if not text.startswith("ISA") or len(text) < 106:
        return None, None, None, [], ["Missing or truncated ISA interchange header (< 106 chars)"]

    elem_sep = text[3]
    seg_term = text[105] if len(text) > 105 else "~"

    raw_segments = [s.strip() for s in text.replace("\r", "").split(seg_term) if s.strip()]
    if not raw_segments:
        return elem_sep, ":", seg_term, [], ["Empty X12 interchange"]

    segments = [seg.split(elem_sep) for seg in raw_segments]
    isa = segments[0]
    if isa[0] != "ISA" or len(isa) < 17:
        errors.append(f"Malformed ISA segment: expected 17 fields, got {len(isa)}")
        comp_sep = ":"
    else:
        comp_sep = isa[16][:1] if isa[16] else ":"

    # Envelope checks: GS/ST/SE/GE/IEA
    tags = [s[0] for s in segments]
    for req_tag in ("ISA", "GS", "ST", "SE", "GE", "IEA"):
        if req_tag not in tags:
            errors.append(f"Missing required X12 envelope segment: {req_tag}")

    # Envelope checks: every ST..SE pair plus GS/GE01 and ISA/IEA01 counts
    st_indices = [i for i, t in enumerate(tags) if t == "ST"]
    se_indices = [i for i, t in enumerate(tags) if t == "SE"]
    if len(st_indices) != len(se_indices):
        errors.append(f"Mismatched ST ({len(st_indices)}) and SE ({len(se_indices)}) segment counts")
    for st_idx, se_idx in zip(st_indices, se_indices):
        st_seg = segments[st_idx]
        se_seg = segments[se_idx]
        if se_idx <= st_idx:
            errors.append("SE segment appears before ST segment")
        else:
            actual_count = se_idx - st_idx + 1
            try:
                declared_count = int(se_seg[1]) if len(se_seg) > 1 else -1
            except ValueError:
                declared_count = -1
            if declared_count != actual_count:
                errors.append(f"SE01 segment count mismatch: declared {declared_count}, actual {actual_count}")
            if len(st_seg) > 2 and len(se_seg) > 2 and st_seg[2] != se_seg[2]:
                errors.append(f"ST02/SE02 control number mismatch: {st_seg[2]} != {se_seg[2]}")

    gs_indices = [i for i, t in enumerate(tags) if t == "GS"]
    ge_indices = [i for i, t in enumerate(tags) if t == "GE"]
    if len(gs_indices) != len(ge_indices):
        errors.append(f"Mismatched GS ({len(gs_indices)}) and GE ({len(ge_indices)}) counts")
    if gs_indices and ge_indices:
        gs_seg = segments[gs_indices[0]]
        ge_seg = segments[ge_indices[-1]]
        if len(gs_seg) > 6 and len(ge_seg) > 2 and gs_seg[6] != ge_seg[2]:
            errors.append(f"GS06/GE02 control number mismatch: {gs_seg[6]} != {ge_seg[2]}")
        try:
            ge01 = int(ge_seg[1]) if len(ge_seg) > 1 else -1
        except ValueError:
            ge01 = -1
        if ge01 != len(st_indices):
            errors.append(f"GE01 transaction count mismatch: declared {ge01}, actual {len(st_indices)}")

    if "ISA" in tags and "IEA" in tags:
        iea_seg = segments[tags.index("IEA")]
        if len(isa) > 13 and len(iea_seg) > 2 and isa[13].strip() != iea_seg[2].strip():
            errors.append(f"ISA13/IEA02 control number mismatch: {isa[13]} != {iea_seg[2]}")
        try:
            iea01 = int(iea_seg[1]) if len(iea_seg) > 1 else -1
        except ValueError:
            iea01 = -1
        if iea01 != len(gs_indices):
            errors.append(f"IEA01 group count mismatch: declared {iea01}, actual {len(gs_indices)}")

    return elem_sep, comp_sep, seg_term, segments, errors


def _parse_cas_segment(seg: List[str]) -> Tuple[List[Tuple[str, float]], List[str]]:
    """Parse X12 CAS segment (group code + up to 6 reason/amount/qty triplets)."""
    entries: List[Tuple[str, float]] = []
    errors: List[str] = []
    if len(seg) < 4:
        return [], ["Truncated CAS segment"]
    group = seg[1].strip().upper()
    if group not in VALID_CAS_GROUPS:
        errors.append(f"Invalid CAS group code: {group!r}")
        return [], errors
    # Triplets start at index 2: (reason_code, amount, optional_qty)
    idx = 2
    while idx < len(seg):
        reason = seg[idx].strip()
        if not reason:
            idx += 3
            continue
        if idx + 1 >= len(seg):
            errors.append(f"CAS missing adjustment amount for {group}-{reason}")
            break
        amt_dec = _parse_finite_decimal(seg[idx + 1])
        if amt_dec is None:
            errors.append(f"Non-numeric or non-finite CAS amount for {group}-{reason}: {seg[idx + 1]!r}")
            break
        entries.append((f"{group}-{reason}", float(amt_dec)))
        idx += 3
    return entries, errors


def parse_and_validate_x12_835(raw_edi: str) -> Dict[str, Any]:
    """Parse & validate an ANSI X12 5010 835 remittance, proving exact CLP/SVC/CAS financial balance."""
    _, comp_sep, _, segments, syntax_errors = _split_x12_segments(raw_edi)
    comp = comp_sep or ":"
    balance_errors: List[str] = []

    st_seg = next((s for s in segments if s and s[0] == "ST"), None)
    if st_seg is None or len(st_seg) < 2 or st_seg[1] != "835":
        syntax_errors.append("Transaction set is not X12 835 (ST01 != '835')")

    clp_seg = next((s for s in segments if s and s[0] == "CLP"), None)
    if clp_seg is None or len(clp_seg) < 5:
        syntax_errors.append("Missing or truncated CLP claim payment segment")
        return {
            "valid": False,
            "syntax_errors": syntax_errors,
            "balance_errors": balance_errors,
            "claim_id": "",
            "billed_amount": 0.0,
            "paid_amount": 0.0,
            "carc_codes": [],
            "rarc_codes": [],
            "procedure_codes": [],
            "sensitive_tokens": set(),
            "claim_status_code": "",
        }

    claim_id = clp_seg[1].strip()
    claim_status_code = clp_seg[2].strip()
    billed_dec = _parse_finite_decimal(clp_seg[3])
    paid_dec = _parse_finite_decimal(clp_seg[4])
    if billed_dec is None or paid_dec is None:
        syntax_errors.append("Non-numeric or non-finite CLP03 billed or CLP04 paid amount")
        billed_amount = 0.0
        paid_amount = 0.0
    else:
        billed_amount = float(billed_dec)
        paid_amount = float(paid_dec)

    bpr_seg = next((s for s in segments if s and s[0] == "BPR"), None)
    bpr_total: Optional[float] = None
    if bpr_seg is not None and len(bpr_seg) > 2 and bpr_seg[2].strip():
        bpr_dec = _parse_finite_decimal(bpr_seg[2])
        if bpr_dec is None:
            syntax_errors.append(f"Non-finite BPR02 total payment amount: {bpr_seg[2]!r}")
        else:
            bpr_total = float(bpr_dec)

    carc_codes: List[str] = []
    rarc_codes: List[str] = []
    procedure_codes: List[str] = []
    sensitive_tokens: Set[str] = set()

    # Track per-CLP claims so multi-claim 835 remittances balance each CLP independently.
    claims: List[Dict[str, Any]] = []
    current_claim: Optional[Dict[str, Any]] = None
    in_service_line = False
    current_svc: Optional[Dict[str, Any]] = None

    for seg in segments:
        tag = seg[0]
        if tag == "CLP":
            in_service_line = False
            current_svc = None
            c_billed_dec = _parse_finite_decimal(seg[3]) if len(seg) > 3 else None
            c_paid_dec = _parse_finite_decimal(seg[4]) if len(seg) > 4 else None
            if c_billed_dec is None or c_paid_dec is None:
                syntax_errors.append("Non-numeric or non-finite CLP03 billed or CLP04 paid amount")
                c_billed, c_paid = 0.0, 0.0
            else:
                c_billed, c_paid = float(c_billed_dec), float(c_paid_dec)
            current_claim = {
                "claim_id": seg[1].strip() if len(seg) > 1 else "",
                "billed": c_billed,
                "paid": c_paid,
                "claim_cas_total": 0.0,
                "service_lines": [],
            }
            claims.append(current_claim)
        elif tag == "NM1" and len(seg) >= 4:
            entity = seg[1].strip()
            # QC = Patient, IL = Insured/Subscriber
            if entity in {"QC", "IL"}:
                last_name = seg[3].strip() if len(seg) > 3 else ""
                first_name = seg[4].strip() if len(seg) > 4 else ""
                if last_name and first_name:
                    sensitive_tokens.add(f"{last_name}^{first_name}")
                    sensitive_tokens.add(f"{last_name} {first_name}")
                    sensitive_tokens.add(f"{first_name} {last_name}")
                elif last_name:
                    sensitive_tokens.add(last_name)
                if len(seg) > 9 and seg[9].strip():
                    sensitive_tokens.add(seg[9].strip())
        elif tag == "DTM" and len(seg) >= 3:
            dt = _parse_x12_date(seg[2])
            if dt is None:
                syntax_errors.append(f"Invalid calendar date in DTM: {seg[2]!r}")
        elif tag == "SVC":
            in_service_line = True
            if len(seg) < 4:
                syntax_errors.append("Truncated SVC service payment segment")
                continue
            proc_parts = seg[1].split(comp)
            if len(proc_parts) >= 2 and proc_parts[1].strip():
                procedure_codes.append(proc_parts[1].strip().upper())
            svc_billed_dec = _parse_finite_decimal(seg[2])
            svc_paid_dec = _parse_finite_decimal(seg[3])
            if svc_billed_dec is None or svc_paid_dec is None:
                syntax_errors.append("Non-numeric or non-finite SVC02/SVC03 amount")
                svc_billed, svc_paid = 0.0, 0.0
            else:
                svc_billed, svc_paid = float(svc_billed_dec), float(svc_paid_dec)
            current_svc = {"billed": svc_billed, "paid": svc_paid, "cas_total": 0.0}
            if current_claim is not None:
                current_claim["service_lines"].append(current_svc)
        elif tag == "CAS":
            entries, cas_errs = _parse_cas_segment(seg)
            syntax_errors.extend(cas_errs)
            for code, amt in entries:
                if code not in carc_codes:
                    carc_codes.append(code)
                if in_service_line and current_svc is not None:
                    current_svc["cas_total"] += amt
                elif current_claim is not None:
                    current_claim["claim_cas_total"] += amt
        elif tag == "LQ" and len(seg) >= 3 and seg[1].strip().upper() == "HE":
            rarc = seg[2].strip().upper()
            if rarc and rarc not in rarc_codes:
                rarc_codes.append(rarc)

    # BPR02 payment reconciliation check across all CLP segments
    if bpr_total is not None and claims:
        clp_paid_sum = sum(c["paid"] for c in claims)
        if abs(bpr_total - clp_paid_sum) > 0.01:
            balance_errors.append(f"BPR02 ({bpr_total:.2f}) != sum(CLP04) ({clp_paid_sum:.2f})")

    # Per-claim financial reconciliation checks (CLP & SVC)
    for clm in claims:
        s_lines = clm["service_lines"]
        total_svc_cas = sum(line["cas_total"] for line in s_lines)
        expected_claim_billed = clm["paid"] + clm["claim_cas_total"] + total_svc_cas
        if abs(clm["billed"] - expected_claim_billed) > 0.01:
            balance_errors.append(
                f"Claim {clm['claim_id']} financial imbalance: CLP03 billed={clm['billed']:.2f} != "
                f"CLP04 paid({clm['paid']:.2f}) + CAS({clm['claim_cas_total'] + total_svc_cas:.2f})"
            )
        if s_lines:
            sum_svc_billed = sum(line["billed"] for line in s_lines)
            sum_svc_paid = sum(line["paid"] for line in s_lines)
            if abs(sum_svc_billed - clm["billed"]) > 0.01:
                balance_errors.append(
                    f"Claim {clm['claim_id']} service-line billed sum ({sum_svc_billed:.2f}) != CLP03 billed ({clm['billed']:.2f})"
                )
            if abs(sum_svc_paid - clm["paid"]) > 0.01:
                balance_errors.append(
                    f"Claim {clm['claim_id']} service-line paid sum ({sum_svc_paid:.2f}) != CLP04 paid ({clm['paid']:.2f})"
                )
            for idx, line in enumerate(s_lines, start=1):
                if abs(line["billed"] - (line["paid"] + line["cas_total"])) > 0.01:
                    balance_errors.append(
                        f"Claim {clm['claim_id']} SVC line {idx} imbalance: billed={line['billed']:.2f} != "
                        f"paid({line['paid']:.2f}) + CAS({line['cas_total']:.2f})"
                    )

    return {
        "valid": not syntax_errors and not balance_errors,
        "syntax_errors": syntax_errors,
        "balance_errors": balance_errors,
        "claim_id": claim_id,
        "claim_status_code": claim_status_code,
        "billed_amount": billed_amount,
        "paid_amount": paid_amount,
        "carc_codes": carc_codes,
        "rarc_codes": rarc_codes,
        "procedure_codes": procedure_codes,
        "sensitive_tokens": sensitive_tokens,
    }


def parse_and_validate_x12_278(raw_edi: str) -> Dict[str, Any]:
    """Parse & validate an ANSI X12 5010 278 Prior Authorization Request."""
    _, comp_sep, _, segments, syntax_errors = _split_x12_segments(raw_edi)
    comp = comp_sep or ":"

    st_seg = next((s for s in segments if s and s[0] == "ST"), None)
    if st_seg is None or len(st_seg) < 2 or st_seg[1] != "278":
        syntax_errors.append("Transaction set is not X12 278 (ST01 != '278')")

    um_seg = next((s for s in segments if s and s[0] == "UM"), None)
    if um_seg is None or len(um_seg) < 2:
        syntax_errors.append("Missing required UM Health Care Services Review segment")

    procedure_codes: List[str] = []
    diagnosis_codes: List[str] = []
    sensitive_tokens: Set[str] = set()
    service_date: Optional[date] = None
    urgency = "standard"

    for seg in segments:
        tag = seg[0]
        if tag == "NM1" and len(seg) >= 4 and seg[1].strip() in {"QC", "IL"}:
            last_name = seg[3].strip()
            first_name = seg[4].strip() if len(seg) > 4 else ""
            if last_name and first_name:
                sensitive_tokens.add(f"{last_name}^{first_name}")
                sensitive_tokens.add(f"{last_name} {first_name}")
                sensitive_tokens.add(f"{first_name} {last_name}")
            elif last_name:
                sensitive_tokens.add(last_name)
            if len(seg) > 9 and seg[9].strip():
                sensitive_tokens.add(seg[9].strip())
        elif tag == "DMG" and len(seg) >= 3 and seg[2].strip():
            dob = _parse_x12_date(seg[2])
            if dob is None:
                syntax_errors.append(f"Invalid DMG birth date: {seg[2]!r}")
            else:
                sensitive_tokens.add(seg[2].strip())
                sensitive_tokens.add(dob.isoformat())
        elif tag == "UM" and len(seg) >= 3:
            if seg[2].strip().upper() in {"E", "U", "EXPEDITED", "URGENT"}:
                urgency = "expedited"
        elif tag == "HI" and len(seg) >= 2:
            for item in seg[1:]:
                parts = item.split(comp)
                if len(parts) >= 2 and parts[1].strip():
                    diagnosis_codes.append(parts[1].strip().upper())
        elif tag == "SV1" and len(seg) >= 2:
            parts = seg[1].split(comp)
            if len(parts) >= 2 and parts[1].strip():
                procedure_codes.append(parts[1].strip().upper())
        elif tag == "DTP" and len(seg) >= 4:
            dt = _parse_x12_date(seg[3])
            if dt is None:
                syntax_errors.append(f"Invalid DTP date: {seg[3]!r}")
            elif seg[1].strip() in {"472", "435"}:
                service_date = dt

    return {
        "valid": not syntax_errors,
        "syntax_errors": syntax_errors,
        "urgency": urgency,
        "service_date": service_date.isoformat() if service_date else "",
        "procedure_codes": procedure_codes,
        "diagnosis_codes": diagnosis_codes,
        "sensitive_tokens": sensitive_tokens,
    }


def validate_fhir_r4_pas_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an HL7 FHIR R4 Da Vinci PAS Bundle with strict structural & cross-resource checks."""
    schema_errors: List[str] = []
    mismatch_errors: List[str] = []
    coverage_terminated = False
    trusted_codes: Set[str] = set()
    sensitive_tokens: Set[str] = set()

    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
        return {
            "valid_schema": False,
            "schema_errors": ["Root resource must have resourceType == 'Bundle'"],
            "mismatch_errors": [],
            "coverage_terminated": False,
            "trusted_codes": set(),
            "sensitive_tokens": set(),
        }

    b_type = bundle.get("type")
    if b_type not in VALID_BUNDLE_TYPES:
        schema_errors.append(f"Invalid Bundle.type: {b_type!r}")

    entries = bundle.get("entry")
    if not isinstance(entries, list) or not entries:
        schema_errors.append("Bundle.entry must be a non-empty list")
        entries = []

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    by_ref: Dict[str, Dict[str, Any]] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
            schema_errors.append(f"Bundle.entry[{idx}] missing resource object")
            continue
        res = entry["resource"]
        rtype = res.get("resourceType")
        rid = res.get("id")
        if not isinstance(rtype, str) or not rtype:
            schema_errors.append(f"Bundle.entry[{idx}].resource missing resourceType")
            continue
        by_type.setdefault(rtype, []).append(res)
        if isinstance(rid, str) and rid:
            by_ref[f"{rtype}/{rid}"] = res

    for req_type in ("Patient", "Coverage", "Claim"):
        if req_type not in by_type:
            schema_errors.append(f"Bundle missing required FHIR R4 resource: {req_type}")

    patient = (by_type.get("Patient") or [None])[0]
    claim = (by_type.get("Claim") or [None])[0]
    claim_response = (by_type.get("ClaimResponse") or [None])[0]
    # Resolve Coverage by Claim.insurance[0].coverage.reference first (prevent decoy Coverage bypass)
    coverage = None
    if isinstance(claim, dict) and isinstance(claim.get("insurance"), list) and claim["insurance"]:
        first_ins = claim["insurance"][0]
        if isinstance(first_ins, dict) and isinstance(first_ins.get("coverage"), dict):
            ref = first_ins["coverage"].get("reference")
            if isinstance(ref, str) and ref in by_ref and by_ref[ref].get("resourceType") == "Coverage":
                coverage = by_ref[ref]
    if coverage is None:
        coverage = (by_type.get("Coverage") or [None])[0]

    # Collect HIPAA-18 identifiers from Patient and Coverage
    if isinstance(patient, dict):
        for name_obj in patient.get("name") or []:
            if isinstance(name_obj, dict):
                family = str(name_obj.get("family") or "").strip()
                given = [str(g).strip() for g in (name_obj.get("given") or []) if str(g).strip()]
                if family and given:
                    sensitive_tokens.add(f"{family}^{given[0]}")
                    sensitive_tokens.add(f"{given[0]} {family}")
                    sensitive_tokens.add(f"{family}, {given[0]}")
                elif family:
                    sensitive_tokens.add(family)
        if isinstance(patient.get("birthDate"), str) and patient["birthDate"].strip():
            sensitive_tokens.add(patient["birthDate"].strip())
        for ident in patient.get("identifier") or []:
            if isinstance(ident, dict) and isinstance(ident.get("value"), str) and ident["value"].strip():
                sensitive_tokens.add(ident["value"].strip())
        for addr in patient.get("address") or []:
            if isinstance(addr, dict):
                for line in addr.get("line") or []:
                    if isinstance(line, str) and line.strip():
                        sensitive_tokens.add(line.strip())
                if isinstance(addr.get("postalCode"), str) and addr["postalCode"].strip():
                    sensitive_tokens.add(addr["postalCode"].strip())
        for tel in patient.get("telecom") or []:
            if isinstance(tel, dict) and isinstance(tel.get("value"), str) and tel["value"].strip():
                sensitive_tokens.add(tel["value"].strip())

    if isinstance(coverage, dict):
        sub_id = str(coverage.get("subscriberId") or "").strip()
        if sub_id:
            sensitive_tokens.add(sub_id)

    # Validate Claim structure (strictly rejecting non-dict fields and invented Claim.insurance[].subscriberId)
    claim_dos_start: Optional[date] = None
    claim_dos_end: Optional[date] = None
    claim_total_val: Optional[float] = None
    if isinstance(claim, dict):
        if "billablePeriod" in claim:
            bp = claim.get("billablePeriod")
            if not isinstance(bp, dict):
                schema_errors.append(f"Claim.billablePeriod must be a Period object, got {type(bp).__name__}")
            else:
                if bp.get("start"):
                    claim_dos_start = _parse_iso_date(str(bp["start"]))
                    if claim_dos_start is None:
                        schema_errors.append(f"Invalid Claim.billablePeriod.start: {bp['start']!r}")
                if bp.get("end"):
                    claim_dos_end = _parse_iso_date(str(bp["end"]))
                    if claim_dos_end is None:
                        schema_errors.append(f"Invalid Claim.billablePeriod.end: {bp['end']!r}")
        if claim_dos_start and claim_dos_end and claim_dos_end < claim_dos_start:
            schema_errors.append("Claim.billablePeriod.end precedes start")

        if "total" in claim:
            total_obj = claim.get("total")
            if not isinstance(total_obj, dict):
                schema_errors.append(f"Claim.total must be a Money object, got {type(total_obj).__name__}")
            elif "value" in total_obj:
                parsed_total = _parse_finite_json_number(total_obj.get("value"))
                if parsed_total is None:
                    schema_errors.append(f"Non-finite or invalid Claim.total.value: {total_obj.get('value')!r}")
                else:
                    claim_total_val = parsed_total

        if "patient" in claim and not isinstance(claim.get("patient"), dict):
            schema_errors.append(f"Claim.patient must be a Reference object, got {type(claim.get('patient')).__name__}")

        ins_list = claim.get("insurance")
        if not isinstance(ins_list, list) or not ins_list:
            schema_errors.append("Claim.insurance must be a non-empty list")
        else:
            for idx, ins in enumerate(ins_list):
                if not isinstance(ins, dict):
                    schema_errors.append(f"Claim.insurance[{idx}] must be an object")
                    continue
                if "subscriberId" in ins:
                    schema_errors.append(
                        f"Non-conformant FHIR R4 field Claim.insurance[{idx}].subscriberId (subscriberId belongs on Coverage)"
                    )
                cov_obj = ins.get("coverage")
                cov_ref = cov_obj.get("reference") if isinstance(cov_obj, dict) else None
                if not isinstance(cov_ref, str) or not cov_ref.startswith("Coverage/"):
                    schema_errors.append(f"Claim.insurance[{idx}].coverage.reference must target Coverage/<id>")
                elif cov_ref not in by_ref:
                    mismatch_errors.append(f"Claim references missing {cov_ref}")

        # Extract trusted structured codes from Claim.diagnosis & Claim.item
        for diag in claim.get("diagnosis") or []:
            if not isinstance(diag, dict):
                continue
            cc = diag.get("diagnosisCodeableConcept")
            if not isinstance(cc, dict):
                continue
            for coding in cc.get("coding") or []:
                if isinstance(coding, dict):
                    code = str(coding.get("code") or "").strip().upper()
                    if code:
                        trusted_codes.add(code)
        for item in claim.get("item") or []:
            if not isinstance(item, dict):
                continue
            cc = item.get("productOrService")
            if not isinstance(cc, dict):
                continue
            for coding in cc.get("coding") or []:
                if isinstance(coding, dict):
                    code = str(coding.get("code") or "").strip().upper()
                    if code:
                        trusted_codes.add(code)

    # Cross-check Claim vs Coverage beneficiary & effective period
    if isinstance(claim, dict) and isinstance(coverage, dict):
        claim_pat_obj = claim.get("patient")
        cov_ben_obj = coverage.get("beneficiary")
        if "beneficiary" in coverage and not isinstance(cov_ben_obj, dict):
            schema_errors.append(f"Coverage.beneficiary must be a Reference object, got {type(cov_ben_obj).__name__}")
        claim_pat_ref = str(claim_pat_obj.get("reference") or "").strip() if isinstance(claim_pat_obj, dict) else ""
        cov_ben_ref = str(cov_ben_obj.get("reference") or "").strip() if isinstance(cov_ben_obj, dict) else ""
        if claim_pat_ref and cov_ben_ref and claim_pat_ref != cov_ben_ref:
            mismatch_errors.append(f"Claim.patient ({claim_pat_ref}) != Coverage.beneficiary ({cov_ben_ref})")

        cov_status = str(coverage.get("status") or "").strip().lower()
        raw_cov_period = coverage.get("period")
        if raw_cov_period is not None and not isinstance(raw_cov_period, dict):
            schema_errors.append(f"Coverage.period must be a Period object, got {type(raw_cov_period).__name__}")
            cov_period = {}
        else:
            cov_period = raw_cov_period or {}
        cov_start = _parse_iso_date(str(cov_period.get("start") or "")) if cov_period.get("start") else None
        cov_end = _parse_iso_date(str(cov_period.get("end") or "")) if cov_period.get("end") else None
        if cov_period.get("start") and cov_start is None:
            schema_errors.append(f"Invalid Coverage.period.start: {cov_period.get('start')!r}")
        if cov_period.get("end") and cov_end is None:
            schema_errors.append(f"Invalid Coverage.period.end: {cov_period.get('end')!r}")

        if cov_status in {"cancelled", "entered-in-error"}:
            coverage_terminated = True
        elif claim_dos_start and cov_end and claim_dos_start > cov_end:
            coverage_terminated = True
        elif claim_dos_start and cov_start and claim_dos_start < cov_start:
            coverage_terminated = True
        elif claim_dos_end and cov_end and claim_dos_end > cov_end:
            coverage_terminated = True

    # Validate ClaimResponse (if present) — strictly enforce FHIR R4 CodeableConcept on total[].category
    if isinstance(claim_response, dict):
        cr_pat_obj = claim_response.get("patient")
        if cr_pat_obj is not None and not isinstance(cr_pat_obj, dict):
            schema_errors.append(f"ClaimResponse.patient must be a Reference object, got {type(cr_pat_obj).__name__}")
            cr_pat_ref = ""
        else:
            cr_pat_ref = str((cr_pat_obj or {}).get("reference") or "").strip()
        if isinstance(claim, dict):
            claim_pat_obj = claim.get("patient")
            claim_pat_ref = str(claim_pat_obj.get("reference") or "").strip() if isinstance(claim_pat_obj, dict) else ""
            if cr_pat_ref and claim_pat_ref and cr_pat_ref != claim_pat_ref:
                mismatch_errors.append(f"ClaimResponse.patient ({cr_pat_ref}) != Claim.patient ({claim_pat_ref})")

        submitted_val: Optional[float] = None
        for idx, total_entry in enumerate(claim_response.get("total") or []):
            if not isinstance(total_entry, dict):
                schema_errors.append(f"ClaimResponse.total[{idx}] must be an object")
                continue
            cat = total_entry.get("category")
            if not isinstance(cat, dict) or not isinstance(cat.get("coding"), list) or not cat["coding"]:
                schema_errors.append(
                    f"ClaimResponse.total[{idx}].category must be a FHIR R4 CodeableConcept with coding[], got {type(cat).__name__}"
                )
                continue
            cat_codes = {str((c or {}).get("code") or "").strip().lower() for c in cat["coding"] if isinstance(c, dict)}
            if "submitted" in cat_codes:
                amt_obj = total_entry.get("amount")
                amt_raw = amt_obj.get("value") if isinstance(amt_obj, dict) else None
                parsed_sub = _parse_finite_json_number(amt_raw)
                if parsed_sub is None:
                    schema_errors.append(f"Non-finite or invalid ClaimResponse.total[{idx}].amount.value: {amt_raw!r}")
                else:
                    submitted_val = parsed_sub

        if claim_total_val is not None and submitted_val is not None and abs(claim_total_val - submitted_val) > 0.01:
            mismatch_errors.append(
                f"Claim.total ({claim_total_val:.2f}) != ClaimResponse.total[submitted] ({submitted_val:.2f})"
            )

        # Structured adjudication reason codes ONLY (never processNote prose!)
        for item in claim_response.get("item") or []:
            if not isinstance(item, dict):
                continue
            for adj in item.get("adjudication") or []:
                if not isinstance(adj, dict):
                    continue
                reason = adj.get("reason")
                if not isinstance(reason, dict):
                    continue
                for coding in reason.get("coding") or []:
                    if isinstance(coding, dict):
                        code = str(coding.get("code") or "").strip().upper()
                        if code:
                            trusted_codes.add(code)

    return {
        "valid_schema": not schema_errors,
        "schema_errors": schema_errors,
        "mismatch_errors": mismatch_errors,
        "coverage_terminated": coverage_terminated,
        "trusted_codes": trusted_codes,
        "sensitive_tokens": sensitive_tokens,
    }
