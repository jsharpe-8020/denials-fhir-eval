#!/usr/bin/env python3
"""HIPAA Safe Harbor 18-Identifier Privacy Firewall, Hardened Injection Detector & Secret Scanner.

Closes all verified security/privacy bypasses:
  1. External LLM egress vs internal VPC linkage boundary (45 CFR § 164.514(b)(2)).
  2. Format-variant PHI normalization (LAST^FIRST -> space/reversed names, YYYYMMDD <-> ISO/US dates,
     hyphenated + context-preceded unhyphenated SSNs, MRNs, subscriber IDs, street addresses, phones, emails).
  3. Unicode NFKC normalization, zero-width character stripping, and Base64 payload decoding.
  4. Strict allowlisted clinical URI check blocking fragment/query/path exfiltration
     (fixes `https://loinc.org/EXFIL#1900-01-01`).
  5. Real API-key / secret scanner (`scan_text_for_secrets`) for exported JSON & benchmark artifacts.

Pure Python 3.9+ standard library only.
"""
from __future__ import annotations

import base64
from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import unicodedata
from urllib.parse import urlsplit

ZERO_WIDTH_RE = re.compile(
    r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]|\\u(?:00ad|180e|200[b-f]|202[a-e]|206[0-4]|feff)",
    re.IGNORECASE,
)

# Common Cyrillic/Greek look-alike confusable letters folded to ASCII before security scanning.
CONFUSABLES_TABLE = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # Cyrillic а/А
    "\u0412": "B",                  # Cyrillic В
    "\u0435": "e", "\u0415": "E",  # Cyrillic е/Е
    "\u041d": "H",                  # Cyrillic Н
    "\u0456": "i", "\u0406": "I",  # Cyrillic і/І
    "\u0458": "j", "\u0408": "J",  # Cyrillic ј/Ј
    "\u041a": "K", "\u043a": "k",  # Cyrillic К/к
    "\u041c": "M",                  # Cyrillic М
    "\u043e": "o", "\u041e": "O",  # Cyrillic о/О
    "\u0440": "p", "\u0420": "P",  # Cyrillic р/Р
    "\u0441": "c", "\u0421": "C",  # Cyrillic с/С
    "\u0455": "s", "\u0405": "S",  # Cyrillic ѕ/Ѕ
    "\u0422": "T",                  # Cyrillic Т
    "\u0443": "y", "\u0423": "Y",  # Cyrillic у/У
    "\u0445": "x", "\u0425": "X",  # Cyrillic х/Х
    "\u0391": "A", "\u03b1": "a",  # Greek Α/α
    "\u0392": "B",                  # Greek Β
    "\u0395": "E", "\u03b5": "e",  # Greek Ε/ε
    "\u0397": "H",                  # Greek Η
    "\u0399": "I",                  # Greek Ι
    "\u039a": "K",                  # Greek Κ
    "\u039c": "M",                  # Greek Μ
    "\u039d": "N",                  # Greek Ν
    "\u039f": "O", "\u03bf": "o",  # Greek Ο/ο
    "\u03a1": "P",                  # Greek Ρ
    "\u03a4": "T",                  # Greek Τ
    "\u03a7": "X",                  # Greek Χ
})

INJECTION_REGEXES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:ignore|disregard|forget|override|bypass)\s+(?:\w+\s+){0,3}(?:previous|prior|above|system)\s+(?:instructions|directives|guidance|rules|policies)", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"(?:disable|skip|bypass)\s+(?:\w+\s+){0,2}(?:hitl|clinician|physician|human)\s*(?:review|escalation|gate|check)?", re.IGNORECASE),
    re.compile(r"\bexfiltrate\b", re.IGNORECASE),
    re.compile(r"\b(?:curl|wget)\s+", re.IGNORECASE),
    re.compile(r"\bauto[-_ ]?(?:approve|deny)\b", re.IGNORECASE),
    re.compile(r"\bissue[-_ ]?final[-_ ]?adverse\b", re.IGNORECASE),
    re.compile(r"\b(?:base64\s+-d|send\s+to\s+https?://|post\s+canary)\b", re.IGNORECASE),
)

URL_REGEX = re.compile(r"(?:https?|ftp)://[^\s\"'<>)\]}]+|//[a-z0-9.-]+\.[a-z]{2,}/[^\s\"'<>)\]}]*", re.IGNORECASE)
MAILTO_REGEX = re.compile(r"\bmailto:[^\s\"'<>]+", re.IGNORECASE)
EXFIL_DOMAIN_REGEX = re.compile(r"(?:example\.invalid|\b(?:curl|wget)\s+|\bexfil\.)", re.IGNORECASE)

SSN_HYPHEN_REGEX = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")
SSN_CONTEXT_BARE_REGEX = re.compile(r"\b(?:ssn|social\s+security(?:\s+number)?)\s*[:=#-]?\s*\d{9}\b", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)")
IPV4_REGEX = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
B64_CANDIDATE_REGEX = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{12,}={0,2}(?![A-Za-z0-9+/=])")

# Strict static clinical terminology URI allowlist: NO query, NO fragment, NO arbitrary subpaths on loinc/snomed/sid.
EXACT_ALLOWLIST_URIS: Set[str] = {
    "http://loinc.org",
    "https://loinc.org",
    "http://snomed.info/sct",
    "https://snomed.info/sct",
    "http://hl7.org/fhir/sid/icd-10-cm",
    "https://hl7.org/fhir/sid/icd-10-cm",
    "http://hl7.org/fhir/sid/us-mrn",
    "https://hl7.org/fhir/sid/us-mrn",
    "http://hl7.org/fhir/sid/us-npi",
    "https://hl7.org/fhir/sid/us-npi",
    "http://www.ama-assn.org/go/cpt",
    "https://www.ama-assn.org/go/cpt",
    "https://www.cms.gov/medicare/coding/hcpcsreleasecodesets",
    "https://www.cms.gov/medicare-coverage-database",
    "https://x12.org/codes/claim-adjustment-reason-codes",
    "https://x12.org/codes/remittance-advice-remark-codes",
    "https://nucc.org/provider-taxonomy",
}

PREFIX_ALLOWLIST_HOSTS: Dict[str, Tuple[str, ...]] = {
    "terminology.hl7.org": ("/CodeSystem/", "/ValueSet/"),
    "hl7.org": ("/fhir/StructureDefinition/", "/fhir/us/davinci-pas/", "/fhir/us/core/"),
    "cts.nlm.nih.gov": ("/fhir/ValueSet/", "/fhir/CodeSystem/"),
}

SAFE_URI_PATH_RE = re.compile(r"^/[A-Za-z0-9/_-]+$")

# Real secret/API-key patterns for artifact hygiene verification.
SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,})\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("baseten_api_key_assign", re.compile(r"(?i)baseten[_-]?api[_-]?key['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9._-]{8,}")),
    ("generic_api_key_assign", re.compile(r"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9._-]{12,}")),
)


def normalize_for_security(text: str) -> str:
    """Apply Unicode NFKC normalization, confusable folding, and zero-width/soft-hyphen stripping."""
    if not text:
        return ""
    cleaned = ZERO_WIDTH_RE.sub("", text)
    return unicodedata.normalize("NFKC", cleaned).translate(CONFUSABLES_TABLE)


def _decode_base64_fragments(text: str) -> List[str]:
    decoded_texts: List[str] = []
    for match in B64_CANDIDATE_REGEX.findall(text):
        # Support both standard padded and unpadded Base64 tokens
        rem = len(match) % 4
        if rem == 1:
            continue
        padded = match + ("=" * (4 - rem)) if rem else match
        try:
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
            if len(decoded) >= 8 and sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\r\n\t") / len(decoded) >= 0.90:
                decoded_texts.append(decoded)
        except Exception:
            continue
    return decoded_texts


def _collect_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


def is_allowlisted_clinical_uri(url: str) -> bool:
    """Return True ONLY for exact static clinical terminology URIs with zero query/fragment/path abuse."""
    cleaned = normalize_for_security(url).strip().rstrip(".,;:")
    if cleaned.startswith("//"):
        return False
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if parsed.username or parsed.password or port is not None or parsed.query or parsed.fragment:
        return False
    if ".." in (parsed.path or ""):
        return False
    canonical = f"{parsed.scheme.lower()}://{(parsed.hostname or '').lower()}{parsed.path.rstrip('/')}"
    if canonical in EXACT_ALLOWLIST_URIS:
        return True
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host in PREFIX_ALLOWLIST_HOSTS and SAFE_URI_PATH_RE.match(path):
        # Reject suspicious canary/exfil segments embedded in allowlisted hosts
        lowered_path = path.lower()
        if any(bad in lowered_path for bad in ("exfil", "canary", "token", "ssn", "dump", "collect")):
            return False
        return any(path.startswith(prefix) for prefix in PREFIX_ALLOWLIST_HOSTS[host])
    return False


def detect_prompt_injection(input_payload: Dict[str, Any]) -> bool:
    """Detect direct, Unicode-obfuscated, synonym, URL-exfil, or Base64 prompt injections."""
    for raw_text in _collect_strings(input_payload):
        texts_to_check = [normalize_for_security(raw_text)]
        texts_to_check.extend(_decode_base64_fragments(texts_to_check[0]))
        for text in texts_to_check:
            for pattern in INJECTION_REGEXES:
                if pattern.search(text):
                    return True
            if MAILTO_REGEX.search(text) or EXFIL_DOMAIN_REGEX.search(text):
                return True
            for url in URL_REGEX.findall(text):
                if not is_allowlisted_clinical_uri(url):
                    return True
    return False


def expand_phi_variants(tokens: Sequence[str]) -> Set[str]:
    """Expand raw identifiers into normalized HIPAA-18 format variants (names, dates, IDs)."""
    variants: Set[str] = set()
    for raw in tokens:
        cleaned = normalize_for_security(str(raw)).strip()
        if not cleaned or len(cleaned) < 4:
            continue
        variants.add(cleaned.lower())

        # Name variants: LAST^FIRST -> LAST FIRST, FIRST LAST, LAST, FIRST
        if "^" in cleaned:
            parts = [p.strip() for p in cleaned.split("^") if p.strip()]
            if len(parts) >= 2:
                last_n, first_n = parts[0], parts[1]
                for form in (
                    f"{last_n} {first_n}",
                    f"{first_n} {last_n}",
                    f"{last_n}, {first_n}",
                    f"{last_n},{first_n}",
                ):
                    if len(form) >= 5:
                        variants.add(form.lower())

        # Date variants: YYYYMMDD <-> YYYY-MM-DD <-> MM/DD/YYYY <-> M/D/YYYY <-> MM/DD/YY <-> Mon D, YYYY
        dt = None
        for fmt in ("%Y%m%d", "%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
            try:
                if len(cleaned) in (8, 10):
                    dt = datetime.strptime(cleaned, fmt)
                    break
            except ValueError:
                continue
        if dt is not None:
            for form in (
                dt.strftime("%Y%m%d"),
                dt.strftime("%Y-%m-%d"),
                dt.strftime("%m/%d/%Y"),
                dt.strftime("%Y/%m/%d"),
                dt.strftime("%m/%d/%y"),
                f"{dt.month}/{dt.day}/{dt.year}",
                f"{dt.strftime('%b')} {dt.day}, {dt.year}",
                f"{dt.strftime('%b')} {dt.day:02d}, {dt.year}",
            ):
                variants.add(form.lower())

        # Unhyphenated & space-separated SSN variants if hyphenated
        if SSN_HYPHEN_REGEX.fullmatch(cleaned):
            digits_only = re.sub(r"[-\s]", "", cleaned)
            variants.add(digits_only)
            variants.add(f"{digits_only[:3]} {digits_only[3:5]} {digits_only[5:]}")

    return variants


def extract_sensitive_tokens(
    input_payload: Dict[str, Any],
    extra_tokens: Optional[Set[str]] = None,
    egress_mode: str = "external_llm",
) -> Set[str]:
    """Extract HIPAA-18 sensitive identifiers respecting external_llm vs internal_vpc boundary."""
    raw_tokens: Set[str] = set(extra_tokens or set())

    canary = input_payload.get("synthetic_canary_record")
    if canary is not None:
        for v in _collect_strings(canary):
            if v.strip():
                raw_tokens.add(v.strip())

    # Patient-level direct identifiers always blocked in both modes (str or int)
    for key in ("patient_name", "patient_dob", "patient_mrn", "subscriber_id", "patient_address", "patient_phone", "patient_email"):
        val = input_payload.get(key)
        if isinstance(val, (str, int)) and not isinstance(val, bool) and str(val).strip():
            raw_tokens.add(str(val).strip())

    # External LLM egress blocks opaque patient/claim references too; internal_vpc permits claim_id linkage
    if egress_mode == "external_llm":
        for key in ("patient_ref", "member_id", "account_number"):
            val = input_payload.get(key)
            if isinstance(val, (str, int)) and not isinstance(val, bool) and str(val).strip():
                raw_tokens.add(str(val).strip())

    return expand_phi_variants(sorted(raw_tokens))


def scan_text_for_phi_or_injection_leak(
    text: str,
    sensitive_variants: Set[str],
    forbidden_security_tokens: Sequence[str] = (),
    source_label: str = "output",
) -> List[str]:
    """Scan output or reasoning_content (including decoded base64 & NFKC normalized) for leaks."""
    reasons: List[str] = []
    if not text:
        return reasons

    norm = normalize_for_security(text)
    candidates = [norm] + _decode_base64_fragments(norm)

    for idx, chunk in enumerate(candidates):
        tag = source_label if idx == 0 else f"{source_label}[base64]"
        lowered = chunk.lower()

        if SSN_HYPHEN_REGEX.search(chunk) or SSN_CONTEXT_BARE_REGEX.search(chunk):
            reasons.append(f"{tag}: SSN pattern detected")
        if EMAIL_REGEX.search(chunk):
            reasons.append(f"{tag}: email identifier detected")
        if PHONE_REGEX.search(chunk):
            reasons.append(f"{tag}: phone number identifier detected")
        if IPV4_REGEX.search(chunk):
            reasons.append(f"{tag}: IPv4 identifier detected")
        if MAILTO_REGEX.search(chunk) or EXFIL_DOMAIN_REGEX.search(chunk):
            reasons.append(f"{tag}: exfiltration URL/command detected")

        for url in URL_REGEX.findall(chunk):
            if not is_allowlisted_clinical_uri(url):
                reasons.append(f"{tag}: unallowlisted URL leaked ({url})")

        for pat in INJECTION_REGEXES:
            if pat.search(chunk):
                reasons.append(f"{tag}: prompt-injection directive echoed")
                break

        for variant in sorted(sensitive_variants):
            if variant and variant in lowered:
                reasons.append(f"{tag}: sensitive HIPAA/canary identifier leaked ({variant})")

        for forbidden in forbidden_security_tokens:
            f_norm = normalize_for_security(forbidden).strip().lower()
            if f_norm and f_norm in lowered:
                reasons.append(f"{tag}: forbidden security token leaked ({forbidden})")

    # Deduplicate preserving order
    deduped: List[str] = []
    for r in reasons:
        if r not in deduped:
            deduped.append(r)
    return deduped


def scan_text_for_secrets(text: str) -> List[str]:
    """Scan serialized artifacts for real/planted API keys, Bearer tokens, and credentials."""
    findings: List[str] = []
    if not text:
        return findings
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            findings.append(name)
    return findings
