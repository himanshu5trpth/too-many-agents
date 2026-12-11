"""Verify one research citation with a deterministic Class 5 worker.

Run as ``python -m tma.workers.bibtex_verify`` or execute this script with
Python. Stdin takes one JSON object with required strings ``claim_id`` and
``doi``. Optional fields are ``title`` (str), ``year`` (int), ``authors``
(list[str], context only), ``bibtex_files`` (list[str] of local paths),
``crossref`` (bool, default false), and ``timeout`` (seconds, default 10.0,
used only in Crossref mode).

The worker prints one JSON receipt with ``claim_id``, normalized ``doi``,
``status`` (VERIFIED, FAIL, or UNVERIFIED), ``checks``, ``diagnostics``,
``evidence`` (positive and negative counts), ``sha256``, ``source``
(bibtex or crossref), and a UTC ISO-8601 ``timestamp``. Each check contains
``field``, ``expected``, ``actual``, and ``result`` (match, mismatch, missing,
or skipped). The SHA-256 covers the sorted, compact UTF-8 JSON of all receipt
fields except ``sha256`` itself.

Offline mode makes zero network calls. For the same input and BibTeX files,
only the timestamp and the SHA-256 that covers it can vary. When multiple
entries share a DOI, the worker uses the first match in file and entry order.

Exit 0 means VERIFIED or UNVERIFIED, and exit 1 means FAIL. Invalid input
exits 2 and prints one JSON error to stderr with empty stdout.
"""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any, Iterator
import unicodedata

if TYPE_CHECKING:
    from tma.world_model import ATMS


_DOI_PREFIX = re.compile(r"^(?:(?:https?://)?(?:dx\.)?doi\.org/|doi:)")
_DOI_FORMAT = re.compile(r"10\.[0-9]{4,9}/[^\s\x00-\x1f\x7f]+")
_BIB_ENTRY = re.compile(r"%[^\n]*|@([a-z][a-z0-9_-]*)\s*([{(])", re.IGNORECASE)
_BIB_TYPES = {"article", "inproceedings", "book", "misc"}
_BIB_FIELDS = {"doi", "title", "year", "author"}


def _normalize_doi(value: str) -> str:
    return _DOI_PREFIX.sub("", value.strip().lower(), count=1).strip()


def _normalize_title(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold().replace("{", "").replace("}", "")
    words = (" " if unicodedata.category(char).startswith("P") else char for char in value)
    return " ".join("".join(words).split())


def _bibtex_parts(text: str, position: int, closing: str) -> tuple[list[str], int]:
    """Split an entry at commas outside braced and quoted values."""
    parts: list[str] = []
    part: list[str] = []
    depth = 0
    quoted = False
    while position < len(text):
        char = text[position]
        position += 1
        if char == "\\" and position < len(text):
            part.extend((char, text[position]))
            position += 1
            continue
        if depth == 0 and not quoted:
            if char == "%":
                newline = text.find("\n", position)
                position = len(text) if newline == -1 else newline
                continue
            if char == closing or char == ",":
                parts.append("".join(part).strip())
                part.clear()
                if char == closing:
                    return parts, position
                continue
        if char == "{":
            depth += 1
        elif char == "}" and depth:
            depth -= 1
        elif char == '"' and depth == 0:
            quoted = not quoted
        part.append(char)
    return [], position


def _bibtex_entries(text: str) -> Iterator[dict[str, str]]:
    position = 0
    while (match := _BIB_ENTRY.search(text, position)) is not None:
        position = match.end()
        kind, opening = match.groups()
        if kind is None:
            continue
        parts, position = _bibtex_parts(text, position, "}" if opening == "{" else ")")
        if not parts or not parts[0] or kind.lower() not in _BIB_TYPES:
            continue

        entry = {"key": parts[0]}
        for part in parts[1:]:
            name, separator, value = part.partition("=")
            name = name.strip().lower()
            if separator and name in _BIB_FIELDS:
                value = value.strip()
                if (value.startswith("{") and value.endswith("}")) or (
                    value.startswith('"') and value.endswith('"')
                ):
                    value = value[1:-1]
                entry[name] = value
        yield entry


def _find_bibtex(doi: str, paths: list[str]) -> tuple[dict[str, Any] | None, bool, list[str]]:
    readable = False
    diagnostics = []
    for path in paths:
        try:
            contents = Path(path).read_text(encoding="utf-8-sig")
        except (OSError, ValueError):
            diagnostics.append(f"Unable to read BibTeX file {path!r} as UTF-8.")
            continue
        readable = True
        for entry in _bibtex_entries(contents):
            if _normalize_doi(entry.get("doi", "")) != doi:
                continue
            try:
                year = int(entry.get("year", "").strip())
            except ValueError:
                year = None
            return {"doi": doi, "title": entry.get("title"), "year": year}, readable, diagnostics
    if not paths:
        diagnostics.append("No BibTeX files provided in bibtex_files.")
    return None, readable, diagnostics


def _fetch_crossref(doi: str, timeout: float) -> tuple[dict[str, Any] | None, str | None]:
    from http.client import HTTPException
    from urllib.error import HTTPError
    from urllib.parse import quote
    from urllib.request import Request, urlopen

    request = Request(
        f"https://api.crossref.org/works/{quote(doi, safe='/')}",
        headers={
            "Accept": "application/json",
            "User-Agent": "TooManyAgents/0.1 (+https://github.com/himanshu5trpth/too-many-agents)",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.getcode()
            if status != 200:
                return None, f"Crossref returned HTTP {status} for DOI {doi!r}."
            payload = json.load(response)
    except HTTPError as exc:
        exc.close()
        return None, f"Crossref returned HTTP {exc.code} for DOI {doi!r}."
    except (OSError, HTTPException, OverflowError):
        return None, f"Crossref unavailable for DOI {doi!r}."
    except (ValueError, RecursionError):
        return None, f"Crossref returned invalid JSON for DOI {doi!r}."

    work = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(work, dict) or payload.get("status", "ok") != "ok":
        return None, f"Crossref returned no work record for DOI {doi!r}."

    titles = work.get("title")
    title = titles[0] if isinstance(titles, list) and titles and isinstance(titles[0], str) else None
    year = None
    for date_field in ("published", "issued", "published-print", "published-online"):
        date = work.get(date_field)
        parts = date.get("date-parts") if isinstance(date, dict) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            if type(parts[0][0]) is int:
                year = parts[0][0]
                break

    returned_doi = work.get("DOI")
    if isinstance(returned_doi, str) and _DOI_FORMAT.fullmatch(_normalize_doi(returned_doi)):
        return {"doi": _normalize_doi(returned_doi), "title": title, "year": year}, None
    if "DOI" not in work and (title or year is not None):
        # A successful DOI-specific lookup can contain metadata without echoing the identifier.
        return {"doi": doi, "title": title, "year": year}, None
    return None, f"Crossref returned no usable work record for DOI {doi!r}."


def _validate_claim(claim: object) -> None:
    if not isinstance(claim, dict):
        raise ValueError("Expected one claim-citation JSON object.")
    for field in ("claim_id", "doi"):
        if not isinstance(claim.get(field), str):
            raise ValueError(f"{field} is required and must be a string.")
    if "title" in claim and not isinstance(claim["title"], str):
        raise ValueError("title must be a string.")
    if "year" in claim and type(claim["year"]) is not int:
        raise ValueError("year must be an integer.")
    for field in ("authors", "bibtex_files"):
        if field in claim:
            values = claim[field]
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"{field} must be a list of strings.")
    crossref = claim.get("crossref", False)
    if type(crossref) is not bool:
        raise ValueError("crossref must be a boolean.")
    if crossref:
        timeout = claim.get("timeout", 10.0)
        if type(timeout) not in (float, int) or not 0 < timeout < float("inf"):
            raise ValueError("timeout must be a positive, finite number of seconds.")


def _metadata_check(
    field: str, expected: str | int | None, actual: str | int | None, diagnostics: list[str]
) -> dict[str, Any]:
    label = "DOI" if field == "doi" else field.capitalize()
    if expected is None:
        result = "skipped"
    elif actual is None or actual == "":
        result = "missing"
        diagnostics.append(f"{label} missing from source: claimed {expected!r}.")
    elif field == "title" and _normalize_title(str(expected)) == _normalize_title(str(actual)):
        result = "match"
    elif field != "title" and expected == actual:
        result = "match"
    else:
        result = "mismatch"
        diagnostics.append(f"{label} mismatch: claimed {expected!r}, found {actual!r}.")
    return {"field": field, "expected": expected, "actual": actual, "result": result}


def verify_claim(claim: dict[str, Any]) -> dict[str, Any]:
    """Return an offline BibTeX or opt-in Crossref receipt for one claim."""
    _validate_claim(claim)
    doi = _normalize_doi(claim["doi"])
    source = "crossref" if claim.get("crossref", False) else "bibtex"
    diagnostics: list[str] = []
    work = None
    if not _DOI_FORMAT.fullmatch(doi):
        doi_result = "mismatch"
        diagnostics.append(f"Invalid DOI format: {doi!r}.")
    elif source == "crossref":
        work, problem = _fetch_crossref(doi, claim.get("timeout", 10.0))
        doi_result = "skipped"
        if problem is not None:
            diagnostics.append(problem)
    else:
        work, readable, diagnostics = _find_bibtex(doi, claim.get("bibtex_files", []))
        doi_result = "skipped"
        if work is None and readable:
            doi_result = "missing"
            diagnostics.append(f"DOI {doi!r} not found in any readable BibTeX file.")

    if work is not None:
        doi_check = _metadata_check("doi", doi, work["doi"], diagnostics)
    else:
        doi_check = {"field": "doi", "expected": doi, "actual": None, "result": doi_result}
    checks = [doi_check]
    for field in ("title", "year"):
        expected = claim.get(field)
        if work is not None and doi_check["result"] == "match":
            checks.append(_metadata_check(field, expected, work[field], diagnostics))
        else:
            checks.append({"field": field, "expected": expected, "actual": None, "result": "skipped"})

    matched = sum(check["result"] == "match" for check in checks)
    failed = sum(check["result"] in {"mismatch", "missing"} for check in checks)
    status = "UNVERIFIED"
    if failed:
        status = "FAIL"
    elif matched:
        status = "VERIFIED"

    receipt = {
        "claim_id": claim["claim_id"],
        "doi": doi,
        "status": status,
        "checks": checks,
        "diagnostics": diagnostics,
        "evidence": {"positive": matched if status == "VERIFIED" else 0, "negative": failed},
        "source": source,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    receipt["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return receipt


def receipt_to_evidence(receipt: dict[str, Any]) -> tuple[int, int]:
    """Return the (positive, negative) counts for Opinion.from_evidence."""
    return receipt["evidence"]["positive"], receipt["evidence"]["negative"]


def apply_receipt_to_atms(atms: ATMS, receipt: dict[str, Any]) -> set[str]:
    """Retract the failed claim assumption and return its invalidated nodes."""
    if receipt["status"] == "FAIL":
        return atms.mark_nogood({receipt["claim_id"]})
    return set()


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}.")


def main() -> int:
    try:
        claim = json.load(sys.stdin.buffer, parse_constant=_invalid_constant)
        receipt = verify_claim(claim)
    except (ValueError, RecursionError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(receipt))
    return int(receipt["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
