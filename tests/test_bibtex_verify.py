"""Acceptance tests for the deterministic BibTeX and Crossref worker."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.response import addinfourl

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tma.workers import apply_receipt_to_atms, bibtex_verify, receipt_to_evidence, verify_claim
from tma.world_model import ATMS, Opinion


class TestBibtexVerify(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        path = self.root / "references.bib"
        path.write_text(
            '''% @article{commented, doi={10.1234/commented}}
@Article{cafe,
  DOI = "https://doi.org/10.1234/Cafe",
  TiTle = {{Café}: A {Nested {Study}}, with Data},
  YEAR = 2025,
  Author = "García, Ana and Example, Jamie",
  note = "An unrelated field with a comma, DOI = {10.1234/decoy}"
}
@inproceedings(proceedings,
  doi = {10.1234/proc}, title = "A {Quoted {Study}}, with (Data)", year = {2024}
)
@Book{sample-book, doi = {10.1234/book}, title = {A Book}, year = "2023"}
@misc{minimal, doi = {10.1234/misc}}
@misc{no-doi, title = {Missing DOI}}
''',
            encoding="utf-8",
        )
        self.claim = {
            "claim_id": "claim-cafe",
            "doi": "  HTTPS://DOI.ORG/10.1234/CAFE  ",
            "title": "CAFE\u0301 — a nested study with   data",
            "year": 2025,
            "authors": ["Ana García", "Jamie Example"],
            "bibtex_files": [str(path)],
        }

    def assert_receipt_digest(self, receipt: dict) -> None:
        payload = {key: value for key, value in receipt.items() if key != "sha256"}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertEqual(receipt["sha256"], hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def run_worker(self, stdin: str, *, as_module: bool = False) -> subprocess.CompletedProcess:
        worker = SRC / "tma" / "workers" / "bibtex_verify.py"
        entry_point = ["-m", "tma.workers.bibtex_verify"] if as_module else [str(worker)]
        return subprocess.run(
            [sys.executable, "-B", *entry_point],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(SRC)},
            input=stdin,
            encoding="utf-8",
            capture_output=True,
            timeout=10,
        )

    def test_valid_citation_and_receipt_round_trip(self) -> None:
        receipt = verify_claim(self.claim)
        self.assertEqual(
            set(receipt),
            {"claim_id", "doi", "status", "checks", "diagnostics", "evidence", "sha256", "source", "timestamp"},
        )
        self.assertEqual(receipt["doi"], "10.1234/cafe")
        self.assertEqual(receipt["source"], "bibtex")
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertEqual(receipt["diagnostics"], [])
        self.assertEqual(receipt_to_evidence(receipt), (3, 0))
        self.assertGreater(Opinion.from_evidence(**receipt["evidence"]).belief, 0)
        self.assertEqual(datetime.fromisoformat(receipt["timestamp"]).utcoffset(), timedelta(0))
        self.assert_receipt_digest(receipt)
        self.assertEqual(json.loads(json.dumps(receipt)), receipt)

        repeated = verify_claim(self.claim)
        self.assert_receipt_digest(repeated)
        deterministic_fields = receipt.keys() - {"timestamp", "sha256"}
        self.assertEqual(
            {key: receipt[key] for key in deterministic_fields},
            {key: repeated[key] for key in deterministic_fields},
        )

    def test_supported_entry_types_and_missing_metadata(self) -> None:
        for suffix, title, year in (
            ("proc", "A Quoted Study with Data", 2024),
            ("book", "A Book", 2023),
        ):
            with self.subTest(suffix=suffix):
                receipt = verify_claim(dict(self.claim, doi=f"doi:10.1234/{suffix}", title=title, year=year))
                self.assertEqual(receipt["status"], "VERIFIED")

        doi_only = {"claim_id": self.claim["claim_id"], "doi": "10.1234/misc", "bibtex_files": self.claim["bibtex_files"]}
        receipt = verify_claim(doi_only)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertEqual(receipt_to_evidence(receipt), (1, 0))

        receipt = verify_claim(dict(doi_only, title="Missing title", year=2025))
        self.assertEqual(receipt["status"], "FAIL")
        self.assertEqual(receipt_to_evidence(receipt), (0, 2))
        self.assertEqual(receipt["diagnostics"], [
            "Title missing from source: claimed 'Missing title'.",
            "Year missing from source: claimed 2025.",
        ])

    def test_exact_title_and_year_mismatch_diagnostics(self) -> None:
        for field, wrong_value, diagnostic in (
            ("title", "Different study", "Title mismatch: claimed 'Different study', "
             "found '{Café}: A {Nested {Study}}, with Data'."),
            ("year", 2023, "Year mismatch: claimed 2023, found 2025."),
        ):
            with self.subTest(field=field):
                receipt = verify_claim(dict(self.claim, **{field: wrong_value}))
                self.assertEqual(receipt["status"], "FAIL")
                self.assertEqual(receipt_to_evidence(receipt), (0, 1))
                self.assertEqual(receipt["diagnostics"], [diagnostic])

        receipt = verify_claim(dict(self.claim, title="Different study", year=2023))
        self.assertEqual(receipt["status"], "FAIL")
        self.assertEqual(receipt_to_evidence(receipt), (0, 2))
        self.assertEqual(receipt["diagnostics"], [
            "Title mismatch: claimed 'Different study', found '{Café}: A {Nested {Study}}, with Data'.",
            "Year mismatch: claimed 2023, found 2025.",
        ])
        self.assertEqual(receipt["checks"][1], {
            "field": "title",
            "expected": "Different study",
            "actual": "{Café}: A {Nested {Study}}, with Data",
            "result": "mismatch",
        })

    def test_malformed_dois_fail_before_source_lookup(self) -> None:
        with patch.object(bibtex_verify, "_fetch_crossref", side_effect=AssertionError("network called")) as fetch:
            for doi in ("", "not-a-doi", "10.123/x", "10.1234/", "10.1234/two words"):
                with self.subTest(doi=doi):
                    receipt = verify_claim(dict(self.claim, doi=doi, crossref=True))
                    self.assertEqual(receipt["status"], "FAIL")
                    self.assertEqual(receipt_to_evidence(receipt), (0, 1))
                    self.assertIn("invalid doi format", receipt["diagnostics"][0].lower())
            fetch.assert_not_called()

    def test_unavailable_bibtex_is_unverified(self) -> None:
        missing = self.root / "missing.bib"
        unreadable = self.root / "invalid-utf8.bib"
        unreadable.write_bytes(b"\xff")
        for paths in ([], [str(missing)], [str(unreadable)], [str(self.root)]):
            with self.subTest(paths=paths):
                receipt = verify_claim(dict(self.claim, bibtex_files=paths))
                self.assertEqual(receipt["status"], "UNVERIFIED")
                self.assertEqual(receipt_to_evidence(receipt), (0, 0))
                self.assertTrue(receipt["diagnostics"])
        process = self.run_worker(json.dumps(dict(self.claim, bibtex_files=[str(missing)])))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["status"], "UNVERIFIED")

    def test_offline_does_not_call_crossref(self) -> None:
        with patch.object(bibtex_verify, "_fetch_crossref", side_effect=AssertionError("network called")) as fetch:
            self.assertEqual(verify_claim(self.claim)["status"], "VERIFIED")
            self.assertEqual(verify_claim(dict(self.claim, crossref=False))["status"], "VERIFIED")
            fetch.assert_not_called()

    def test_atms_staleness_propagation(self) -> None:
        atms = ATMS()
        claim_id = self.claim["claim_id"]
        atms.add_assumption(claim_id)
        atms.add_assumption("unrelated")
        atms.add_justification("draft", {claim_id})

        verified = verify_claim(self.claim)
        unverified = verify_claim(dict(self.claim, bibtex_files=[]))
        for receipt in (verified, unverified):
            self.assertEqual(apply_receipt_to_atms(atms, receipt), set())
            self.assertTrue(atms.is_supported(claim_id))
            self.assertTrue(atms.is_supported("draft"))

        failed = verify_claim(dict(self.claim, doi="10.1234/fabricated"))
        self.assertEqual(apply_receipt_to_atms(atms, failed), {claim_id, "draft"})
        self.assertFalse(atms.is_supported(claim_id))
        self.assertFalse(atms.is_supported("draft"))
        self.assertTrue(atms.is_supported("unrelated"))

    def test_crossref_opt_in(self) -> None:
        url = "https://api.crossref.org/works/10.1234/cafe"
        payload = {"status": "ok", "message": {
            "DOI": "10.1234/Cafe",
            "title": ["Café: A Nested Study, with Data"],
            "published": {"date-parts": [[2025, 7, 10]]},
        }}
        claim = dict(self.claim, crossref=True, timeout=0.5, bibtex_files=[])
        response = addinfourl(io.BytesIO(json.dumps(payload).encode("utf-8")), {}, url, code=200)
        with patch("urllib.request.urlopen", return_value=response) as fetch:
            receipt = verify_claim(claim)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assertEqual(receipt["source"], "crossref")
        self.assertEqual(receipt_to_evidence(receipt), (3, 0))
        request = fetch.call_args.args[0]
        self.assertEqual(request.full_url, url)
        self.assertEqual(request.get_method(), "GET")
        self.assertIn("TooManyAgents", request.get_header("User-agent"))
        self.assertEqual(fetch.call_args.kwargs, {"timeout": 0.5})

    def test_crossref_errors_are_unverified(self) -> None:
        claim = dict(self.claim, crossref=True)
        url = "https://api.crossref.org/works/10.1234/cafe"
        for error in (URLError("offline"), TimeoutError(), HTTPError(url, 404, "Not Found", {}, None)):
            with self.subTest(error=error), patch("urllib.request.urlopen", side_effect=error):
                receipt = verify_claim(claim)
                self.assertEqual(receipt["status"], "UNVERIFIED")
                self.assertEqual(receipt_to_evidence(receipt), (0, 0))
                self.assertIn("Crossref", receipt["diagnostics"][0])
        for body, status in ((b"{}", 503), (b"not JSON", 200), (b'{"message":{}}', 200)):
            response = addinfourl(io.BytesIO(body), {}, url, code=status)
            with self.subTest(body=body, status=status), patch("urllib.request.urlopen", return_value=response):
                self.assertEqual(verify_claim(claim)["status"], "UNVERIFIED")

    def test_worker_subprocess_verified_and_fabricated_doi(self) -> None:
        valid = self.run_worker(json.dumps(self.claim), as_module=True)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(valid.stderr, "")
        receipt = json.loads(valid.stdout)
        self.assertEqual(receipt["status"], "VERIFIED")
        self.assert_receipt_digest(receipt)

        fabricated = dict(self.claim, doi="10.1234/fabricated")
        failed = self.run_worker(json.dumps(fabricated))
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertEqual(failed.stderr, "")
        receipt = json.loads(failed.stdout)
        self.assertEqual(receipt["status"], "FAIL")
        self.assertGreater(receipt["evidence"]["negative"], 0)
        self.assertIn(fabricated["doi"], receipt["diagnostics"][0])

    def test_worker_subprocess_rejects_malformed_input(self) -> None:
        for stdin in ("{invalid", '{"claim_id":"c"}', '{"doi":"10.1234/cafe"}', '[]', '{} {}'):
            with self.subTest(stdin=stdin):
                process = self.run_worker(stdin)
                self.assertEqual(process.returncode, 2, process.stderr)
                self.assertEqual(process.stdout, "")
                self.assertIsInstance(json.loads(process.stderr)["error"], str)

    def test_worker_package_import_is_lazy(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; import tma.workers; "
             "assert 'tma.workers.bibtex_verify' not in sys.modules; "
             "from tma.workers import verify_claim; assert 'tma.world_model' not in sys.modules"],
            env={**os.environ, "PYTHONPATH": str(SRC)},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
