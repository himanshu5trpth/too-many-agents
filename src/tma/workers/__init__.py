"""Deterministic workers for Too Many Agents."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .bibtex_verify import apply_receipt_to_atms, receipt_to_evidence, verify_claim

__all__ = ["apply_receipt_to_atms", "receipt_to_evidence", "verify_claim"]


def __getattr__(name: str):
    if name in __all__:
        from . import bibtex_verify

        return getattr(bibtex_verify, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
