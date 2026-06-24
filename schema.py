"""
schema.py
---------
Canonical, normalized invoice data model.

No matter what field names the source invoice uses, the extractor always
maps to this schema before returning results.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import json


# ---------------------------------------------------------------------------
# Line-item level
# ---------------------------------------------------------------------------

@dataclass
class InvoiceLineItem:
    """One product / service line on the invoice."""
    line_number:        Optional[int]   = None   # position on the invoice
    description:        Optional[str]   = None   # item name / description
    quantity:           Optional[float] = None   # quantity ordered / delivered
    unit:               Optional[str]   = None   # unit of measure (pcs, kg, hr …)
    unit_price:         Optional[float] = None   # price per unit (excl. tax)
    discount_pct:       Optional[float] = None   # line discount in percent (0–100)
    discount_amount:    Optional[float] = None   # line discount as absolute value
    tax_rate:           Optional[float] = None   # VAT / tax rate in percent
    tax_amount:         Optional[float] = None   # VAT / tax amount
    line_total_excl:    Optional[float] = None   # line total excluding tax
    line_total_incl:    Optional[float] = None   # line total including tax
    product_code:       Optional[str]   = None   # SKU / reference code
    notes:              Optional[str]   = None   # any extra per-line notes


# ---------------------------------------------------------------------------
# Header / document level
# ---------------------------------------------------------------------------

@dataclass
class InvoiceHeader:
    """Top-level invoice metadata."""
    invoice_number:     Optional[str]   = None
    invoice_date:       Optional[str]   = None   # ISO 8601 preferred
    due_date:           Optional[str]   = None
    currency:           Optional[str]   = None   # ISO 4217 code (USD, EUR, TND …)
    po_number:          Optional[str]   = None   # purchase order reference

    # Issuer (seller)
    seller_name:        Optional[str]   = None
    seller_address:     Optional[str]   = None
    seller_tax_id:      Optional[str]   = None
    seller_phone:       Optional[str]   = None
    seller_email:       Optional[str]   = None

    # Recipient (buyer)
    buyer_name:         Optional[str]   = None
    buyer_address:      Optional[str]   = None
    buyer_tax_id:       Optional[str]   = None
    buyer_phone:        Optional[str]   = None
    buyer_email:        Optional[str]   = None

    # Totals
    subtotal_excl_tax:  Optional[float] = None   # sum of all line totals excl. tax
    total_discount:     Optional[float] = None   # overall discount amount
    total_tax:          Optional[float] = None   # total VAT / tax
    total_amount:       Optional[float] = None   # grand total incl. tax

    payment_method:     Optional[str]   = None   # cash, bank transfer, card …
    payment_terms:      Optional[str]   = None   # e.g. "Net 30"
    bank_account:       Optional[str]   = None
    notes:              Optional[str]   = None


# ---------------------------------------------------------------------------
# Top-level result wrapper
# ---------------------------------------------------------------------------

@dataclass
class InvoiceData:
    """Complete, normalized invoice document."""
    header: InvoiceHeader = field(default_factory=InvoiceHeader)
    line_items: list[InvoiceLineItem] = field(default_factory=list)
    # raw extraction confidence from the model (optional, 0.0–1.0)
    confidence: Optional[float] = None
    # any parsing warnings or notes from the extractor
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @staticmethod
    def empty_json_template() -> str:
        """Return the canonical JSON template with all fields set to null."""
        return InvoiceData().to_json()


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(InvoiceData.empty_json_template())
