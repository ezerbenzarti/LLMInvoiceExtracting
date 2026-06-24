"""
extractor.py
------------
Main invoice extraction pipeline.

Usage
-----
    # As a library
    from extractor import InvoiceExtractor
    ext = InvoiceExtractor()
    result = ext.extract("invoice.pdf")   # returns InvoiceData
    print(result.to_json())

    # As a CLI
    python extractor.py invoice.pdf [invoice2.jpg ...]
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from preprocessor import preprocess_invoice
from prompts import SYSTEM_PROMPT
from schema import InvoiceData, InvoiceHeader, InvoiceLineItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExtractorConfig:
    base_url:       str   = "http://172.28.100.38:5757"
    model:          str   = "qwen2.5-vl-3b-instruct"
    temperature:    float = 0.0      # deterministic extraction
    max_tokens:     int   = 8192
    timeout:        int   = 120      # seconds per request
    # multi-page strategy: "first" | "all"
    multi_page:     str   = "first"
    # two_pass: send two separate VLM calls — one for header, one for line items.
    # Useful when the server has a tight completion-token cap and the invoice is dense.
    two_pass:       bool  = True


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class InvoiceExtractor:
    def __init__(self, config: ExtractorConfig | None = None):
        self.cfg = config or ExtractorConfig()
        self._api_url = self.cfg.base_url.rstrip("/") + "/v1/chat/completions"

    # ── public API ────────────────────────────────────────────────────────

    def extract(self, invoice_path: str | Path) -> InvoiceData:
        """
        Full pipeline: preprocess → call VLM → parse → return normalized data.

        Parameters
        ----------
        invoice_path : str or Path
            Path to the invoice file (PDF / image).

        Returns
        -------
        InvoiceData
            Fully normalized invoice with header + line items.
        """
        invoice_path = Path(invoice_path)
        logger.info("▶ Processing: %s", invoice_path.name)

        # 1. Pre-process --------------------------------------------------
        pages_b64 = preprocess_invoice(invoice_path)
        logger.info("  %d page(s) preprocessed.", len(pages_b64))

        images_to_send = (
            [pages_b64[0]] if (self.cfg.multi_page == "first" or len(pages_b64) == 1)
            else pages_b64
        )

        # 2. Extract (single-pass or two-pass) ----------------------------
        if self.cfg.two_pass:
            invoice = self._extract_two_pass(images_to_send)
        else:
            raw_json_str = self._call_vlm(images_to_send, SYSTEM_PROMPT,
                                          "Extract all data from this invoice and return the canonical JSON.")
            invoice = self._parse_response(raw_json_str)

        logger.info("  ✓ Extraction complete — confidence=%.2f, lines=%d, warnings=%d",
                    invoice.confidence or 0.0,
                    len(invoice.line_items),
                    len(invoice.warnings))
        return invoice

    # ── private helpers ───────────────────────────────────────────────────

    def _extract_two_pass(self, images_b64: list[str]) -> InvoiceData:
        """Two focused VLM calls: one for header, one for line items."""
        from prompts import HEADER_PROMPT, LINES_PROMPT

        logger.info("  [pass 1/2] extracting header…")
        raw_header = self._call_vlm(images_b64, HEADER_PROMPT,
                                    "Extract only the invoice header and return JSON.")
        header_data = self._parse_response(raw_header)

        logger.info("  [pass 2/2] extracting line items…")
        raw_lines = self._call_vlm(images_b64, LINES_PROMPT,
                                   "Extract only the line items table and return JSON.")
        lines_data = self._parse_response(raw_lines)

        merged_warnings = header_data.warnings + lines_data.warnings
        if header_data.confidence is not None and lines_data.confidence is not None:
            confidence = round((header_data.confidence + lines_data.confidence) / 2, 3)
        else:
            confidence = header_data.confidence or lines_data.confidence

        return InvoiceData(
            header     = header_data.header,
            line_items = lines_data.line_items,
            confidence = confidence,
            warnings   = merged_warnings,
        )

    def _call_vlm(self, images_b64: list[str], system_prompt: str, user_text: str) -> str:
        """Build the multimodal message, call the API, and return the text."""

        content: list[dict[str, Any]] = []
        for b64 in images_b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        content.append({"type": "text", "text": user_text})

        payload = {
            "model":       self.cfg.model,
            "messages": [
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": content},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens":  self.cfg.max_tokens,
        }

        try:
            resp = requests.post(
                self._api_url,
                json=payload,
                timeout=self.cfg.timeout,
            )
            resp.raise_for_status()
        except requests.exceptions.Timeout:
            raise TimeoutError(
                f"VLM request timed out after {self.cfg.timeout}s. "
                "Consider increasing ExtractorConfig.timeout."
            )
        except requests.exceptions.RequestException as exc:
            raise ConnectionError(f"VLM API request failed: {exc}") from exc

        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        logger.debug("Raw VLM response (first 500 chars):\n%s", text[:500])
        return text

    def _parse_response(self, raw: str) -> InvoiceData:
        """Extract JSON from model output and map it to InvoiceData."""

        # Strip markdown code fences if the model wraps output anyway
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$",          "", cleaned, flags=re.MULTILINE)
        cleaned = cleaned.strip()

        # Find the start of the outermost JSON object
        try:
            start = cleaned.index("{")
        except ValueError:
            logger.error("No JSON object found in model output:\n%s", raw)
            return InvoiceData(
                warnings=["No JSON object in model output", f"Raw output: {raw[:200]}"]
            )

        # Try to find a proper closing brace; if absent the output was truncated
        json_str: str
        warnings_pre: list[str] = []
        try:
            end = cleaned.rindex("}")
            json_str = cleaned[start : end + 1]
        except ValueError:
            # Truncated response — attempt to repair by closing open containers
            logger.warning("Model output appears truncated — attempting JSON repair.")
            json_str, warnings_pre = _repair_truncated_json(cleaned[start:])

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # May have been cut mid-JSON even though rindex('}') found something.
            # Try repairing the full output from start.
            logger.warning("Initial JSON parse failed — attempting repair.")
            json_str, warnings_pre = _repair_truncated_json(cleaned[start:])
            try:
                data = json.loads(json_str)
            except json.JSONDecodeError as exc2:
                logger.error("Failed to parse JSON even after repair:\n%s", raw)
                return InvoiceData(
                    warnings=[f"JSON parse error: {exc2}", f"Raw output: {raw[:200]}"]
                )

        # Map to InvoiceData ------------------------------------------
        warnings: list[str] = warnings_pre + (data.get("warnings") or [])

        # --- Header ---
        h = data.get("header") or {}
        header = InvoiceHeader(
            invoice_number    = _str(h.get("invoice_number")),
            invoice_date      = _str(h.get("invoice_date")),
            due_date          = _str(h.get("due_date")),
            currency          = _str(h.get("currency")),
            po_number         = _str(h.get("po_number")),
            seller_name       = _str(h.get("seller_name")),
            seller_address    = _str(h.get("seller_address")),
            seller_tax_id     = _str(h.get("seller_tax_id")),
            seller_phone      = _str(h.get("seller_phone")),
            seller_email      = _str(h.get("seller_email")),
            buyer_name        = _str(h.get("buyer_name")),
            buyer_address     = _str(h.get("buyer_address")),
            buyer_tax_id      = _str(h.get("buyer_tax_id")),
            buyer_phone       = _str(h.get("buyer_phone")),
            buyer_email       = _str(h.get("buyer_email")),
            subtotal_excl_tax = _float(h.get("subtotal_excl_tax")),
            total_discount    = _float(h.get("total_discount")),
            total_tax         = _float(h.get("total_tax")),
            total_amount      = _float(h.get("total_amount")),
            payment_method    = _str(h.get("payment_method")),
            payment_terms     = _str(h.get("payment_terms")),
            bank_account      = _str(h.get("bank_account")),
            notes             = _str(h.get("notes")),
        )

        # --- Line items ---
        line_items: list[InvoiceLineItem] = []

        # Non-canonical total keys the model sometimes uses instead of our schema keys
        _TOTAL_ALIASES = ("amount", "subtotal", "ext", "extended", "sum",
                          "montant", "montant_ttc", "montant_ht", "total",
                          "line_amount", "line_total", "row_total", "importe")

        for idx, li in enumerate(data.get("line_items") or [], start=1):
            # Resolve line_total_incl — try canonical key first, then aliases
            total_incl = _float(li.get("line_total_incl"))
            total_excl = _float(li.get("line_total_excl"))
            if total_incl is None and total_excl is None:
                for alias in _TOTAL_ALIASES:
                    v = _float(li.get(alias))
                    if v is not None:
                        total_incl = v   # alias → treat as incl (conservative)
                        warnings.append(
                            f"Line {idx}: mapped alias key '{alias}' → line_total_incl"
                        )
                        break

            unit_price = _float(li.get("unit_price"))
            qty        = _float(li.get("quantity"))

            # Python-level STEP 3 / STEP 4 back-calculation safety net
            if unit_price is None:
                total_for_calc = total_incl if total_incl is not None else total_excl
                if total_for_calc is not None and qty and qty > 0:
                    unit_price = round(total_for_calc / qty, 6)
                    warnings.append(
                        f"Line {idx}: unit_price back-calculated from total/qty "
                        f"({total_for_calc}/{qty}={unit_price})"
                    )

            raw_tax_rate   = _float(li.get("tax_rate"))
            raw_tax_amount = _float(li.get("tax_amount"))

            # ── Tax sanity: tax_rate must be a percentage (0–50 range) ──────
            # If the model put a large monetary value in tax_rate it has confused
            # the TVA% column with a currency column. Rescue it.
            if raw_tax_rate is not None and raw_tax_rate > 50:
                warnings.append(
                    f"Line {idx}: tax_rate={raw_tax_rate} looks like a monetary value, "
                    f"moved to tax_amount."
                )
                if raw_tax_amount is None:
                    raw_tax_amount = raw_tax_rate
                raw_tax_rate = None

            # ── Derive missing totals / tax_amount from tax_rate ─────────────
            if raw_tax_rate is not None and total_excl is not None:
                if total_incl is None:
                    total_incl = round(total_excl * (1 + raw_tax_rate / 100), 3)
                    warnings.append(
                        f"Line {idx}: line_total_incl derived from HT×(1+TVA%) "
                        f"({total_excl}×{1+raw_tax_rate/100:.4f}={total_incl})"
                    )
                if raw_tax_amount is None:
                    raw_tax_amount = round(total_excl * raw_tax_rate / 100, 3)

            line_items.append(InvoiceLineItem(
                line_number     = _int(li.get("line_number")) or idx,
                description     = _str(li.get("description")),
                quantity        = qty,
                unit            = _str(li.get("unit")),
                unit_price      = unit_price,
                discount_pct    = _float(li.get("discount_pct")),
                discount_amount = _float(li.get("discount_amount")),
                tax_rate        = raw_tax_rate,
                tax_amount      = raw_tax_amount,
                line_total_excl = total_excl,
                line_total_incl = total_incl,
                product_code    = _str(li.get("product_code")),
                notes           = _str(li.get("notes")),
            ))

        confidence = _float(data.get("confidence"))

        return InvoiceData(
            header      = header,
            line_items  = line_items,
            confidence  = confidence,
            warnings    = warnings,
        )


# ---------------------------------------------------------------------------
# Type coercion helpers
# ---------------------------------------------------------------------------

def _str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _float(v: Any) -> float | None:
    """
    Coerce any value to float, tolerating:
      • currency symbols  ($, €, £, ¥, TND, …)
      • leading + or - signs
      • comma-as-thousands-separator  (1,000.00)
      • comma-as-decimal-separator    (1.234,56)
      • trailing / embedded %
      • surrounding whitespace
    """
    if v is None:
        return None
    import re as _re
    s = str(v).strip()
    if not s:
        return None

    # Remove currency symbols and letters that aren't part of a number
    # Keep: digits, dot, comma, minus, plus
    s = _re.sub(r"[^\d.,+\-]", "", s)
    if not s:
        return None

    # Determine decimal separator:
    # If both ',' and '.' are present, whichever comes last is the decimal sep.
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            # European format: 1.234,56 → 1234.56
            s = s.replace(".", "").replace(",", ".")
        else:
            # US format: 1,234.56 → 1234.56
            s = s.replace(",", "")
    elif "," in s:
        # Ambiguous — treat comma as decimal sep if it looks like X,YY
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

    # Strip leading +
    s = s.lstrip("+")

    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def _int(v: Any) -> int | None:
    f = _float(v)
    return int(f) if f is not None else None


# ---------------------------------------------------------------------------
# JSON repair helper
# ---------------------------------------------------------------------------

def _repair_truncated_json(s: str) -> tuple[str, list[str]]:
    """
    Attempt to repair a JSON string that was cut off before its closing braces.

    Strategy:
    1. Close any open string literal.
    2. Drop the last dangling/incomplete token (partial key, partial value,
       trailing comma, or an incomplete key:value pair with no value yet).
    3. Close all unclosed arrays/objects in LIFO order.
    """
    warnings: list[str] = [
        "Response was truncated — JSON was auto-repaired; some fields may be missing."
    ]

    s = s.rstrip()

    # ── Pass 1: track structural state ───────────────────────────────────
    stack: list[str] = []   # expected closing chars, LIFO
    in_string = False
    escape_next = False
    last_value_end = 0       # position after the last complete value

    for i, ch in enumerate(s):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            if in_string:
                in_string = False
                last_value_end = i + 1
            else:
                in_string = True
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
                last_value_end = i + 1
        elif ch in "0123456789.-":
            last_value_end = i + 1   # updated lazily; good enough

    # ── Pass 2: if we're mid-string, close it ────────────────────────────
    if in_string:
        s += '"'
        last_value_end = len(s)

    # ── Pass 3: strip trailing dangling tokens ────────────────────────────
    # Repeatedly remove:
    #   • trailing whitespace / commas
    #   • a dangling  ,"key":  or  ,"key": partial_value  with no closing comma
    #   • a dangling  {  "key":  (first key in an object, no value)
    prev = None
    while prev != s:
        prev = s
        s = s.rstrip().rstrip(",").rstrip()
        # ,  "key" :  (key with colon, no value)
        s = re.sub(r',\s*"[^"]*"\s*:\s*$', "", s)
        # {  "key" :  (first entry, no value)
        s = re.sub(r'(\{)\s*"[^"]*"\s*:\s*$', r'\1', s)
        # trailing lone colon
        s = re.sub(r':\s*$', "", s)
        s = s.rstrip().rstrip(",").rstrip()

    # ── Pass 4: close open containers ────────────────────────────────────
    closing = "".join(reversed(stack))
    repaired = s + closing

    return repaired, warnings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract structured data from invoice files using a VLM."
    )
    parser.add_argument("invoices", nargs="+", metavar="FILE",
                        help="Invoice file(s) to process (PDF or image).")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Directory to write JSON output files. "
                             "Defaults to same directory as each input file.")
    parser.add_argument("--base-url", default=ExtractorConfig.base_url,
                        help="LLM Studio base URL.")
    parser.add_argument("--model",    default=ExtractorConfig.model,
                        help="Model ID to use.")
    parser.add_argument("--multi-page", default="first",
                        choices=["first", "all"],
                        help="Multi-page PDF strategy.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    _setup_logging(args.verbose)

    cfg = ExtractorConfig(
        base_url   = args.base_url,
        model      = args.model,
        multi_page = args.multi_page,
    )
    extractor = InvoiceExtractor(cfg)

    for invoice_path in args.invoices:
        p = Path(invoice_path)
        try:
            result = extractor.extract(p)
        except Exception as exc:
            logger.error("✗ Failed to process '%s': %s", p.name, exc)
            continue

        # Determine output path
        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / (p.stem + "_extracted.json")
        else:
            out_path = p.parent / (p.stem + "_extracted.json")

        out_path.write_text(result.to_json(), encoding="utf-8")
        print(f"✓  {p.name}  →  {out_path}")


if __name__ == "__main__":
    main()
