# LLM Invoice Extractor

Extracts structured data from invoice images/PDFs using **Qwen2.5-VL-3B-Instruct**
hosted on LLM Studio at `http://172.28.100.38:5757`.

## Setup

```bash
# Activate the venv (already created)
source .venv/bin/activate

# Install / update deps
pip install -r requirements.txt

# For PDF support also install poppler:
sudo apt install poppler-utils
```

## Usage

```bash
# Single invoice → prints JSON to stdout and writes <file>_extracted.json
python extractor.py invoice.pdf

# Multiple invoices, save outputs to a specific folder
python extractor.py invoice1.pdf invoice2.jpg --output-dir ./results/

# Verbose mode
python extractor.py invoice.pdf --verbose
```

## File overview

| File | Purpose |
|------|---------|
| `schema.py` | Canonical `InvoiceData` dataclass (the unified JSON format) |
| `prompts.py` | Single system prompt sent to the VLM |
| `preprocessor.py` | PDF→image conversion, resizing, enhancement, base64 encoding |
| `extractor.py` | Main pipeline + CLI entry-point |
| `requirements.txt` | Python dependencies |

## Canonical output format

```json
{
  "header": {
    "invoice_number": "INV-2024-001",
    "invoice_date": "2024-01-15",
    "due_date": "2024-02-14",
    "currency": "USD",
    "po_number": null,
    "seller_name": "Acme Corp",
    "seller_address": "123 Main St, Springfield",
    "seller_tax_id": "US123456789",
    "seller_phone": "+1-555-0100",
    "seller_email": "billing@acme.com",
    "buyer_name": "Client Ltd",
    "buyer_address": "456 Oak Ave, Shelbyville",
    "buyer_tax_id": null,
    "buyer_phone": null,
    "buyer_email": null,
    "subtotal_excl_tax": 1000.00,
    "total_discount": 50.00,
    "total_tax": 180.00,
    "total_amount": 1130.00,
    "payment_method": "Bank Transfer",
    "payment_terms": "Net 30",
    "bank_account": "IBAN FR76...",
    "notes": null
  },
  "line_items": [
    {
      "line_number": 1,
      "description": "Consulting services",
      "quantity": 10.0,
      "unit": "hr",
      "unit_price": 100.0,
      "discount_pct": 5.0,
      "discount_amount": 50.0,
      "tax_rate": 19.0,
      "tax_amount": 180.0,
      "line_total_excl": 950.0,
      "line_total_incl": 1130.0,
      "product_code": "CONS-001",
      "notes": null
    }
  ],
  "confidence": 0.97,
  "warnings": []
}
```
