"""
preprocessor.py
---------------
Invoice pre-processing utilities.

Handles:
  • PDF → image conversion (one page per image; invoices are usually 1-page)
  • Raw image loading & validation
  • Image enhancement for better OCR / VLM quality
  • Base64 encoding for the API payload
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Optional

from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_DIMENSION   = 2048   # Qwen2.5-VL works best up to ~2048 px on the long edge
JPEG_QUALITY    = 92
SUPPORTED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED_PDF   = {".pdf"}


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def preprocess_invoice(path: str | Path) -> list[str]:
    """
    Load, pre-process, and base64-encode an invoice file.

    Parameters
    ----------
    path : str or Path
        Path to the invoice.  Accepted formats: PDF, JPEG, PNG, BMP, TIFF, WEBP.

    Returns
    -------
    list[str]
        A list of base64-encoded JPEG strings – one per page.
        Single-page invoices return a list with one element.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Invoice file not found: {path}")

    suffix = path.suffix.lower()

    if suffix in SUPPORTED_PDF:
        pages = _load_pdf(path)
    elif suffix in SUPPORTED_IMAGE:
        pages = [Image.open(path).convert("RGB")]
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {SUPPORTED_IMAGE | SUPPORTED_PDF}"
        )

    results: list[str] = []
    for idx, img in enumerate(pages):
        enhanced = _enhance(img)
        b64 = _to_base64(enhanced)
        logger.debug("Page %d: %dx%d → %d chars (base64)", idx + 1, *enhanced.size, len(b64))
        results.append(b64)

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_pdf(path: Path) -> list[Image.Image]:
    """Convert PDF pages to PIL Images using pdf2image."""
    try:
        from pdf2image import convert_from_path  # type: ignore
    except ImportError:
        raise ImportError(
            "pdf2image is required for PDF support. "
            "Install it with:  pip install pdf2image\n"
            "Also ensure poppler is installed:  sudo apt install poppler-utils"
        )

    images = convert_from_path(str(path), dpi=200)
    logger.info("PDF '%s': %d page(s) converted at 200 DPI.", path.name, len(images))
    return [img.convert("RGB") for img in images]


def _enhance(img: Image.Image) -> Image.Image:
    """
    Light enhancement pipeline:
    1. Resize so the long edge ≤ MAX_DIMENSION (preserves aspect ratio).
    2. Slight sharpening to improve text clarity.
    3. Mild contrast boost.
    """
    # -- resize -----------------------------------------------------------
    w, h = img.size
    if max(w, h) > MAX_DIMENSION:
        scale = MAX_DIMENSION / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        logger.debug("Resized to %dx%d", *img.size)

    # -- sharpen ----------------------------------------------------------
    img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))

    # -- contrast ---------------------------------------------------------
    img = ImageEnhance.Contrast(img).enhance(1.15)

    return img


def _to_base64(img: Image.Image) -> str:
    """Encode a PIL Image to a base64 JPEG string."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# CLI quick-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python preprocessor.py <invoice_file>")
        sys.exit(1)

    pages = preprocess_invoice(sys.argv[1])
    print(f"✓  Preprocessed {len(pages)} page(s).")
    for i, b64 in enumerate(pages, 1):
        print(f"   Page {i}: {len(b64):,} base64 characters")
