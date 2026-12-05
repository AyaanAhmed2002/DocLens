"""
LLM-based structured field extraction.

Takes raw text (from PyMuPDF, OCR, or vision analysis) and uses the
configured LLM to extract structured fields into Pydantic models.

Interview notes:
- We first ask the LLM to classify the document (invoice vs report),
  then use the appropriate schema for extraction.
- complete_with_schema() sends the JSON Schema to the LLM so it knows
  EXACTLY what shape to return.
- Extraction can fail (bad JSON, missing fields). We retry up to 2 times
  with the error message fed back to the LLM, then give up gracefully.
"""

import logging
from doclens.llm.base import BaseLLM
from doclens.extraction.schemas import (
    ExtractionResult,
    InvoiceData,
    ReportData,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 2

# ── Prompts ─────────────────────────────────────

CLASSIFY_PROMPT = """\
Look at the following document text and determine its type.
Respond with EXACTLY one word: "invoice" or "report".

If the document looks like an invoice, receipt, bill, or purchase order → "invoice"
If the document looks like a financial report, annual report, earnings, or summary → "report"
If you are unsure, respond "report".

Document text:
{text}
"""

INVOICE_EXTRACTION_PROMPT = """\
Extract structured invoice data from the following document text.
Be precise with numbers — do NOT invent data that isn't in the text.
If a field is not present in the document, use the default value.

For each line item, calculate amount = quantity × unit_price.
Make sure line items are numbered starting from 1.

Document text:
{text}
"""

REPORT_EXTRACTION_PROMPT = """\
Extract financial and business metrics from the following document text.
Only extract metrics that are EXPLICITLY stated with numeric values.
Do NOT calculate or infer metrics that aren't in the text.

For each metric, include the surrounding text as source_context (1-2 sentences).

Document text:
{text}
"""

RETRY_PROMPT = """\
Your previous extraction attempt failed with this error:
{error}

Please try again, being careful to produce valid JSON that matches
the required schema. Here is the document text again:

{text}
"""


# ── Public API ──────────────────────────────────


def classify_document_type(text: str, llm: BaseLLM) -> str:
    """
    Ask the LLM whether the text is an invoice or a report.

    Returns:
        "invoice" or "report"
    """
    prompt = CLASSIFY_PROMPT.format(text=text[:3000])  # Limit to avoid huge prompts
    response = llm.complete(
        prompt,
        system="You are a document classifier. Respond with exactly one word.",
        temperature=0.0,
        max_tokens=10,
    )
    result = response.content.strip().lower()
    if "invoice" in result:
        return "invoice"
    return "report"


def extract_invoice(text: str, llm: BaseLLM) -> InvoiceData:
    """
    Extract invoice fields from document text.

    Retries up to MAX_RETRIES times on validation/parse errors.
    """
    prompt = INVOICE_EXTRACTION_PROMPT.format(text=text[:5000])
    last_error = ""

    for attempt in range(1 + MAX_RETRIES):
        try:
            if attempt > 0:
                prompt = RETRY_PROMPT.format(error=last_error, text=text[:5000])
                logger.info("Invoice extraction retry %d/%d", attempt, MAX_RETRIES)

            result = llm.complete_with_schema(
                prompt=prompt,
                schema=InvoiceData,
                system="You are a precise document data extractor. Return only valid JSON.",
                temperature=0.0,
            )
            return result  # type: ignore[return-value]

        except Exception as e:
            last_error = str(e)
            logger.warning("Invoice extraction attempt %d failed: %s", attempt + 1, e)

    # All retries exhausted — return a minimal placeholder
    logger.error("Invoice extraction failed after %d attempts", 1 + MAX_RETRIES)
    return InvoiceData(vendor_name="EXTRACTION_FAILED", total_amount=0.0)


def extract_report(text: str, llm: BaseLLM) -> ReportData:
    """
    Extract report metrics from document text.

    Retries up to MAX_RETRIES times on validation/parse errors.
    """
    prompt = REPORT_EXTRACTION_PROMPT.format(text=text[:5000])
    last_error = ""

    for attempt in range(1 + MAX_RETRIES):
        try:
            if attempt > 0:
                prompt = RETRY_PROMPT.format(error=last_error, text=text[:5000])
                logger.info("Report extraction retry %d/%d", attempt, MAX_RETRIES)

            result = llm.complete_with_schema(
                prompt=prompt,
                schema=ReportData,
                system="You are a precise document data extractor. Return only valid JSON.",
                temperature=0.0,
            )
            return result  # type: ignore[return-value]

        except Exception as e:
            last_error = str(e)
            logger.warning("Report extraction attempt %d failed: %s", attempt + 1, e)

    logger.error("Report extraction failed after %d attempts", 1 + MAX_RETRIES)
    return ReportData(metrics=[])


def extract_fields(text: str, llm: BaseLLM, doc_type: str | None = None) -> ExtractionResult:
    """
    Full extraction pipeline: classify → extract → wrap in ExtractionResult.

    Args:
        text: Combined document text (all pages concatenated).
        llm: The configured LLM provider.
        doc_type: Override classification ("invoice" or "report").
                  If None, the LLM decides.
    """
    if doc_type is None:
        doc_type = classify_document_type(text, llm)
        logger.info("Document classified as: %s", doc_type)

    invoice: InvoiceData | None = None
    report: ReportData | None = None

    if doc_type == "invoice":
        invoice = extract_invoice(text, llm)
    else:
        report = extract_report(text, llm)

    return ExtractionResult(
        doc_type=doc_type,
        invoice=invoice,
        report=report,
        extraction_model=llm.model,
    )
