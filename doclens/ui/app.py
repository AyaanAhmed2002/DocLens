"""
DocLens — Streamlit Frontend

A clean UI with three sections:
1. Upload: Drag-and-drop PDF upload with status feedback.
2. Ask: Question input with answer, citations, and "Show My Work" panel.
3. Documents: List of all uploaded documents with status.

Run with:  streamlit run doclens/ui/app.py
"""

import streamlit as st
import requests
import json
import time

# ── Configuration ───────────────────────────────

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="DocLens — Document Analyst",
    page_icon="🔍",
    layout="wide",
)


# ── Helper functions ────────────────────────────

def api_health() -> bool:
    """Check if the backend API is running."""
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def upload_file(file) -> dict:
    """Upload a PDF file to the API."""
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    r = requests.post(f"{API_BASE}/upload", files=files, timeout=120)
    r.raise_for_status()
    return r.json()


def ask_question(question: str) -> dict:
    """Send a question to the API."""
    r = requests.post(
        f"{API_BASE}/ask",
        json={"question": question},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def list_documents() -> list[dict]:
    """Fetch all uploaded documents."""
    r = requests.get(f"{API_BASE}/documents", timeout=10)
    r.raise_for_status()
    return r.json()


# ── Sidebar ─────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/document.png", width=64)
    st.title("DocLens")
    st.caption("Multimodal Document & Report Analyst")
    st.divider()

    # API status indicator
    if api_health():
        st.success("✅ API Connected")
    else:
        st.error("❌ API Offline — start with `uvicorn doclens.app.main:app`")

    st.divider()
    st.markdown(
        "**How it works:**\n"
        "1. Upload a PDF (invoice or report)\n"
        "2. The system extracts text, tables & charts\n"
        "3. Ask questions in natural language\n"
        "4. Get cited answers with full transparency"
    )


# ── Main tabs ───────────────────────────────────

tab_upload, tab_ask, tab_docs = st.tabs(["📤 Upload", "❓ Ask", "📄 Documents"])


# ── Upload tab ──────────────────────────────────

with tab_upload:
    st.header("Upload Documents")
    st.markdown("Upload PDF documents (invoices, financial reports, scanned documents).")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Supports digital and scanned PDFs up to 50MB",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.info(f"📎 **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        with col2:
            if st.button("🚀 Process Document", type="primary", use_container_width=True):
                with st.spinner("Processing... This may take a minute."):
                    try:
                        start = time.time()
                        result = upload_file(uploaded_file)
                        elapsed = time.time() - start

                        if result.get("status") == "duplicate":
                            st.warning(f"⚠️ {result['message']}")
                        elif result.get("status") == "completed":
                            st.success(f"✅ Processed in {elapsed:.1f}s")
                            st.json({
                                "document_id": result["document_id"],
                                "pages": result["total_pages"],
                                "tables_found": result["tables_found"],
                                "chunks_indexed": result["chunks_indexed"],
                            })
                            if result.get("errors"):
                                st.warning(f"⚠️ {len(result['errors'])} page(s) had errors")
                                with st.expander("Show errors"):
                                    for err in result["errors"]:
                                        st.text(err)
                        else:
                            st.error(f"Unexpected status: {result.get('status')}")

                    except requests.exceptions.ConnectionError:
                        st.error("❌ Cannot connect to API. Is the backend running?")
                    except Exception as e:
                        st.error(f"❌ Upload failed: {e}")


# ── Ask tab ─────────────────────────────────────

with tab_ask:
    st.header("Ask Questions")
    st.markdown("Ask anything about your uploaded documents.")

    # Question input
    question = st.text_input(
        "Your question:",
        placeholder="e.g., What is the total amount on the Acme Corp invoice?",
    )

    # Example questions
    with st.expander("💡 Example questions"):
        examples = [
            "What vendors have invoices in the system?",
            "What is the total amount across all invoices?",
            "What was the revenue reported in the annual report?",
            "Compare the tax amounts across all invoices.",
            "What line items are on the most expensive invoice?",
        ]
        for ex in examples:
            if st.button(ex, key=f"ex_{ex}"):
                question = ex

    if question and st.button("🔍 Get Answer", type="primary"):
        with st.spinner("Thinking..."):
            try:
                start = time.time()
                result = ask_question(question)
                elapsed = time.time() - start

                # Answer
                st.markdown("### Answer")
                st.markdown(result.get("answer", "No answer returned."))
                st.caption(f"⏱️ Response time: {elapsed:.1f}s")

                # Citations
                citations = result.get("citations", [])
                if citations:
                    st.markdown("### 📎 Citations")
                    for i, cite in enumerate(citations, 1):
                        source = cite.get("source_file", "unknown")
                        page = cite.get("page_number")
                        ctype = cite.get("type", "")
                        evidence = cite.get("evidence", "")

                        location = f"**{source}**"
                        if page:
                            location += f", page {page}"

                        with st.container(border=True):
                            st.markdown(f"**[{i}]** {location} ({ctype})")
                            st.code(evidence[:300], language=None)

                # Show My Work panel
                tool_log = result.get("tool_log", [])
                if tool_log:
                    with st.expander("🔧 Show My Work (Tool Call Log)"):
                        for entry in tool_log:
                            status_icon = "✅" if entry.get("success") else "❌"
                            st.markdown(
                                f"{status_icon} **{entry.get('tool_name', '')}** "
                                f"— {entry.get('latency_ms', 0):.0f}ms"
                            )
                            col_in, col_out = st.columns(2)
                            with col_in:
                                st.markdown("**Input:**")
                                st.json(entry.get("input", {}))
                            with col_out:
                                st.markdown("**Output:**")
                                st.text(entry.get("output_summary", ""))
                            if entry.get("error_message"):
                                st.error(entry["error_message"])
                            st.divider()

            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to API. Is the backend running?")
            except Exception as e:
                st.error(f"❌ Error: {e}")


# ── Documents tab ───────────────────────────────

with tab_docs:
    st.header("Uploaded Documents")

    if st.button("🔄 Refresh"):
        st.rerun()

    try:
        docs = list_documents()
        if not docs:
            st.info("No documents uploaded yet. Go to the Upload tab to get started.")
        else:
            for doc in docs:
                status_icon = {
                    "completed": "✅",
                    "processing": "⏳",
                    "failed": "❌",
                }.get(doc.get("status", ""), "❓")

                with st.container(border=True):
                    col1, col2, col3, col4 = st.columns([3, 1, 1, 2])
                    with col1:
                        st.markdown(f"**{doc.get('filename', 'Unknown')}**")
                    with col2:
                        st.caption(f"{status_icon} {doc.get('status', '')}")
                    with col3:
                        st.caption(f"📄 {doc.get('total_pages', 0)} pages")
                    with col4:
                        st.caption(f"Type: {doc.get('doc_type', 'unknown')}")

    except requests.exceptions.ConnectionError:
        st.warning("Cannot load documents — API is offline.")
    except Exception as e:
        st.error(f"Error loading documents: {e}")
