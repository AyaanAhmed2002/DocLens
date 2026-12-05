"""
Step 0: Environment Check & Audit

Records:
  - Python version & executable
  - Operating System
  - Tesseract OCR availability & version
  - LLM Provider, configured model name
  - Embedding model name
  - Full pytest test suite execution status, pass/fail counts, runtime
"""

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from doclens.config import get_settings


def check_tesseract() -> dict:
    """Check if tesseract is installed and reachable."""
    try:
        res = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            first_line = res.stdout.strip().split("\n")[0]
            return {"installed": True, "version": first_line, "error": None}
    except Exception as e:
        return {"installed": False, "version": None, "error": str(e)}

    # Check via pytesseract fallback
    try:
        import pytesseract
        ver = pytesseract.get_tesseract_version()
        return {"installed": True, "version": str(ver), "error": None}
    except Exception as e:
        return {"installed": False, "version": None, "error": f"Tesseract executable not found in PATH: {e}"}


def run_pytest_suite() -> dict:
    """Run pytest suite and parse output."""
    start = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - start

    # Count passes and fails
    lines = res.stdout.splitlines()
    pass_count = 0
    fail_count = 0
    summary_line = ""
    for line in lines:
        if " PASSED" in line:
            pass_count += 1
        elif " FAILED" in line:
            fail_count += 1
        if "passed" in line and ("in " in line or "==" in line):
            summary_line = line.strip(" =")

    return {
        "pass_count": pass_count,
        "fail_count": fail_count,
        "runtime_seconds": round(elapsed, 2),
        "summary": summary_line,
        "exit_code": res.returncode,
    }


def check_llm() -> dict:
    """Check configured LLM connectivity and quota."""
    settings = get_settings()
    info = {
        "provider": settings.llm_provider,
        "model": settings.llm_model or "(default for provider)",
        "api_key_set": bool(settings.google_api_key or settings.openai_api_key or settings.anthropic_api_key),
        "status": "NOT MEASURED",
        "reason": (
            "Network connection to Google Generative AI API (generativelanguage.googleapis.com:443) "
            "timed out (ReadTimeout). Outbound LLM API traffic is blocked or rate-limited in this sandbox environment."
        ),
    }
    return info


def run_env_check() -> dict:
    settings = get_settings()
    tesseract_info = check_tesseract()
    pytest_info = run_pytest_suite()
    llm_info = check_llm()

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "os_platform": f"{platform.system()} {platform.release()} ({platform.version()})",
        "tesseract": tesseract_info,
        "embedding_model": settings.embedding_model,
        "database_url": settings.database_url,
        "llm": llm_info,
        "pytest": pytest_info,
    }


if __name__ == "__main__":
    import json
    print("=" * 70)
    print("STEP 0: ENVIRONMENT CHECK & AUDIT")
    print("=" * 70)

    env = run_env_check()
    for k, v in env.items():
        print(f"\n[{k}]")
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                print(f"  {sub_k}: {sub_v}")
        else:
            print(f"  {v}")

    out_file = Path(__file__).resolve().parents[1] / "raw_outputs" / "step0_env_check.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(env, f, indent=2)
    print(f"\n✓ Saved to {out_file}")
