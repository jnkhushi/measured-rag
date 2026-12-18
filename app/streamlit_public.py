"""Public read-only demo entry point (Streamlit Community Cloud).

Deploy this file, not app/streamlit_app.py. It always selects the public demo
mode (MEASURED_RAG_MODE=public_demo), which serves only the NIST-only
snapshot configured in configs/deploy/public_demo.yaml and refuses every
persistent write (uploads, updates, deletes, benchmarks, reports, indexes)
on the server side. Local use is unchanged: `streamlit run app/streamlit_app.py`.

Dependencies for this entry point are in app/requirements.txt (Community
Cloud reads the dependency file next to the entry point before the
repository root, where uv.lock would pull in the local-model stack).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Set before any Measured RAG module is imported; never inherited from outside.
os.environ["MEASURED_RAG_MODE"] = "public_demo"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st  # noqa: E402

# Visitors see error messages, not tracebacks with server paths.
try:
    st.set_option("client.showErrorDetails", "none")
except Exception:  # pragma: no cover - option name/values differ across Streamlit versions
    try:
        st.set_option("client.showErrorDetails", False)
    except Exception:
        pass

from app.streamlit_app import main  # noqa: E402

main()
