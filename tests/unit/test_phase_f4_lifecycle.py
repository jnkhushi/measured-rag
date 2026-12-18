import streamlit as st

from app.ui.pages.ask_documents import _clear_answer, classify_query_error
from measured_rag.observability import (
    get_request_id,
    new_request_id,
    reset_request_context,
    set_request_id,
)


def test_clear_answer_removes_stale_state():
    st.session_state["ask_result"] = {"answer": "old"}
    st.session_state["ask_error"] = "old error"
    st.session_state["ask_error_type"] = "unexpected"
    _clear_answer()
    assert "ask_result" not in st.session_state
    assert "ask_error" not in st.session_state
    assert "ask_error_type" not in st.session_state


def test_request_context_resets_after_exception():
    token = set_request_id(new_request_id())
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        pass
    finally:
        reset_request_context(token)
    assert get_request_id() is None


def test_validation_failure_category_preserved():
    category, message = classify_query_error(ValueError("bad config"))
    assert category == "invalid_configuration"
    assert "bad config" not in message