from app.ui.pages.ask_documents import _ERROR_MESSAGES, classify_query_error
from measured_rag.generation.base import (
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from measured_rag.indexing.local_store import LocalVectorStoreError


def test_provider_timeout_classified():
    category, message = classify_query_error(ProviderTimeoutError("secret timeout"))
    assert category == "provider_timeout"
    assert message == _ERROR_MESSAGES["provider_timeout"]
    assert "secret" not in message


def test_provider_unavailable_classified():
    category, message = classify_query_error(ProviderUnavailableError("secret url"))
    assert category == "provider_unavailable"
    assert "secret" not in message


def test_provider_response_classified():
    category, message = classify_query_error(ProviderResponseError("bad json"))
    assert category == "provider_response"
    assert "bad json" not in message


def test_retrieval_failure_classified():
    category, message = classify_query_error(LocalVectorStoreError("db path"))
    assert category == "retrieval_failure"
    assert "db path" not in message


def test_unexpected_error_does_not_expose_details():
    category, message = classify_query_error(RuntimeError("token=abc"))
    assert category == "unexpected"
    assert "token=abc" not in message