import json
import logging

from measured_rag.pipeline.local import run_local_query


def test_run_local_query_emits_structured_events(caplog):
    caplog.set_level(logging.INFO)
    result = run_local_query(
        "What are the six CSF 2.0 Functions?",
        strategy="bm25",
        index_path="data/index/nist-only-index.json",
        top_k=2,
    )
    events = []
    for record in caplog.records:
        try:
            events.append(json.loads(record.message))
        except (TypeError, ValueError):
            continue
    names = [event.get("event") for event in events]
    assert "query_received" in names
    assert "retrieval_completed" in names
    assert "query_completed" in names
    assert all("request_id" in event for event in events)
    request_ids = {event["request_id"] for event in events}
    assert len(request_ids) == 1
    assert result["measurements"]["retrieved_count"] >= 0


def test_failed_query_does_not_emit_success(caplog, monkeypatch):
    caplog.set_level(logging.INFO)

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    class FakeRetriever:
        def retrieve(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr("measured_rag.pipeline.local.build_retriever", lambda *a, **k: FakeRetriever())
    try:
        run_local_query(
            "question",
            strategy="bm25",
            index_path="data/index/nist-only-index.json",
            top_k=1,
        )
    except RuntimeError:
        pass
    events = []
    for record in caplog.records:
        try:
            events.append(json.loads(record.message))
        except (TypeError, ValueError):
            continue
    names = [event.get("event") for event in events]
    assert "retrieval_failed" in names
    assert "query_failed" in names
    assert "query_completed" not in names