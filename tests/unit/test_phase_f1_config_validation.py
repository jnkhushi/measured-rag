
from measured_rag.config.settings import AppSettings
from measured_rag.config.validation import validate_app_configuration


def test_valid_configuration(tmp_path):
    index = tmp_path / "index.json"
    index.write_text("{}", encoding="utf-8")
    settings = AppSettings(llm_provider="ollama", ollama_base_url="http://localhost:11434", ollama_model="m")
    result = validate_app_configuration(settings=settings, index_path=index, strategy="hybrid", top_k=5)
    assert result.ok is True
    assert result.issues == []


def test_missing_index_path(tmp_path):
    result = validate_app_configuration(index_path=tmp_path / "missing.json", strategy="dense", top_k=1)
    assert result.ok is False
    assert any(i.field == "index_path" for i in result.issues)


def test_invalid_strategy_and_top_k(tmp_path):
    index = tmp_path / "index.json"
    index.write_text("{}", encoding="utf-8")
    result = validate_app_configuration(index_path=index, strategy="nope", top_k=0)
    assert result.ok is False
    assert any(i.field == "strategy" for i in result.issues)
    assert any(i.field == "top_k" for i in result.issues)


def test_openai_missing_credentials():
    settings = AppSettings(llm_provider="openai_compat", openai_compat_base_url="http://localhost:8000", openai_compat_model="m")
    result = validate_app_configuration(settings=settings, provider="openai_compat")
    assert result.ok is False
    assert any(i.field == "openai_compat_api_key" for i in result.issues)


def test_invalid_timeout():
    settings = AppSettings.model_construct(generation_timeout_s=0, top_k=5, chunk_size=500, chunk_overlap=50, llm_provider="ollama", ollama_base_url="http://localhost:11434", ollama_model="m")
    result = validate_app_configuration(settings=settings)
    assert result.ok is False
    assert any(i.field == "generation_timeout_s" for i in result.issues)