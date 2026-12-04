from __future__ import annotations

import pytest
import requests
from fastapi import HTTPException

from W7D6 import app as app_module


def test_empty_question_returns_validation_error() -> None:
    with pytest.raises(HTTPException) as error:
        app_module.ask(app_module.AskRequest(question="   "))
    assert error.value.status_code == 422


def test_no_relevant_chunks_returns_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "retrieve", lambda *_args: [])
    monkeypatch.setattr(
        app_module,
        "generate_answer",
        lambda *_args: (_ for _ in ()).throw(AssertionError("LLM must not run")),
    )

    result = app_module.ask(app_module.AskRequest(question="سؤال تجريبي"))

    assert result.status == "not_found"
    assert result.sources == []


def test_answer_includes_source_file_and_page(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = [
        {
            "file": "source.pdf",
            "page": 8,
            "text": "evidence",
            "distance": 0.2,
        }
    ]
    monkeypatch.setattr(app_module, "retrieve", lambda *_args: hits)
    monkeypatch.setattr(app_module, "generate_answer", lambda *_args: "إجابة مدعومة")

    result = app_module.ask(app_module.AskRequest(question="سؤال تجريبي"))

    assert result.status == "answered"
    assert result.answer == "إجابة مدعومة"
    assert len(result.sources) == 1
    assert result.sources[0].file == "source.pdf"
    assert result.sources[0].page == 8


def test_ollama_connection_failure_returns_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits = [{"file": "source.pdf", "page": 2, "text": "evidence", "distance": 0.1}]
    monkeypatch.setattr(app_module, "retrieve", lambda *_args: hits)

    def fail_generation(*_args):
        raise requests.exceptions.ConnectionError("local model is unavailable")

    monkeypatch.setattr(app_module, "generate_answer", fail_generation)

    with pytest.raises(HTTPException) as error:
        app_module.ask(app_module.AskRequest(question="سؤال تجريبي"))

    assert error.value.status_code == 503
    assert "Ollama" in error.value.detail


def test_model_timeout_returns_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    hits = [{"file": "source.pdf", "page": 2, "text": "evidence", "distance": 0.1}]
    monkeypatch.setattr(app_module, "retrieve", lambda *_args: hits)

    def timeout_generation(*_args):
        raise requests.exceptions.Timeout("model timeout")

    monkeypatch.setattr(app_module, "generate_answer", timeout_generation)

    with pytest.raises(HTTPException) as error:
        app_module.ask(app_module.AskRequest(question="سؤال تجريبي"))

    assert error.value.status_code == 503
    assert "اتأخر" in error.value.detail
