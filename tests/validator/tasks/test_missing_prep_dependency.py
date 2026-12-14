"""missing_prep_dependency: the startup check that quant prep's optional dependencies import."""

from validator.tasks import requests as task_requests


def test_reports_the_import_error_when_the_tokenizer_module_cannot_import(monkeypatch):
    def broken_loader():
        raise ModuleNotFoundError("No module named 'transformers'")

    monkeypatch.setattr(task_requests, "_default_tokenizer_loader", broken_loader)

    assert task_requests.missing_prep_dependency() == "No module named 'transformers'"


def test_reports_nothing_when_the_tokenizer_module_imports(monkeypatch):
    monkeypatch.setattr(task_requests, "_default_tokenizer_loader", lambda: lambda model_id: None)

    assert task_requests.missing_prep_dependency() is None
