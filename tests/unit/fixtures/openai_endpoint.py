"""A stand-in for ``openai.OpenAI``, so tests don't call a real endpoint."""

from types import SimpleNamespace


def openai_endpoint(models=(), error=None):
    """A client class whose ``/models`` endpoint lists *models*, or raises *error*.

    Use it with ``monkeypatch.setattr("openai.OpenAI", openai_endpoint([...]))``.
    """

    class _Client:
        def __init__(self, **kwargs):
            self.models = self

        def list(self):
            if error is not None:
                raise error
            return SimpleNamespace(data=[SimpleNamespace(id=m) for m in models])

    return _Client
