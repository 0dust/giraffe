"""web._RUN_LOOP_FACTORY: asyncio.Runner by default, injectable for tests."""

import asyncio
import io
import types

import pytest

from giraffe import web


class Used(Exception):
    pass


def test_default_loop_factory_is_asyncio_runner():
    assert web._RUN_LOOP_FACTORY is asyncio.Runner


def test_injected_factory_runs_the_measurement_loop_and_report_process(monkeypatch):
    calls = []

    def factory():
        calls.append("factory")
        raise Used

    monkeypatch.setattr(web, "_RUN_LOOP_FACTORY", factory)
    with pytest.raises(Used):
        web._RunLoop()._run()
    monkeypatch.setattr(web, "_IN_REPORT_PROCESS", web._IN_REPORT_PROCESS)
    monkeypatch.setattr(web.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(b"")))
    with pytest.raises(Used):
        web._report_process_main(io.BytesIO())
    assert calls == ["factory", "factory"]
