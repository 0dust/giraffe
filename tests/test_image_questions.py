"""Saved questions with images: validation, sending, scoring, and what is kept of the image data."""

import base64
import hashlib
import json
import random
import shlex
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

import pytest
from pydantic import ValidationError

from giraffe import request_engine
from giraffe.cli import main
from giraffe.client import server_error_message
from giraffe.evidence import recover_evidence
from giraffe.fixtures import load_custom_fixtures, remove_quoted_images, score_response
from giraffe.message_content import IMAGE_DATA_OMITTED, ImageData, image_data, without_images, without_quoted_images
from giraffe.models import ConfigDraft, RequestPackCase, RequestRecord, RunConfig, SavedConfig
from giraffe.cli_parser import load_report
from giraffe.request_pack import pack_identity, pack_preview, pack_specs
from tests.test_report_export import page_payload

# Cleaning must keep the type of every value, or saving a record warns.
pytestmark = pytest.mark.filterwarnings("error:Pydantic serializer warnings")

STATIC = Path(__file__).parents[1] / "src/giraffe/static"
IMAGE = b"\x89PNG\r\n\x1a\n" + bytes(range(256))
DATA = base64.b64encode(IMAGE).decode()
CANARY = DATA[24:64]
OMITTED = f"omitted:image/png;bytes={len(IMAGE)};sha256={hashlib.sha256(IMAGE).hexdigest()}"


def unmarked(text):
    """The text with the marker of every removed quote in its short form, without the hash."""
    return IMAGE_DATA_OMITTED.sub("[image data omitted]", text)


def data_url(data=IMAGE):
    return "data:image/png;base64," + base64.b64encode(data).decode()


def image(url=None, **extra):
    return {"type": "image_url", "image_url": {"url": url or data_url(), **extra}}


def text(value):
    return {"type": "text", "text": value}


def user(*parts):
    return {"role": "user", "content": list(parts)}


# Every order a server can see: text first, image first, two images, an image alone.
MESSAGES = [
    {"role": "system", "content": "Answer in one word."},
    user(text("Which fruit?"), image(detail="low"), text("Name é only."), image(data_url(b"second"))),
    {"role": "assistant", "content": "Pear"},
    user(image()),
]


def case(messages=None, **updates):
    return {"fixture_id": "fruit", "messages": messages or MESSAGES, "scorer": "exact", "expected": "apple", **updates}


def pack_config(cases=None, model=RunConfig, **updates):
    return model(**{"targets": [{"name": "local", "url": "http://local", "model": "test"}],
                    "checks": ["correctness"], "request_source": "request_pack",
                    "request_pack": {"version": 1, "cases": cases or [case()]}, **updates})


def scored_response(spec, record, *, images):
    scored = score_response(spec, record)
    remove_quoted_images(scored, images)
    return scored


def custom_file(tmp_path, messages=None, **updates):
    path = tmp_path / "fixtures.json"
    path.write_text(json.dumps([{"fixture_id": "fruit", "scenario": "custom", "check_ids": ["correctness"],
                                 "messages": messages or MESSAGES, "scorer": "exact", "expected": "apple", **updates}]))
    return str(path)


@contextmanager
def server(answer="apple", *, reject=False, finish="stop", model="served", facts=None, backends=None):
    """A loopback chat server that keeps the exact bytes of every request. ``facts``: its other JSON routes.
    ``backends``: the server IDs it names in turn."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200 if self.path in (facts or {}) else 404, json.dumps((facts or {}).get(self.path, {})).encode())

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if not self.path.endswith("/chat/completions"):
                return self.do_GET()
            bodies.append(raw)
            payload = json.loads(raw)
            served = {"model": model, **({"backend_id": backends[len(bodies) % len(backends)]} if backends else {})}
            if reject:
                message = reject if isinstance(reject, str) else (
                    f"model does not support images: {json.dumps(payload['messages'])}")
                return self.reply(400, json.dumps({"error": {"message": message}}).encode())
            if not payload.get("stream"):
                return self.reply(200, json.dumps({**served, "choices": [{
                    "message": {"role": "assistant", "content": answer}, "finish_reason": finish}]}).encode())
            events = [{**served, "choices": [{"delta": {"content": answer}, "finish_reason": None}]},
                      {"choices": [{"delta": {}, "finish_reason": finish}]},
                      {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 1, "total_tokens": 901}}]
            self.reply(200, b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
                       + b"data: [DONE]\n\n", "text/event-stream")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", bodies
        finally:
            http.shutdown()
            thread.join()


def write_config(tmp_path, url, source, messages=None, **updates):
    values = {"config_version": 2, "targets": [{"name": "local", "url": url, "model": "test"}],
              "checks": ["correctness"], **updates}
    if source == "pack":
        values.update(request_source="request_pack", request_pack={"version": 1, "cases": [case(messages)]})
    else:
        values["custom_fixtures"] = custom_file(tmp_path, messages)
    path = tmp_path / "giraffe.json"
    path.write_text(json.dumps(values))
    return str(path)


@pytest.fixture(autouse=True)
def keep_journal(monkeypatch):
    """A finished run deletes its journal, but a run that is killed leaves it behind."""
    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda path, *args, **kwargs:
                        None if path.name == "evidence.jsonl" else unlink(path, *args, **kwargs))


def assert_no_image_data(directory):
    """No file of the run holds the image data, including the packed payload of the HTML page."""
    files = [path for path in directory.rglob("*") if path.is_file()]
    assert {"report.json", "report.html", "evidence.jsonl"} <= {path.name for path in files}
    contents = {path.name: path.read_text() for path in files}
    page = json.dumps(page_payload(contents["report.html"]))
    # Names only: pytest would compare the whole text line by line.
    assert [name for name, content in {**contents, "HTML payload": page}.items() if CANARY in content] == []
    assert (OMITTED in page) is True


# --- Validation ---------------------------------------------------------------------------------


def test_packs_and_fixtures_keep_image_messages_as_given(tmp_path):
    assert RequestPackCase.model_validate(case()).model_dump()["messages"] == MESSAGES
    assert pack_specs(pack_config())[0].messages == MESSAGES
    spec, = load_custom_fixtures(custom_file(tmp_path))
    assert spec.messages == MESSAGES
    # Two sources of the same question report the same size: the characters of its text parts.
    for value in (spec, pack_specs(pack_config())[0]):
        assert value.input_chars == len("Answer in one word." "Which fruit?" "Name é only." "Pear")


REFUSED = {
    "remote": ([user(image("https://example.org/a.png"))], "remote and other URLs are not supported"),
    "file": ([user(image("file:///etc/passwd"))], "remote and other URLs are not supported"),
    "not an image": ([user(image("data:text/plain;base64," + DATA))], "remote and other URLs are not supported"),
    "not base64": ([user(image("data:image/png," + DATA))], "remote and other URLs are not supported"),
    "bad base64": ([user(image("data:image/png;base64," + DATA[:-3] + "*"))], "non-empty, valid base64"),
    "line break": ([user(image("data:image/png;base64," + DATA + "\n"))], "non-empty, valid base64"),
    "empty": ([user(image("data:image/png;base64,"))], "non-empty, valid base64"),
    "no url": ([user({"type": "image_url", "image_url": {}})], "an image content part must be"),
    "url beside type": ([user({"type": "image_url", "image_url": data_url()})], "an image content part must be"),
    "extra image field": ([user(image(format="png"))], "an image content part must be"),
    "extra part field": ([user({**image(), "cache_control": {}})], "an image content part must be"),
    "extra text field": ([user(image(), {**text("Hi"), "cache_control": {}})], "a text content part must be exactly"),
    "audio": ([user(image(), {"type": "input_audio", "input_audio": {"data": DATA}})], "must be text or image_url"),
    "system": ([{"role": "system", "content": [image()]}, user(image())], "only user messages can include images"),
    "assistant": ([{"role": "assistant", "content": [image()]}], "only user messages can include images"),
}


@pytest.mark.parametrize("messages,reason", REFUSED.values(), ids=REFUSED)
def test_other_image_content_is_refused_without_quoting_it(tmp_path, messages, reason):
    with pytest.raises(ValidationError) as pack_error:
        RequestPackCase.model_validate(case(messages))
    with pytest.raises(ValueError) as fixture_error:
        load_custom_fixtures(custom_file(tmp_path, messages))
    assert reason in str(pack_error.value) and reason in str(fixture_error.value)
    assert CANARY not in str(fixture_error.value)


@pytest.mark.parametrize("source", ["pack", "fixtures"])
def test_cli_errors_do_not_quote_image_data(tmp_path, capsys, source):
    messages = [user(image("data:image/png;base64," + DATA + "*"))]
    assert main(["validate", "--config", write_config(tmp_path, "http://127.0.0.1:9", source, messages)]) == 4
    output = "".join(capsys.readouterr())
    assert "non-empty, valid base64" in output and CANARY not in output


# --- Sending and scoring ------------------------------------------------------------------------


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("source", ["pack", "fixtures"])
def test_run_sends_the_exact_bytes_scores_the_reply_and_saves_no_image(tmp_path, capsys, source, stream):
    output = tmp_path / "run"
    with server() as (url, bodies):
        config = write_config(tmp_path, url, source, stream=stream)
        main(["run", "--config", config, "--output", str(output)])
    assert main(["report", str(output), "--html"]) == 0
    printed = "".join(capsys.readouterr())
    # The client writes compact UTF-8 JSON. The messages must be in the body byte for byte.
    sent = b'"messages":' + json.dumps(MESSAGES, ensure_ascii=False, separators=(",", ":")).encode()
    questions = [body for body in bodies if b"Which fruit?" in body]
    assert questions and all(sent in body for body in questions)

    assert_no_image_data(output)
    assert CANARY not in printed
    scored = [record for record in load_report(output).requests if record.fixture_id.endswith("fruit")]
    assert scored and all(record.score is True and record.output == "apple" for record in scored)
    for record in scored:
        assert record.evaluation.messages == without_images(MESSAGES)
        assert record.requested_input_tokens is None


@pytest.mark.realtime(reason="sends real loopback requests")
def test_a_wrong_reply_to_an_image_fails(tmp_path):
    output = tmp_path / "run"
    with server("pear") as (url, _):
        assert main(["run", "--config", write_config(tmp_path, url, "pack"), "--output", str(output)]) == 1
    check = next(row for row in json.loads((output / "report.json").read_text())["checks"] if row["id"] == "correctness")
    assert check["status"] == "fail"


@pytest.mark.realtime(reason="sends real loopback requests")
def test_a_server_error_that_quotes_the_request_is_saved_without_the_image(tmp_path, capsys):
    output = tmp_path / "run"
    with server(reject=True) as (url, _):
        main(["run", "--config", write_config(tmp_path, url, "pack"), "--skip-preflight", "--output", str(output)])
    assert_no_image_data(output)
    assert CANARY not in "".join(capsys.readouterr())
    records = json.loads((output / "report.json").read_text())["requests"]
    messages = [record["server_message"] for record in records if record.get("server_message")]
    assert messages and all("model does not support images" in message for message in messages)
    assert all(message.endswith("data:image/png;base64,…") for message in messages)


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("stream", [True, False])
def test_an_answer_that_quotes_the_image_is_saved_without_it(tmp_path, stream):
    # A text-only server can turn the parts into prompt text, so its model sees and repeats the data.
    output = tmp_path / "run"
    with server(f"apple {data_url()}") as (url, _):
        main(["run", "--config", write_config(tmp_path, url, "pack", stream=stream), "--output", str(output)])
    assert_no_image_data(output)
    answers = {unmarked(record.output) for record in load_report(output).requests if record.fixture_id == "pack:fruit"}
    assert answers == {"apple data:image/png;base64,[image data omitted]"}


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("source", ["pack", "fixtures"])
def test_knee_sends_images_without_scoring_or_saving_echoed_data(tmp_path, capsys, source):
    output = tmp_path / "run"
    with server(f"apple {data_url()}") as (url, bodies):
        config = write_config(tmp_path, url, source, checks=["knee"], max_requests=4, retention="all")
        main(["run", "--config", config, "--output", str(output)])
    assert_no_image_data(output)
    assert CANARY not in "".join(capsys.readouterr())
    records = [record for record in load_report(output).requests if record.scenario == "knee"]
    assert records and sum(json.loads(body)["messages"] == MESSAGES for body in bodies) == len(records)
    for record in records:
        assert record.check_ids == ["knee"] and record.evaluation.scorer == "none"
        assert unmarked(record.output) == "apple data:image/png;base64,[image data omitted]"


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("retention", ["all", "none"])
@pytest.mark.parametrize("fault", ["batch error", "swapped answer", "repeated answer"])
def test_an_image_returned_to_another_question_is_removed(tmp_path, fault, retention):
    # transformers' load_image raises "Got {image}"; a server that batches can return that to the whole batch.
    questions = [case(fixture_id="first", messages=[user(text("Which fruit?"), image())]),
                 case(fixture_id="second", messages=[user(text("Which fruit?"), image(data_url(b"another image" * 9)))]),
                 case(fixture_id="text", messages=[{"role": "user", "content": "Which fruit?"}])]
    questions = [{**question, "scorer": "judge", "rubric": "Names the fruit."} for question in questions]
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    faulty = server(reject=f"Incorrect image source. Got {DATA}. Failed with") if fault == "batch error" else (
        server(f"apple {data_url() + DATA * (fault == 'repeated answer')}"))
    with faulty as (url, _), server('{"reason":"Same fruit.","verdict":true}') as (judge_url, judged):
        path.write_text(json.dumps({
            "config_version": 2, "targets": [{"name": "local", "url": url, "model": "test"}], "checks": ["correctness"],
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": questions}, "retention": retention,
            "judging": {"judges": [{"name": "judge", "url": judge_url, "model": "judge"}]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output)])
    assert_no_image_data(output)
    assert bool(judged) == (fault != "batch error") and not any(CANARY.encode() in body for body in judged)
    records = {record.fixture_id: record for record in load_report(output).requests if record.fixture_id.startswith("pack:")}
    assert set(records) == {"pack:first", "pack:second", "pack:text"}
    if fault != "batch error":
        assert {record.judgement.status for record in records.values()} == {"pass"}
    elif retention == "all":
        assert {unmarked(record.server_message) for record in records.values()} == {
            "Incorrect image source. Got [image data omitted]. Failed with"}


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("retention", ["all", "none"])
def test_a_completion_reason_that_quotes_the_image_is_saved_without_it(tmp_path, stream, retention):
    output = tmp_path / "run"
    with server(finish=f"bad input {data_url()}") as (url, _):
        main(["run", "--config", write_config(tmp_path, url, "pack", stream=stream, retention=retention),
              "--skip-preflight", "--output", str(output)])
    assert_no_image_data(output)
    record = next(record for record in load_report(output).requests if record.fixture_id == "pack:fruit")
    assert unmarked(record.finish_reason) == "bad input data:image/png;base64,[image data omitted]"
    assert unmarked(record.error) == ("endpoint did not finish a usable answer "
                                      "(finish_reason='bad input data:image/png;base64,[image data omitted]'...)")


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("failing", ["scoring", "removal"])
def test_an_internal_error_does_not_save_the_image(tmp_path, monkeypatch, failing):
    from giraffe import runner

    def fail(*_):
        raise OverflowError("internal")

    monkeypatch.setattr(*((runner, "score_response") if failing == "scoring" else
                          (request_engine, "remove_quoted_images")), fail)
    output = tmp_path / "run"
    with server(f"apple {data_url()}") as (url, _):
        assert main(["run", "--config", write_config(tmp_path, url, "pack", retention="all"),
                     "--skip-preflight", "--output", str(output)]) != 0
    assert [path.name for path in output.rglob("*") if path.is_file() and CANARY in path.read_text()] == []
    answers = [unmarked(record.output) for record in load_report(output).requests]
    assert answers == (["apple data:image/png;base64,[image data omitted]"] if failing == "scoring" else [])


def count_comparisons(monkeypatch):
    """The text compared with each position of the image data. A search through the data fails the test."""
    compared = []

    class IndexedData(str):
        def startswith(self, part, at):
            compared.append(part)
            return super().startswith(part, at)

        def search(self, *_):
            raise AssertionError("searched all image data")

        __contains__ = find = index = rfind = count = search

    prepare = ImageData.__init__

    def prepare_counted(self, images):
        prepare(self, images)
        self._data = IndexedData(self._data)
        compared.clear()

    monkeypatch.setattr(ImageData, "__init__", prepare_counted)
    return compared


PICK = random.Random(367)
PHOTOS = [b"\x89PNG\r\n\x1a\n" + PICK.randbytes(15_000) for _ in range(30)]
PHOTO_DATA = [base64.b64encode(photo).decode() for photo in PHOTOS]
# Cleaning blocks other requests, so its work may depend on the length of the answer only.
QUOTING = {
    "wrapped at 76": "\n".join(PHOTO_DATA[20][at:at + 76] for at in range(0, len(PHOTO_DATA[20]) - 76, 76)),
    "wrapped at 64": "\n".join(PHOTO_DATA[20][at:at + 64] for at in range(0, len(PHOTO_DATA[20]) - 64, 64)),
    "one part again and again": "\n".join([PHOTO_DATA[20][9000:9024]] * 80),
    "one part without spaces": PHOTO_DATA[20][9000:9024] * 80,
    "parts of images in any order": "\n".join(data[at:at + 60] for data in reversed(PHOTO_DATA) for at in (9001, 402, 5003)),
    "data URLs that were cut": "\n".join(["data:image/png;base64,iVBORw0KGgo"] * 80),
}


@pytest.mark.parametrize("answer", QUOTING.values(), ids=QUOTING)
def test_the_work_to_clean_an_answer_depends_only_on_its_length(monkeypatch, answer):
    compared = count_comparisons(monkeypatch)
    images = image_data([user(*(image(data_url(photo)) for photo in PHOTOS))])
    cleaned = without_quoted_images(answer, images)
    assert set(unmarked(cleaned).replace("data:image/png;base64,", "").split("\n")) == {"[image data omitted]"}
    assert len(compared) < 3 * len(answer)
    assert without_quoted_images(answer, images) == cleaned  # An earlier answer has no influence.


def test_other_text_is_almost_never_compared_with_the_images(monkeypatch):
    # Records hold ids, hashes and paths, which look like base64.
    compared = count_comparisons(monkeypatch)
    images = image_data([user(*(image(data_url(photo)) for photo in PHOTOS))])
    paths = "\n".join(f"/usr/local/share/applications/fruit/catalogue{n}/{hashlib.sha256(bytes([n])).hexdigest()}"
                      for n in range(150))
    assert without_quoted_images(paths, images) == paths
    assert len(compared) < 2 * len(paths)


@pytest.mark.parametrize("source,slow", [("pack", "image_data"), ("fixtures", "image_data"),
                                         ("fixtures", "custom_fixture_snapshot")])
def test_preparing_questions_is_not_part_of_the_measured_run(tmp_path, monkeypatch, source, slow):
    from giraffe import clock, runner

    now, prepare = [100.0], getattr(runner, slow)

    def prepare_slowly(*args):
        now[0] += 5
        return prepare(*args)

    config = RunConfig.model_validate(json.loads(Path(write_config(
        tmp_path, "http://local", source, max_duration_seconds=60)).read_text()))
    monkeypatch.setattr(clock, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner, slow, prepare_slowly)
    run = runner._Run(config, None, None)
    assert run.start == now[0] and run.deadline == now[0] + 60
    # A first sample on time. A late one would disqualify the timing of the requests around it.
    now[0] += 0.0625
    run.timing_health.sample(now[0])
    assert run.timing_health.samples == 1 and run.timing_health.delayed_samples == 0


def test_knee_prepares_image_copies_without_enabling_pack_judges(monkeypatch):
    from giraffe import runner

    config = pack_config([case(scorer="judge", rubric="Names the fruit.")], checks=["knee"])
    run = runner._Run(config, None, None)
    assert not run.pack_specs and not run.judging_pending
    spec, = run.knee_specs
    monkeypatch.setattr("giraffe.models.without_images", lambda *_: pytest.fail("rehashing during discovery"))
    assert spec.model_copy().messages_without_images == without_images(MESSAGES)


def test_every_part_of_an_image_is_found():
    data = base64.b64encode(hashlib.sha512(b"fruit").digest() * 3).decode()
    images = image_data([user(image("data:image/png;base64," + data), image())])
    for length in range(20, 41):
        # Base64 is written in groups of 4. A part that starts inside a group needs up to 3 characters more.
        for at in range(0, len(data) - length + 1, 1 if length >= 23 else 4):
            assert images.quotes_in(data[at:at + length]) == [(0, length)], (at, length)
    for length in range(1, 20):
        assert unmarked(without_quoted_images(f"see data:image/png;base64,{data[:length]} end", images)) == (
            "see data:image/png;base64,[image data omitted] end")
        assert without_quoted_images(f"see {data[:length]} end", images) == f"see {data[:length]} end"
    assert images.quotes_in("a" * 20) == images.quotes_in("fruit") == images.quotes_in("xy" * 300) == []


def test_no_23_characters_of_an_image_are_left_and_nothing_else_is_removed():
    pick = random.Random(367)
    for alphabet in ("AB", "ABCD", "abcdefghijklmnopqrstuvwxyz") * 100:
        def letters(low, high):
            return "".join(pick.choices(alphabet, k=pick.randint(low, high)))  # noqa: B023

        sent = [letters(20, 200) for _ in range(3)]
        answer = letters(20, 40)
        for _ in range(4):
            source = pick.choice(sent)
            start = pick.randrange(len(source))
            answer += source[start:start + pick.randint(5, 80)] + letters(0, 30)
        def quoted(size):
            return {at + offset for at in range(len(answer) - size + 1)  # noqa: B023
                    if any(answer[at:at + size] in data for data in sent) for offset in range(size)}  # noqa: B023

        removed = {at for start, end in ImageData(sent).quotes_in(answer) for at in range(start, end)}
        assert removed <= quoted(20)
        left = "".join(" " if at in removed else character for at, character in enumerate(answer))
        assert not any(part[at:at + 23] in data for part in left.split() for at in range(len(part) - 22) for data in sent)


def test_a_quoted_line_is_removed_whole_when_its_characters_repeat():
    # The first place that holds the start of the line does not hold the rest of it.
    line = "white/" * 6 + "black/edge/of/a/chart"
    images = ImageData(["white/" * 30 + "+" * 9 + line + "+" * 9])
    assert images.quotes_in(line) == [(0, len(line))]


PIXEL = b"P6\n1 1\n255\n\xff\0\0"  # A complete image of 20 characters, one of them padding.


def test_padding_counts_as_image_data():
    assert len(base64.b64encode(PIXEL)) == 20 and base64.b64encode(PIXEL).endswith(b"=")
    images = image_data([user(image(data_url(PIXEL)), image(data_url(IMAGE + b"Z" * 40 + b"last pixels..")))])
    for padding in ("=", "%3D", "%3d", "\\u003d", "\\\\u003D"):
        for prefix in ("", "data:image/png;base64,", "data%3Aimage%2Fpng%3Bbase64%2C"):
            quoted = base64.b64encode(PIXEL).decode().replace("=", padding)
            assert unmarked(without_quoted_images(f"see {prefix}{quoted} end", images)) == f"see {prefix}[image data omitted] end"
        other = f"see {'fruit' * 4}{padding}{padding} end"
        assert without_quoted_images(other, images) == other
    lines = base64.encodebytes(IMAGE + b"Z" * 40 + b"last pixels..").decode().split()
    lines[-1] = "".join(lines)[-20:]
    assert lines[-1].endswith("=")
    assert unmarked(without_quoted_images("\n".join(lines), images)) == "\n".join(["[image data omitted]"] * len(lines))


@pytest.mark.parametrize("quoted,left", [
    (DATA * 2, "*"), (DATA * 4, "*"), (DATA[:100] + DATA[200:300], "*"),
    (base64.b64encode(b"another image" * 9).decode() + DATA, "*"),
    (DATA + "x" * 1000, "*" + "x" * 1000), ("x" * 1000 + DATA, "x" * 1000 + "*"), (DATA[:300] + "x" * 1000, "*" + "x" * 1000),
], ids=["twice", "four times", "two parts", "two images", "text after", "text before", "cut, then text"])
def test_image_data_is_removed_whatever_it_touches(quoted, left):
    images = image_data([user(image(), image(data_url(b"another image" * 9)))])
    for prefix in ("", "data:image/png;base64,"):
        assert unmarked(without_quoted_images(f"see {prefix}{quoted} end", images)) == (
            f"see {prefix}{left.replace('*', '[image data omitted]')} end")


def svg(shape, header='<svg width="9'):
    return base64.b64encode(f'{header}"><{shape}/></svg>'.encode()).decode()


def test_another_image_that_starts_with_the_same_header_is_kept():
    question, answer = svg('rect fill="red"'), svg('circle r="4" fill="blue"', '<svg width="80')
    assert question[:17] == answer[:17] and question[:18] != answer[:18]
    images = image_data([user(image("data:image/svg+xml;base64," + question))])
    assert without_quoted_images(answer, images) == answer

    # A longer header cannot be told from a quote that was cut. It is removed, and the other image's own data stays.
    header = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9'
    question, answer = svg('rect fill="red"', header), svg('circle r="4" fill="blue??>"', header)
    images = image_data([user(image("data:image/svg+xml;base64," + question))])
    own = answer[next(at for at in range(len(answer)) if answer[at] != question[at]):]
    assert "/" in own and len(own) > 40
    for slash in ("/", "\\/", "%2F"):
        assert unmarked(without_quoted_images(answer.replace("/", slash), images)) == "[image data omitted]" + own.replace("/", slash)


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("retention", ["all", "none"])
@pytest.mark.parametrize("question,answer,judged_answer", [
    ("data:image/svg+xml;base64," + svg('rect fill="red"'), svg('circle r="4" fill="blue"', '<svg width="80'), None),
    (data_url(PIXEL), quote(data_url(PIXEL), safe=""), "data%3Aimage%2Fpng%3Bbase64%2C[image data omitted]"),
], ids=["another image", "small image, URL-encoded"])
def test_judges_receive_the_answer_without_the_question_image(tmp_path, question, answer, judged_answer, retention):
    judged_answer = judged_answer or answer
    asked = case([user(text("Draw a blue circle instead."), image(question))],
                 scorer="judge", rubric="A blue circle.", expected="a circle")
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    with server(answer) as (url, _), server('{"reason":"Blue circle.","verdict":true}') as (judge_url, judged):
        path.write_text(json.dumps({
            "config_version": 2, "targets": [{"name": "local", "url": url, "model": "test"}], "checks": ["correctness"],
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [asked]}, "retention": retention,
            "judging": {"judges": [{"name": "judge", "url": judge_url, "model": "judge"}]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output)])
    data = question.partition(",")[2].rstrip("=").encode()
    assert judged and all(judged_answer in unmarked(body.decode()) and data not in body for body in judged)
    assert [path.name for path in output.rglob("*") if path.is_file() and data in path.read_bytes()] == []
    outputs = {unmarked(record.output) for record in load_report(output).requests if record.fixture_id == "pack:fruit"}
    assert outputs == ({judged_answer} if retention == "all" else {""})


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("retention", ["all", "failures", "none"])
@pytest.mark.parametrize("answers", [True, False], ids=["verdict", "no verdict"])
def test_saved_votes_hold_no_image_data_a_judge_returned(tmp_path, retention, answers):
    # A judge never gets the image, but a server that also answers the questions has seen it.
    asked = case([user(text("Which fruit?"), image())], scorer="judge", rubric="Names the fruit.")
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    verdict = json.dumps({"reason": f"Wrong for {data_url()} here.", "verdict": False}) if answers else data_url()
    with server("pear") as (url, _), server(verdict, model=f"judge {DATA}") as (judge_url, judged):
        path.write_text(json.dumps({
            "config_version": 2, "targets": [{"name": "local", "url": url, "model": "test"}], "checks": ["correctness"],
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [asked]}, "retention": retention,
            "judging": {"judges": [{"name": "judge", "url": judge_url, "model": "judge"}]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output)])
    assert judged
    assert_no_image_data(output)
    votes = [vote for record in load_report(output).requests if record.judgement for vote in record.judgement.votes]
    assert votes and {(vote.status, vote.verdict, unmarked(vote.observed_model), vote.reason and unmarked(vote.reason))
                      for vote in votes} == {
        ("completed" if answers else "error", False if answers else None, "judge [image data omitted]",
         "Wrong for data:image/png;base64,[image data omitted] here." if answers and retention != "none" else None)}


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize("retention", ["all", "failures", "none"])
def test_saved_results_hold_no_image_data_a_server_reports_about_itself(tmp_path, retention, stream):
    # This text is in no request: the model names kept to verify the placement, and what the runtime says it runs.
    loaded = {"name": "test", "model": "test", "digest": f"sha256:{CANARY}", "size": 100, "size_vram": 100}
    facts = {"/api/ps": {"models": [loaded]}, "/api/tags": {"models": [loaded]}, "/api/version": {"version": data_url()},
             "/api/show": {"details": {"quantization_level": data_url()}}}
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    with server(model=data_url(), facts=facts) as (url, _):
        path.write_text(json.dumps({
            "config_version": 2, "checks": ["correctness"], "stream": stream, "retention": retention,
            "targets": [{"name": "local", "url": url, "model": "test",
                         "deployment": {"discovery": "ollama", "expected_placement": "gpu"}}],
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [case()]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output)])
    assert_no_image_data(output)
    report = load_report(output)
    placement = next(check for check in report.checks if check.id == "placement")
    # The names are compared as received.
    assert [reason.params["cause"] for reason in placement.reasons] == ["identity_mismatch"]
    assert "Model named in responses: 'data:image/png;base64,[image data omitted]'" in unmarked(placement.detail)
    assert unmarked(placement.metrics["runtime_version"]) == "data:image/png;base64,[image data omitted]"
    fields = report.observations["targets"]["local"]["deployment"]["fields"]
    assert unmarked(fields["model.quantization"]["reported"]["value"]) == "data:image/png;base64,[image data omitted]"


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("retention", ["all", "failures", "none"])
def test_a_collector_puts_no_image_data_in_progress_the_journal_or_a_recovered_report(tmp_path, capsys, retention):
    # A collector repeats what the server uses as a request ID or, as a key, as a model name.
    stamp = {"time_ms": 1, "replica_id": "b", "request_id": f"id {DATA[:200]}", "attempt_id": "1"}
    facts = {"/collect": {
        "extension": {"by_model": {data_url(): {"requests": 1}, data_url(b"second"): {"requests": 2}}},
        "scale_down_lifecycle": {
            "schema_version": 1, "target": "local", "source": "router", "clock_id": "1", "through_sequence": 1,
            "events": [{**stamp, "event_id": "e1", "sequence": 1, "kind": "request_admitted"}]}}}
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    with server("pear", facts=facts) as (url, _):
        path.write_text(json.dumps({
            "config_version": 2, "checks": ["correctness", "scale_down"], "retention": retention,
            "targets": [{"name": "local", "url": url, "model": "test", "deployment": {"collector_url": url + "/collect"}}],
            "scale_down": {"target": "local"}, "request_timeout_seconds": 5,
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [case()]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output), "--json"])
    progress = capsys.readouterr().err
    assert "id [image data omitted]" in unmarked(progress) and CANARY not in progress
    assert_no_image_data(output)
    fields = load_report(output).observations["targets"]["local"]["deployment"]["fields"]
    models = fields["extension.by_model"]["reported"]["value"]
    assert [(unmarked(name), row) for name, row in models.items()] == [
        ("data:image/png;base64,[image data omitted]", {"requests": number}) for number in (1, 2)]

    (output / "report.json").unlink()
    recovered = recover_evidence(output, {})
    snapshots = recovered.observations["targets"]["local"]["scale_down"]["snapshots"]
    assert {unmarked(event["request_id"]) for snapshot in snapshots for event in snapshot["export"]["events"]} == {
        "id [image data omitted]"}
    assert CANARY not in recovered.model_dump_json()


def test_cleaned_values_stay_equal_or_different():
    # Checks compare names and IDs after cleaning, and keys must not merge.
    images = image_data([user(image())])
    first, second = without_quoted_images((f"id {CANARY}", f"id {CANARY[4:]}"), images)
    assert unmarked(first) == unmarked(second) == "id [image data omitted]" and first != second
    assert without_quoted_images(first, images) == first
    value = {f"id {CANARY}": 1, 2: (f"id {CANARY[4:]}", 3), "a": {f"id {CANARY}": "x", f"id {CANARY[4:]}": [None]}}
    assert without_quoted_images(value, images) == {first: 1, 2: (second, 3), "a": {first: "x", second: [None]}}


@pytest.mark.realtime(reason="sends real loopback requests")
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize("servers", [["one", "two"], [DATA, DATA[8:]], [DATA, DATA]], ids=["names", "images", "one image"])
def test_placement_is_not_verified_when_two_servers_answered(tmp_path, servers, stream):
    loaded = {"models": [{"name": "test", "model": "test", "digest": "sha256:1", "size": 100, "size_vram": 100}]}
    output, path = tmp_path / "run", tmp_path / "giraffe.json"
    with server(model="test", facts={"/api/ps": loaded, "/api/tags": loaded}, backends=servers) as (url, _):
        path.write_text(json.dumps({
            "config_version": 2, "checks": ["correctness"], "stream": stream, "concurrency": 1,
            "targets": [{"name": "local", "url": url, "model": "test",
                         "deployment": {"discovery": "ollama", "expected_placement": "gpu"}}],
            "request_source": "request_pack", "request_pack": {"version": 1, "cases": [case()]}}))
        main(["run", "--config", str(path), "--skip-preflight", "--output", str(output)])
    assert CANARY not in (output / "report.json").read_text()
    placement = next(check for check in load_report(output).checks if check.id == "placement")
    assert placement.status == ("inconclusive" if servers[0] != servers[1] else "pass"), placement.summary


@pytest.mark.parametrize("mode", ["graceful", "abrupt"])
def test_scale_down_matches_request_ids_that_hold_image_data(monkeypatch, tmp_path, mode):
    from tests import test_scale_down_e2e as scale_down
    from tests.sim_replica_router import SimReplicaRouter

    monkeypatch.setattr("tests.sim_replica_router.REQUEST_ID", DATA[:200] + "-{}")
    # The questions of this run hold no image. An earlier request put it in the server's IDs.
    monkeypatch.setattr("giraffe.runner.image_data", lambda _: image_data(MESSAGES))

    async def scenario():
        monkeypatch.setattr(scale_down, "time", scale_down.seam_time())
        with SimReplicaRouter() as router:
            return (await scale_down.exercise(router, scale_down.config_for(router, tmp_path), mode=mode))[:2]

    report, check = scale_down.run_virtual(monkeypatch, scenario())
    assert CANARY not in report.model_dump_json() and "[image data omitted " in report.model_dump_json()
    assert scale_down.statuses(check) == (
        {"continuity": "pass", "drain": "pass", "capacity": "pass"} if mode == "graceful" else
        {"continuity": "fail", "drain": "fail", "capacity": "inconclusive"})


def test_server_stop_matches_a_trace_whose_request_id_holds_image_data(monkeypatch, tmp_path):
    from giraffe import runner
    from tests.test_sglang_cancellation import trace_client
    from tests.virtual_clock import run_virtual

    path = tmp_path / "trace.jsonl"
    path.touch()

    class Client(trace_client(path, "abort", trace_fields={"request_id": DATA})):
        async def execute(self, spec, **kwargs):
            record = await super().execute(spec, **kwargs)
            record.server_request_id = record.server_request_id and DATA
            return record

    monkeypatch.setattr(runner, "LLMClient", Client)
    monkeypatch.setattr(runner, "image_data", lambda _: image_data(MESSAGES))
    report = run_virtual(monkeypatch, runner.run_suite(RunConfig.model_validate({
        "targets": [{"name": "local", "url": "http://localhost", "model": "tiny", "metrics_profile": "sglang"}],
        "checks": ["cancellation"], "test_options": {"cancellation": {"samples": 1, "trace_file": str(path)}}})))
    probe, = next(check for check in report.checks if check.id == "cancellation").metrics["backend_cancellation"]["probes"]
    assert probe["server_stop"]["status"] == "pass", probe
    assert unmarked(probe["trace"]["request_id"]) == "[image data omitted]" and CANARY not in report.model_dump_json()


def test_a_run_reads_and_hashes_its_images_once(monkeypatch):
    from giraffe import message_content, runner
    from tests.test_judging import record

    run = runner._Run(pack_config(), None, None)
    monkeypatch.setattr(message_content, "_image_file", lambda url: pytest.fail("read an image during the run"))
    for _ in range(2):
        scored = score_response(runner._spec(run.pack_specs[0], "pack_control"), record(output="apple"))
        assert scored.score is True and scored.evaluation.messages == without_images(scored.evaluation.messages)
        assert OMITTED in json.dumps(scored.evaluation.messages)


def test_no_field_of_a_record_keeps_the_image():
    from giraffe.models import ToolCheckOutcome, ToolEvaluation
    from tests.test_judging import record

    outcome = ToolCheckOutcome(status="fail", message=data_url())
    quoting = record(tool_evaluation=ToolEvaluation(protocol=outcome, calls=outcome, content=outcome),
                     response_events=[{"kind": data_url()}], workload={"echo": [data_url()]})
    for name, field in RequestRecord.model_fields.items():
        if field.annotation in (str, str | None):
            setattr(quoting, name, f"see {data_url()}")
    assert quoting.model_dump_json().count(CANARY) > 30
    remove_quoted_images(quoting, image_data(MESSAGES))
    assert CANARY not in quoting.model_dump_json()
    assert unmarked(quoting.tool_evaluation.calls.message) == unmarked(quoting.workload["echo"][0]) == "data:image/png;base64,[image data omitted]"


SLASHES = b"\xff" * 60 + bytes(range(200, 256)) + b"\xfb\xef\xbe" * 20


@pytest.mark.parametrize("escape", [
    lambda data: data, lambda data: data.replace("/", "\\/"), lambda data: data.replace("/", "\\\\\\/"),
    lambda data: data.replace("+", "\\u002b").replace("/", "\\u002F"),
    lambda data: data.replace("+", "%2B").replace("/", "%2f"),
], ids=["plain", "json", "json twice", "json unicode", "url"])
def test_escaped_image_data_is_removed_whole(escape):
    data = base64.b64encode(SLASHES).decode()
    messages = [user(image(data_url(SLASHES)))]
    for quoted in (escape(data), escape(data)[:-30], escape(data[:30]), "\\n" + escape(data)):
        error = json.dumps({"error": f"bad url data:image/png;base64,{escape(data)} at 7; got {quoted}, sorry"}).encode()
        redacted = server_error_message(error, "application/json", images=image_data(messages))
        line_break = "\\n" if quoted.startswith("\\n") else ""
        assert unmarked(redacted) == (
            f"bad url data:image/png;base64,[image data omitted] at 7; got {line_break}[image data omitted], sorry")


@pytest.mark.parametrize("width", [20, 24])
@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\\n", "\\r\\n", "\\\\n", "\\u000a", "\\x0a", "%0A", "%0D%0A"])
def test_wrapped_image_data_is_removed_without_its_line_breaks(line_break, width):
    data = base64.b64encode(SLASHES).decode()[:width * 4]
    messages = [user(image(data_url(SLASHES)))]
    wrapped = line_break + line_break.join(data[at:at + width] for at in range(0, len(data), width))
    assert unmarked(without_quoted_images(wrapped, image_data(messages))) == (line_break + "[image data omitted]") * 4


def test_json_that_quotes_wrapped_image_data_stays_valid():
    from tests.test_judging import record

    data = base64.b64encode(SLASHES).decode()[:80]
    lines = "\n".join(data[at:at + 20] for at in range(0, 80, 20))
    answer = json.dumps({"fruit": "apple", "data": "\n" + lines})
    expected = {"fruit": "apple", "data": "\n[image data omitted]" * 4}
    spec = pack_specs(pack_config([case([user(text("Which fruit?"), image(data_url(SLASHES)))])]))[0]
    assert json.loads(unmarked(scored_response(spec, record(output=answer), images=image_data(spec.messages)).output)) == expected
    error = server_error_message(json.dumps({"error": answer}).encode(), "application/json", images=image_data(spec.messages))
    assert json.loads(unmarked(error)) == expected


def test_answers_keep_long_text_that_is_not_the_image():
    own = "data:image/svg+xml;base64," + base64.b64encode(b"<svg>" + b"drawn by the model" * 9 + b"</svg>").decode()
    path = "/usr/local/share/applications/fruit/catalogue/images/apple"
    spec = pack_specs(pack_config())[0]
    from tests.test_judging import record

    answer = f"{own} {path} {OMITTED[-64:]}"
    call = {"id": "c", "type": "function", "function": {"name": "show", "arguments": json.dumps({"url": data_url(), "to": path})}}
    scored = scored_response(spec, record(output=answer, reasoning=f"I see {DATA}", tool_calls=[call]), images=image_data(spec.messages))
    assert scored.output == answer
    assert unmarked(scored.reasoning) == "I see [image data omitted]"
    assert json.loads(unmarked(scored.tool_calls[0]["function"]["arguments"])) == {
        "url": "data:image/png;base64,[image data omitted]", "to": path}
    text_only = pack_specs(pack_config([case([{"role": "user", "content": "Hi"}])]))[0]
    assert unmarked(scored_response(text_only, record(output=DATA), images=image_data(MESSAGES)).output) == "[image data omitted]"


GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


def test_every_saved_form_of_a_response_loses_the_image():
    from giraffe.models import LogprobEvidence
    from tests.test_judging import record

    data = base64.b64encode(GIF).decode()
    wrapped = "\n".join(data[at:at + 24] for at in range(0, len(data), 24))
    # Some servers name tokens by id, so only the bytes hold the text.
    tokens = [{"token": f"token_id:{at}", "bytes": list(data[at:at + 4].encode()), "logprob": -1, "position": at,
               "top_logprobs": []} for at in range(0, len(data), 4)]
    evidence = LogprobEvidence(status="available", reason="", requested_top_logprobs=0, tokens=tokens)
    spec = pack_specs(pack_config([case([user(text("Which fruit?"), image(data_url(GIF)))])]))[0]
    for quoted in (data, wrapped, data_url(GIF)):
        answer = record(output=f"apple {quoted}", reasoning=quoted, logprob_evidence=evidence,
                        assistant_message={"role": "assistant", "content": quoted, "refusal": None})
        scored = scored_response(spec, answer, images=image_data(spec.messages))
        saved = scored.model_dump_json()
        assert not any(data[at:at + 20] in saved for at in range(len(data) - 20)), quoted
        assert scored.output.startswith("apple ") and "[image data omitted " in scored.output
        assert scored.logprob_evidence.tokens == [] and scored.assistant_message["refusal"] is None
        # The marked difference still points into the saved text.
        assert scored.score is False and scored.answer_diff.received.length == len(scored.output)
    plain = scored_response(spec, record(output="pear", logprob_evidence=evidence.model_copy(update={"tokens": evidence.tokens[:2]})),
                           images=image_data(spec.messages))
    assert len(plain.logprob_evidence.tokens) == 2


@pytest.mark.parametrize("answer,check,score", [
    (DATA, {"scorer": "contains", "expected": "image"}, False),
    (DATA, {"scorer": "contains", "expected": "omitted"}, False),
    ("apple " + DATA, {"scorer": "contains", "expected": "apple", "must_not_contain": ["omitted"]}, True),
    (json.dumps({"url": data_url()}), {"scorer": "json", "schema": {
        "type": "object", "properties": {"url": {"type": "string", "pattern": "^data:image/png;base64,iVBOR"}}}}, True),
], ids=["marker word", "marker word omitted", "forbidden marker word", "json"])
def test_the_answer_is_scored_as_received(answer, check, score):
    from tests.test_judging import record

    question = {key: value for key, value in {**case(), **check}.items() if key != "expected" or "expected" in check}
    scored = scored_response(pack_specs(pack_config([question]))[0], record(output=answer), images=image_data(MESSAGES))
    assert scored.score is score
    assert CANARY not in scored.model_dump_json() and "[image data omitted " in scored.output


@pytest.mark.parametrize("secret", ["sk-" + "Ab1" * 20 + "-tail", "head." + DATA[100:160] + ".tail"])
def test_credentials_are_redacted_whole_beside_images(secret):
    body = json.dumps({"error": f"key {secret} rejected for {data_url()}"}).encode()
    redacted = server_error_message(body, "application/json", secrets=[secret], images=image_data(MESSAGES))
    assert unmarked(redacted) == server_error_message(body, "application/json", secrets=[secret]).partition(" for ")[0] + (
        " for data:image/png;base64,[image data omitted]")
    assert "tail" not in redacted and "head" not in redacted and "sk-" not in redacted


def test_only_requests_with_images_have_long_tokens_removed_from_server_errors():
    # A server may cut the data it quotes, so a short run after the data URL prefix goes too.
    body = json.dumps({"error": f"bad url data:image/png;base64,{DATA[:12]} and {DATA[8:80]} at offset 7"}).encode()
    redacted = server_error_message(body, "application/json", images=image_data(MESSAGES))
    assert unmarked(redacted) == ("bad url data:image/png;base64,[image data omitted] and [image data omitted] at offset 7")
    assert DATA[8:80] in server_error_message(body, "application/json", images=[])


@pytest.mark.realtime(reason="sends real loopback requests")
def test_an_unused_pack_is_saved_without_its_images(tmp_path):
    output = tmp_path / "run"
    with server() as (url, bodies):
        config = write_config(tmp_path, url, "pack", checks=["access"])
        main(["run", "--config", config, "--skip-preflight", "--output", str(output)])
    assert bodies and not any(CANARY.encode() in body for body in bodies)
    assert_no_image_data(output)
    assert RunConfig.model_validate(json.loads((output / "report.json").read_text())["manifest"]["config"])


@pytest.mark.asyncio
@pytest.mark.realtime(reason="opens the real HTTP client over a mock transport")
@pytest.mark.parametrize("answer", ["apple", "It shows " + "data:image/png;base64," + DATA], ids=["plain", "quoting"])
async def test_judges_receive_the_omitted_image(monkeypatch, answer):
    from giraffe.judging import judge_records
    from tests.test_judging import configuration, record, response, transport

    received = []

    def handler(request):
        received.append(request.content.decode())
        return response('{"reason":"Same fruit.","verdict":true}')

    transport(monkeypatch, handler)
    judged = case(scorer="judge", rubric="Names the fruit.")
    spec = pack_specs(pack_config([judged], judging=configuration().judging.model_dump()))[0]
    answered = scored_response(spec, record(output=answer).model_copy(update={"fixture_id": spec.fixture_id}),
                              images=image_data(spec.messages))
    await judge_records(configuration(), [answered], [spec])
    assert answered.judgement.status == "pass"
    assert received and all(CANARY not in body and OMITTED in body for body in received)


@pytest.mark.realtime(reason="uses the real Web app lifecycle")
async def test_web_run_and_saved_config_hold_no_image_data(tmp_path):
    from tests.test_web import browser, finished, start

    with server() as (url, bodies):
        values = json.loads(Path(write_config(tmp_path, url, "pack")).read_text())
        runs = tmp_path / "runs"
        runs.mkdir()
        async with browser(runs) as client:
            identifier = await start(client, values)
            assert CANARY not in (await client.get(f"/api/runs/{identifier}")).text
            for _ in range(20):
                detail = await finished(client, identifier)
                if detail["state"] not in {"queued", "running", "stopping"}:
                    break
            assert detail["state"] == "completed", detail
            saved = (await client.get(f"/api/runs/{identifier}/config.json")).json()
            requests = [await client.get(f"/api/runs/{identifier}/requests/{row['id']}")
                        for row in detail["report"]["requests"]]
            again = await client.post("/api/runs", json={"config": saved})
    assert any(CANARY.encode() in body for body in bodies)
    assert CANARY not in json.dumps([detail, saved, [response.text for response in requests]])
    assert saved["request_pack"]["cases"][0]["messages"] == without_images(MESSAGES)
    assert again.status_code == 422 and "does not keep image data" in again.text
    for path in runs.rglob("*"):
        assert not path.is_file() or CANARY not in path.read_text(), path


# --- Running saved questions again ---------------------------------------------------------------


@pytest.mark.realtime(reason="sends real loopback requests")
def test_a_saved_image_run_needs_its_original_questions(tmp_path, capsys):
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"version": 1, "cases": [case()]}))
    with server() as (url, bodies):
        main(["run", "--config", write_config(tmp_path, url, "pack"), "--output", str(first)])
        capsys.readouterr()
        before = len(bodies)
        assert main(["run", "--from", str(first), "--output", str(second)]) == 4
        assert "--request-pack FILE" in "".join(capsys.readouterr()) and len(bodies) == before
        assert main(["run", "--from", str(first), "--request-pack", str(questions), "--output", str(second)]) != 4
        other = [MESSAGES[0], user(image(data_url(b"another image")))]
        main(["run", "--config", write_config(tmp_path, url, "pack", other), "--output", str(third)])
    assert any(CANARY.encode() in body for body in bodies[before:])
    old, new = (json.loads((path / "report.json").read_text())["manifest"]["config"] for path in (first, second))
    assert old["request_pack"] == new["request_pack"]

    # Runs with the same images are the same workload. Another image is another workload.
    for path, differs in ((second, False), (third, True)):
        capsys.readouterr()
        assert main(["compare", str(path), "--baseline", str(first)]) != 4
        assert ("Request pack identity differs" in "".join(capsys.readouterr())) is differs

    page = page_payload((first / "report.html").read_text())["next_run"]
    assert page["needs_questions"] is True and page["portable"] is None
    assert page["from"] == f"giraffe run --from {shlex.quote(str(first.resolve()))} --request-pack <questions-file>"
    # The missing images do not block other checks from being added.
    assert page["needs_settings"]["json"] is None and page["needs_settings"]["scale_down"]


@pytest.mark.realtime(reason="sends real loopback requests")
def test_a_pack_at_the_size_limit_can_run_again(tmp_path):
    # The omitted form of a tiny image is longer than its data, so the saved pack is over 1 MiB.
    pack = {"version": 1, "cases": [case([user(text(""), image(data_url(b"tiny")))])]}
    pack["cases"][0]["messages"][0]["content"][0]["text"] = "x" * (2 ** 20 - len(json.dumps(pack)) - 8)
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps(pack))
    first, second = tmp_path / "first", tmp_path / "second"
    with server() as (url, _):
        config = tmp_path / "giraffe.json"
        config.write_text(json.dumps({"config_version": 2, "targets": [{"name": "local", "url": url, "model": "test"}],
                                      "checks": ["correctness"], "request_source": "request_pack"}))
        assert main(["run", "--config", str(config), "--request-pack", str(questions), "--output", str(first)]) != 4
        saved = load_report(first).manifest["config"]
        assert len(json.dumps(saved["request_pack"])) > 2 ** 20
        assert main(["run", "--from", str(first), "--request-pack", str(questions), "--output", str(second)]) != 4
    assert page_payload((first / "report.html").read_text())["next_run"]["needs_questions"] is True
    pack["cases"][0]["messages"][0]["content"][0]["text"] += "x" * 200
    with pytest.raises(ValidationError, match="exceeds 1 MiB"):
        pack_config(pack["cases"])


def test_images_are_not_kept_in_memory_after_use():
    url = data_url(b"kept?" * 1000)
    before = sys.getrefcount(url)
    without_images([user(image(url))])
    assert sys.getrefcount(url) == before


def test_an_inline_pack_with_its_images_still_conflicts_with_a_pack_file(tmp_path, capsys):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"version": 1, "cases": [case()]}))
    assert main(["validate", "--config", write_config(tmp_path, "http://127.0.0.1:9", "pack"),
                 "--request-pack", str(questions)]) == 4
    assert "Do not combine an inline request_pack" in "".join(capsys.readouterr())


def test_the_omitted_form_loads_only_where_nothing_is_sent(tmp_path):
    omitted = without_images(MESSAGES)
    assert without_images(omitted) == omitted
    with pytest.raises(ValidationError, match="does not keep image data"):
        pack_config([case(omitted)])
    with pytest.raises(ValidationError, match="does not keep image data"):
        pack_config([case(omitted)], checks=["knee"])
    for model in (SavedConfig, ConfigDraft):
        assert pack_config([case(omitted)], model=model).request_pack.images_omitted
    assert pack_config([case(omitted)], checks=["access"]).request_pack.images_omitted
    with pytest.raises(ValueError, match="use the original image"):
        load_custom_fixtures(custom_file(tmp_path, omitted))


# --- Identity ------------------------------------------------------------------------------------


def test_history_keys_match_between_live_and_saved_runs_and_change_with_the_image():
    from giraffe.arrival_history import workload_keys
    from giraffe.correctness_history import fixture_keys
    from giraffe.deployment import safe_config
    from giraffe.request_pack import judging_identity

    def keys(messages, model=RunConfig, saved=False):
        judge = {"judges": [{"name": "j", "url": "http://judge", "model": "m"}]}
        config = pack_config([case(messages, scorer="judge", rubric="Names it.")], model=model,
                             checks=["load", "correctness"], judging=judge)
        if saved:
            config = SavedConfig.model_validate(safe_config(config.model_dump(mode="json")))
        return workload_keys(config), fixture_keys(config), judging_identity(config)

    live = keys(MESSAGES)
    assert all(live) and keys(MESSAGES, saved=True) == live
    changed = keys([user(text("Which fruit?"), image(data_url(b"another image")))])
    original = keys([user(text("Which fruit?"), image())])
    for before, after in zip(original, changed, strict=True):
        assert before != after
    assert pack_identity(pack_config([case([user(image())])]))["sha256"] != \
        pack_identity(pack_config([case([user(image(data_url(b"another image")))])]))["sha256"]


def test_text_question_identity_is_unchanged():
    # The value before images were supported: a change would break every saved comparison.
    messages = [{"role": "user", "content": "Name the fruit."}]
    config = pack_config([{"fixture_id": "text", "messages": messages, "scorer": "judge", "expected": "apple",
                           "rubric": "Names it"}], judging={"judges": [{"name": "j", "url": "http://judge", "model": "m"}]})
    assert pack_identity(config)["sha256"] == "fcc6b299458b20f38cb86440a9d83ae1cb66d6e2f505611c2cf38563c9192c31"


# --- Preview, plan and Load ----------------------------------------------------------------------


@pytest.mark.parametrize(("source", "check"), [("pack", "correctness"), ("fixtures", "correctness"), ("pack", "knee")])
def test_validate_and_preview_say_an_image_is_included(tmp_path, capsys, source, check):
    config = write_config(tmp_path, "http://127.0.0.1:9", source, checks=[check])
    notice = "1 saved question includes images. Prompt sizes and time estimates count text only"
    outputs = {}
    for name, arguments in {"text": [], "json": ["--output-format", "json"], "shown": ["--show-config"]}.items():
        assert main(["validate", "--config", config, *arguments]) == 0
        outputs[name] = "".join(capsys.readouterr())
    for form in ("json", "text"):
        assert main(["preview", "--config", config, "--output-format", form]) == 0
        outputs["preview " + form] = "".join(capsys.readouterr())
    for name, output in outputs.items():
        assert notice in output and CANARY not in output, name
    if source == "pack":
        assert OMITTED in outputs["json"] and OMITTED in outputs["shown"] and OMITTED in outputs["preview json"]


def test_pack_preview_counts_images_beside_the_text_size():
    row, = pack_preview(pack_config())["cases"]
    assert row["images"] == 3 and row["input_chars"] == pack_specs(pack_config())[0].input_chars
    plain, = pack_preview(pack_config([case([{"role": "user", "content": "Hi"}])]))["cases"]
    assert "images" not in plain


@pytest.mark.parametrize("shape", ["short_short", "long_long"])
def test_a_fixture_label_named_images_does_not_make_it_an_image_question(tmp_path, shape):
    from giraffe.load_test import _shape_sources
    from giraffe.planning import image_warnings

    def chosen(**updates):
        path = custom_file(tmp_path, [{"role": "user", "content": "Which fruit?"}], **updates)
        config = RunConfig(targets=[{"name": "local", "url": "http://local", "model": "test"}], checks=["load"],
                           custom_fixtures=path)
        plain = json.loads(Path(path).read_text())[0] | {"fixture_id": "plain", "workload": {}}
        Path(path).write_text(json.dumps([*json.loads(Path(path).read_text()), plain]))
        specs = load_custom_fixtures(path)
        assert specs[0].workload == {**updates.get("workload", {}), "request_source": "custom_fixtures"}
        assert image_warnings(config) == []
        return [spec.fixture_id for spec in _shape_sources(config.load_test, shape.split("_")[0], specs)]

    assert chosen(workload={"images": 2}) == chosen() == ["fruit", "plain"]


def test_a_fixture_is_sized_by_its_message_text(tmp_path):
    call = {"id": "one", "type": "function", "function": {"name": "find", "arguments": "x" * 3000}}
    spec, = load_custom_fixtures(custom_file(tmp_path, [
        {"role": "user", "content": "Which fruit?"}, {"role": "assistant", "content": "Looking.", "tool_calls": [call]},
        {"role": "user", "content": "Well?"}]))
    assert spec.input_chars == len("Which fruit?" "Looking." "Well?")


@pytest.mark.realtime(reason="sends real loopback requests")
def test_a_custom_fixture_run_sends_its_images_again_from_the_original_file(tmp_path):
    with server() as (url, bodies):
        main(["run", "--config", write_config(tmp_path, url, "fixtures"), "--skip-preflight", "--output", str(tmp_path / "one")])
        before = len(bodies)
        assert main(["run", "--from", str(tmp_path / "one"), "--skip-preflight", "--output", str(tmp_path / "two")]) != 4
    assert any(CANARY.encode() in body for body in bodies[before:])


def test_load_never_guesses_the_size_of_an_image_question():
    from giraffe.load_test import _shape_sources, saved_shape_warnings
    from giraffe.planning import request_plan

    long_text = case([{"role": "user", "content": "x" * 8192}], fixture_id="long")
    short_text = case([{"role": "user", "content": "Hi"}], fixture_id="short")
    pictured = case([user(text("Which fruit?"), image())], fixture_id="pictured")

    def loaded(*cases, shape="long_long"):
        return pack_config(list(cases), checks=["load"],
                           load_test={"workloads": {"combinations": {"selected": [shape]}}})

    def chosen(*cases, shape="long_long"):
        config = loaded(*cases, shape=shape)
        return [spec.workload["case_id"] for spec in
                _shape_sources(config.load_test, shape.split("_")[0], pack_specs(config))]

    # A question of known size that fits is used; then one of unknown size; a known misfit comes last.
    assert chosen(long_text, pictured, short_text) == ["long"]
    assert chosen(short_text, pictured) == ["pictured"]
    assert chosen(short_text, pictured, shape="short_short") == ["short"]
    assert chosen(short_text) == ["short"]
    # Text of 12 characters would claim "too short for Long". The image makes the size unknown.
    assert saved_shape_warnings(loaded(pictured)) == []
    assert saved_shape_warnings(loaded(short_text))
    plan = [item if isinstance(item, str) else item["msg"] for item in request_plan(loaded(pictured))["warnings"]]
    assert any("use a file with only image questions" in item for item in plan)


# --- Browser -------------------------------------------------------------------------------------


def node(script):
    executable = shutil.which("node")
    if not executable:
        pytest.skip("Node is needed to check the browser code")
    result = subprocess.run([executable, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.realtime(reason="runs the UI modules in a Node subprocess")
def test_browser_stack_rows_match_python_and_the_editor_keeps_image_messages():
    from giraffe.question_stack import stack_text

    question = RequestPackCase.model_validate(case())
    result = node(f"const m=await import({json.dumps((STATIC / 'form-config.mjs').as_uri())});"
                  f"const item={json.dumps(case())};" """
const values=new Map([['message_count',String(item.messages.length)],...item.messages.flatMap((message,i)=>[
 [`message_${i}_role`,m.messageType(message)],[`message_${i}_origin`,String(i)],[`message_${i}_content`,m.contentText(message)]])]);
console.log(JSON.stringify({rows:m.stackDetails(item).messages.map((row,i)=>m.stackRowText(row,item.messages[i])),
 excerpts:item.messages.map(m.messageExcerpt),kept:m.messagesFromValues(item,values)}));""")
    assert result["rows"] == stack_text(question).splitlines()[1:]
    assert "2 images" in result["rows"][1] and "1 image" in result["rows"][3]
    assert result["excerpts"][1] == "[2 images] Which fruit?\nName é only." and result["excerpts"][3] == "[1 image]"
    assert result["kept"] == MESSAGES


@pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")
def test_request_preview_counts_images_beside_the_text_size():
    from tests.test_ux_catalogue import browser_logic

    config = pack_config([case([user(image())]), case([{"role": "user", "content": "Hi"}], fixture_id="plain")])
    browser_logic(f"const preview={json.dumps(pack_preview(config))};state.config={config.model_dump_json()};" + r"""
state.requestPreview={status:'current',revision:state.configRevision,route:state.routeVersion,config:state.config};
nodes['#request-pack-preview']={innerHTML:''};
// The page counts the questions itself until the server has sent a preview.
for(const cases of [preview.cases,[]]){
 state.requestPreview={...state.requestPreview,data:{...preview,cases}};renderRequestPreview();
 const markup=nodes['#request-pack-preview'].innerHTML;
 assert.match(markup,/0 input characters · 1 image · weight/);
 assert.match(markup,/2 input characters · weight/);
}
""")


@pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")
def test_question_editor_shows_image_messages_read_only_and_saves_them_unchanged():
    from tests.test_ui_question_tools import tool_editor

    result = tool_editor(r"""
let form=await openQuestion('fruit');
const field=index=>form.elements[`message_${index}_content`];
const locked=[0,1,2,3].map(index=>field(index).hasAttribute('readonly'));
const rows=form.querySelectorAll('.stack-row').map(node=>node.textContent);
const markup=form.innerHTML;
type(form.elements.example_expected,'pear');await save();
const saved=datasetCases().find(item=>item.fixture_id==='fruit');
console.log(JSON.stringify({locked,rows,markup,messages:saved.messages,expected:saved.expected}));
""", pack_config())
    assert result["locked"] == [False, True, False, True]
    assert "2 images" in result["rows"][1] and CANARY not in result["markup"]
    assert result["messages"] == MESSAGES and result["expected"] == "pear"


@pytest.mark.realtime(reason="runs the UI harness in a Node subprocess")
def test_results_show_the_image_was_sent_without_estimating_its_tokens():
    from tests.test_ux_catalogue import browser_logic

    messages = json.dumps(without_images([user(text("Which fruit?"), image())]))
    browser_logic(r"""
nodes['#request-dialog']={showModal(){this.shown=true;}};
const record={id:'request-one',target:'local',fixture_id:'pack:fruit',scenario:'pack_control',check_ids:['correctness'],status:'completed',valid:true,score:true,elapsed_ms:30,output:'apple',output_chars:5,input_chars:12,tool_calls:[],workload:{images:7},evaluation:{scorer:'exact',expected:'apple',expected_provided:true,messages:MESSAGES}};
state.detail={report:{manifest:{config:{retention:'all'}},requests:[record]}};
openRequest('request-one');
const markup=nodes['#request-dialog'].innerHTML;
assert.match(markup,/12 characters · 1 image/);
assert.doesNotMatch(markup,/12 characters · ~/);
record.output='apple [image data omitted 0123456789ab]';record.output_chars=400;
assert.equal(responseSavingNote(record),'');
record.output='apple';assert.equal(responseSavingNote(record),'Response truncated');
assert.match(markup,/Which fruit\?\n\[Image · omitted:image\/png;bytes=\d+;sha256=[0-9a-f]{64}\]/);
""".replace("MESSAGES", messages))


def test_live_failure_excerpt_and_rerun_hint_name_the_images(tmp_path):
    from tests.test_check_intent_round2_core import record
    from tests.test_live_progress import LiveProgress, Stream, check, condition, report

    settings = pack_config([case([user(text("Which fruit?"), image())])])
    settings.targets[0].name = "alpha"
    view = LiveProgress(Stream(tty=True), settings)
    view({"event": "request_completed", "target": "alpha", "condition_id": "c", "condition_summary": {"failed": 1},
          "request": {"id": "one", "score": False, "status": "completed", "check_ids": ["correctness"]}})
    view.observe_record(record("one", target="alpha", condition_id="c", score=False, output="pear", evaluation={
        "messages": without_images([user(text("Which fruit?"), image())]), "scorer": "exact", "expected": "apple",
        "expected_provided": True}))
    view(condition("c", "failed", check_id="correctness"))
    assert "Prompt  [1 image] Which fruit?" in "\n".join(view.inspection.lines(settings))
    view.finish(report([check("correctness", "fail").model_copy(update={"target": "alpha"})]))
    assert view.rerun_hint(tmp_path, skip_preflight=False).endswith("--request-pack <questions-file>")
