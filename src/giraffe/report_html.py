"""report.html for a saved run folder: the one writer every caller uses.

Protocol, per run folder: render the export from the bytes of report.json (in
this process, or in a child process for the UI server) into a uniquely named
temporary file; then, holding the folder's lock (`storage.run_folder_lock`,
which every report.json writer also holds), re-hash report.json and replace
report.html only when the report is unchanged and the folder still exists.
Otherwise the temporary file is discarded without a warning: a newer
report.json gets its own page from its own writer. The lock is never held
while rendering, so report.json writers wait only for the short replacement.

At most CONCURRENT_RENDERS renders run at once in a process. A copy of the
folder's page (a download) checks again, after that wait, whether the saved
page has become current, and serves it instead of rendering again. The UI
server admits its renders on its event loop first (web.py), so a render that
waits there holds no worker thread; the CLI waits here. Likewise the UI waits
for the folder's lock on its event loop between rendering and replacing
(`prepare_report_html`, `RenderedPage.publish`). Reading a current page takes
no lock at all (`open_current_page`): pages are only ever replaced by rename.

A saved page is current when it carries this exporter's marker and the hash and
folder of the report.json it was rendered from (see `is_current`).
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import json
import logging
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from giraffe import states
from giraffe.storage import format_size, fsync_directory, read_run_metadata, run_folder_lock, run_lock, update_metadata

logger = logging.getLogger(__name__)

WRITTEN, SKIPPED, FAILED, DISCARDED, INTERRUPTED = "written", "skipped", "failed", "discarded", "interrupted"
# The destination is not safe to write (html_write_refusal); the page is not rendered.
REFUSED = "refused"
# Why a render stopped before it finished (HTMLInterrupted.reason); None is the CLI's Ctrl-C.
TIMED_OUT, SERVER_STOPPED, KILLED = "timed_out", "server_stopped", "killed"
# A child render that takes longer is stopped, and the page is not written.
RENDER_TIMEOUT_SECONDS = 15 * 60
CONCURRENT_RENDERS = 1
_render_slots = threading.BoundedSemaphore(CONCURRENT_RENDERS)


# Where pages go, and which files are Giraffe pages: checked before anything is rendered.
HTML_RUN_ID_META = "giraffe-run-id"  # names the run an HTML file was rendered from
# Giraffe's markers sit in the head of a page; only this much of a file is read to recognise one.
HTML_MARKER_BYTES = 64 * 1024


def default_html_path(source: Path) -> Path:
    """Where ``giraffe report SOURCE --html`` writes without --output: ``report.html`` for a run directory or its
    ``report.json``; the full file name plus ``.report.html`` beside any other report file (``a.json`` ->
    ``a.json.report.html``), so no two inputs share a default, none defaults to itself and ``report.html`` stays
    reserved for the run directory."""
    if source.is_dir():
        return source / "report.html"
    return source.parent / ("report.html" if source.name == "report.json" else f"{source.name}.report.html")


def _open_regular(path: Path):
    """`path` opened for reading only when it is itself a regular file: never through a symbolic link (dangling
    or not), and never a directory or other special file; ``None`` otherwise. Every check of a destination or a
    page reads through this, so a path is judged by what it is, not by what it points to."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
                             | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            return None
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


def _is_symlink(path: Path) -> bool:
    """Whether the destination itself is a symbolic link, dangling or not (lstat; never follows it)."""
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except OSError:
        return False


def html_run_id(path: Path) -> str | None:
    """The run id a Giraffe HTML report was rendered from; ``None`` when ``path`` is not one (a symbolic link
    never is one, whatever it points to)."""
    handle = _open_regular(path)
    if handle is None:
        return None
    try:
        with handle:
            head = handle.read(HTML_MARKER_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    return _page_run_id(head)


def _page_run_id(head: str) -> str | None:
    if not re.match(r"\ufeff?\s*<!doctype html", head, re.IGNORECASE):
        return None  # JSON or any other file quoting Giraffe's markers is never Giraffe HTML
    match = re.search(r'<meta name="' + HTML_RUN_ID_META + r'" content="([^"]*)">', head)
    return html.unescape(match.group(1)) if match else None


def html_write_refusal(destination: Path, source: Path, run_id: str | None, *, default: bool) -> str | None:
    """Why the page for the report file ``source`` must not replace ``destination``; ``None`` when it may.

    Nothing that is not Giraffe HTML is ever replaced, nor the report being read. A run folder's own
    report.html may replace Giraffe HTML of any run; another ``default`` destination only its own run's page
    (``run_id``; ``None`` before the report is read, when only that comparison is left out); a destination the
    user chose (``default=False``) any Giraffe HTML. `write_report_html` checks this before rendering and again
    just before replacing the page.
    A destination is judged by what it is (lstat), never by what it points to: a symbolic link there, dangling
    or not, is refused before anything else is looked at, and is never replaced.
    """
    if _is_symlink(destination):
        return f"{destination} is a symbolic link, not a Giraffe HTML report"
    if destination.resolve() == source.resolve() or (
            destination.exists() and source.exists() and os.path.samefile(destination, source)):
        return f"{destination} is the report being read"
    canonical = source.name == "report.json" and destination.resolve() == (source.parent / "report.html").resolve()
    if os.path.lexists(destination):
        found = html_run_id(destination)
        if found is None:
            return f"{destination} exists and is not a Giraffe HTML report"
        if default and not canonical and run_id is not None and found != run_id:
            return f"{destination} is the HTML report of run {found}"
    return None


def remove_giraffe_page(page: Path) -> None:
    """Remove `page` only when it is Giraffe HTML (never a symlink, nor any other file); logs a failure."""
    try:
        if _is_symlink(page) or html_run_id(page) is None:
            return
        page.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove the outdated %s", page, exc_info=True)


def output_collision(outputs: dict[str, Path | None], inputs: dict[str, Path | None]) -> str | None:
    """Why these output paths cannot all be written: one is a symbolic link (judged before anything else, dangling
    or not: an output is never written through one), one is an input (by path or as the same file), or two
    outputs are the same file. `inputs` maps what each input is ("the report being read") to its path."""
    def same(a: Path, b: Path) -> bool:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))

    items = [(label, path) for label, path in outputs.items() if path is not None]
    for label, path in items:
        if _is_symlink(path):
            return (f"{label} {path} is a symbolic link; pass a different "
                    f"{'--output' if label == 'HTML' else 'path'}.")
    for label, path in items:
        for what, item in inputs.items():
            if item is not None and same(path, item):
                return f"{label} {path} is {what}; pass a different {'--output' if label == 'HTML' else 'path'}."
    for index, (label, path) in enumerate(items):
        for other, other_path in items[index + 1:]:
            if same(path, other_path):
                return f"{label} and {other} are the same file ({path}); pass different paths."
    return None


class HTMLInterrupted(BaseException):
    """Stops only the report.html render: from a caller's signal handler, or a stopped child render."""

    def __init__(self, reason: str | None = None):
        super().__init__(reason)
        self.reason = reason


# Why a page was discarded: a newer report.json gets its own page from its own writer.
CHANGED = "the report changed or was removed while the page was rendered"


@dataclass(frozen=True)
class HTMLResult:
    """What happened to report.html: `path` is set exactly when it was WRITTEN; otherwise `detail` is the
    one-line reason it was not (for logs, HTTP errors and a failed explicit export) and `error` is the
    exception behind a failure. `warning` is the one line to show a reader of the run, when any.
    """
    status: str
    path: Path | None = None
    warning: str | None = None
    peak_rss_bytes: int | None = None
    detail: str | None = None
    error: BaseException | None = None


def _failure_reason(error: OSError) -> str:
    import errno
    return {errno.ENOSPC: "disk full", errno.EDQUOT: "disk quota exceeded",
            errno.EROFS: "read-only disk", errno.EACCES: "permission denied",
            errno.EPERM: "permission denied"}.get(error.errno, "disk write error")


def _interruption(reason: str | None) -> str:
    return {TIMED_OUT: f"rendering took longer than {RENDER_TIMEOUT_SECONDS // 60} minutes",
            SERVER_STOPPED: "the UI server stopped"}.get(reason, "interrupted")


def html_warning(status: str, *, directory: Path, detail: object = None) -> str | None:
    """The single formatter for report.html warnings."""
    if status == SKIPPED:
        size, limit = detail
        return (f"HTML report skipped: report.html ({format_size(size)}) would exceed the per-run "
                f"storage limit ({format_size(limit)}); report.json is complete")
    if status == INTERRUPTED:
        from giraffe.report_export import display_path
        regenerate = f"Regenerate: giraffe report {display_path(directory)} --html"
        if detail in {None, KILLED}:  # Ctrl-C in the CLI, or a child render killed from outside
            return f"report.html not written (interrupted). {regenerate}"
        return f"report.html not written: {_interruption(detail)}. {regenerate}"
    if status == REFUSED:
        return f"report.html not written: {detail}"  # detail: the html_write_refusal reason
    if status == FAILED:
        if isinstance(detail, OSError):
            return f"HTML report could not be saved: {_failure_reason(detail)}; report.json is complete"
        kind = getattr(detail, "kind", type(detail).__name__)
        return f"HTML report could not be generated ({kind}); report.json is complete"
    return None


def _source_hash(report_path: Path) -> str | None:
    """SHA-256 of a report file, read in chunks; None when it does not exist."""
    try:
        with open(report_path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except (FileNotFoundError, NotADirectoryError):
        return None


class ReportUnreadable(ValueError):
    """report.json is not a readable Giraffe report; `kind` is the loader's error type."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind


def _one_line(error: Exception) -> str:
    from pydantic import ValidationError

    message = error.errors()[0]["msg"].removeprefix("Value error, ") if isinstance(error, ValidationError) else str(error)
    return " ".join(message.split())


def render_file(report_path: Path, temporary: Path) -> dict:
    """Render the report at `report_path` (in its run folder) into `temporary`; returns its hash and size."""
    from giraffe.models import RunReport
    from giraffe.report_export import render_report_html

    directory = report_path.parent
    try:
        data = report_path.read_bytes()  # The render needs the whole report; its hash is of these bytes.
    except (FileNotFoundError, NotADirectoryError):
        return {"sha256": None}
    digest = hashlib.sha256(data).hexdigest()
    try:
        report = RunReport.model_validate_json(data)
    except ValueError as error:
        raise ReportUnreadable(type(error).__name__, _one_line(error)) from error
    html = render_report_html(report, directory, source_sha256=digest, report_path=report_path)
    encoded = html.encode("utf-8")
    with open(temporary, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return {"sha256": digest, "size": len(encoded), "run_id": report.run_id,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)}


class RenderFailed(Exception):
    """The child process could not render the page; `kind` is the original error type."""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind


# The child pins this Giraffe installation, as the UI's report reader process does.
# It runs in its own session (a terminal Ctrl-C reaches only the server, which
# stops it) and exits when its stdin closes, so it never outlives the server.
_CHILD_PROGRAM = """\
import importlib.util, json, os, sys, threading
spec = importlib.util.spec_from_file_location("giraffe", sys.argv[1])
package = importlib.util.module_from_spec(spec)
sys.modules["giraffe"] = package
spec.loader.exec_module(package)

def orphaned():
    sys.stdin.buffer.read()
    os._exit(1)

threading.Thread(target=orphaned, daemon=True).start()
from pathlib import Path
from giraffe.report_html import ReportUnreadable, _one_line, render_file
try:
    result = render_file(Path(sys.argv[2]), Path(sys.argv[3]))
except Exception as error:
    unreadable = isinstance(error, ReportUnreadable)
    print(json.dumps({"error": error.kind if unreadable else type(error).__name__,
                      "message": str(error).partition(": ")[2] if unreadable else _one_line(error),
                      "unreadable": unreadable}))
    sys.stdout.flush()
    os._exit(1)
print(json.dumps(result))
sys.stdout.flush()
os._exit(0)  # Not a normal shutdown: the stdin watcher thread holds stdin's lock.
"""


class ChildRenders:
    """The child processes rendering report.html for one UI server; `stop` ends them for shutdown."""

    def __init__(self):
        self._guard = threading.Lock()
        self._processes: set[subprocess.Popen] = set()
        self.stopped = False

    def render(self, report_path: Path, temporary: Path) -> dict:
        """A `write_report_html` render that runs in a child process of this group."""
        return _render_in_child(report_path, temporary, self)

    def _start(self, arguments: list[str], **options) -> subprocess.Popen:
        with self._guard:
            if self.stopped:
                raise HTMLInterrupted(SERVER_STOPPED)
            process = subprocess.Popen(arguments, start_new_session=True, **options)
            self._processes.add(process)
            return process

    def _finished(self, process: subprocess.Popen) -> None:
        with self._guard:
            self._processes.discard(process)

    def stop(self) -> None:
        """Stop every running render now; later renders of this group do not start."""
        with self._guard:
            self.stopped = True
            processes = list(self._processes)
        for process in processes:
            with contextlib.suppress(OSError):
                process.kill()


def _render_in_child(report_path: Path, temporary: Path, children: ChildRenders | None = None) -> dict:
    """The same render in a child process, so a large export never runs in the UI server.

    Raises HTMLInterrupted when the child runs longer than RENDER_TIMEOUT_SECONDS,
    when its group is stopped, or when it is killed; ReportUnreadable when
    report.json cannot be loaded; RenderFailed when the render fails otherwise.
    """
    import giraffe
    children = children or ChildRenders()
    package_file = str(Path(giraffe.__file__).resolve())
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = children._start([sys.executable, "-P", "-c", _CHILD_PROGRAM, package_file, str(report_path),
                                   str(temporary)], stdin=subprocess.PIPE, stdout=output, stderr=errors)
        try:
            try:
                returncode = process.wait(timeout=RENDER_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                raise HTMLInterrupted(TIMED_OUT) from None
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            children._finished(process)
        if returncode != 0 and children.stopped:
            raise HTMLInterrupted(SERVER_STOPPED)
        if returncode < 0:
            raise HTMLInterrupted(KILLED)
        output.seek(0)
        lines = output.read().decode("utf-8", "replace").strip().splitlines()
        try:
            value = json.loads(lines[-1])
        except (IndexError, ValueError):
            errors.seek(0)
            message = errors.read().decode("utf-8", "replace").strip().splitlines()
            raise RenderFailed("ChildProcessError", message[-1] if message else f"exit {returncode}") from None
    if returncode != 0 or "error" in value:
        failure = ReportUnreadable if value.get("unreadable") else RenderFailed
        raise failure(value.get("error", "ChildProcessError"), value.get("message", ""))
    return value


def copy_current_page(directory: Path, output: Path) -> HTMLResult | None:
    """Copy the folder's saved page to `output` when it is current for report.json; takes no lock (see
    `open_current_page`): the bytes copied are those of the page that was checked."""
    handle = open_current_page(directory)
    if handle is None:
        return None  # Also keeps a folder without a current page (perhaps not a run at all) unchanged.
    with handle, open(output, "wb") as stream:
        shutil.copyfileobj(handle, stream)
    return HTMLResult(WRITTEN, path=output)


def write_report_html(directory: Path, *, max_run_storage: int = 0, output: Path | None = None,
                      source: Path | None = None, chosen: bool = False, isolate: bool = False,
                      render: Callable[[Path, Path], dict] | None = None, reuse_current: bool = False) -> HTMLResult:
    """Write report.html for a saved run folder (see the module docstring).

    The result's warning is the one line to show; details go to the debug log.

    report.html counts toward `max_run_storage` together with report.json; when
    it would exceed the limit it is skipped and any older page is removed. Any
    other `output` (another file's `<name>.report.html`, or an explicit --output)
    is written without the limit; with
    `reuse_current` (a download) it is a copy of the folder's page when that page
    is current, rendered only otherwise. `source` is the report file when it is
    not the folder's report.json (`giraffe report FILE --html`).
    Every caller gets the same destination check (`html_write_refusal`; `chosen`:
    the user named `output`): a page that may not replace the file there is
    REFUSED, with the reason as its warning, and the file is left as it is.
    `render` renders a page (default: in this process; `isolate`: in a child
    process). Never raises for an export problem: the JSON report remains the
    record of the run.

    The two steps are also separate (`prepare_report_html`, then `RenderedPage.publish`), so the UI server
    can wait for the folder's lock on its event loop between them instead of in a worker thread.
    """
    prepared = prepare_report_html(directory, max_run_storage=max_run_storage, output=output, source=source,
                                   chosen=chosen, isolate=isolate, render=render, reuse_current=reuse_current,
                                   keep_slot=True)
    if isinstance(prepared, HTMLResult):
        return prepared
    try:
        return prepared.publish()
    finally:
        prepared.discard()


def prepare_report_html(directory: Path, *, max_run_storage: int = 0, output: Path | None = None,
                        source: Path | None = None, chosen: bool = False, isolate: bool = False,
                        render: Callable[[Path, Path], dict] | None = None, reuse_current: bool = False,
                        keep_slot: bool = False) -> HTMLResult | RenderedPage:
    """`write_report_html` up to the replacement: the final result when nothing is left to publish (a copy,
    a refusal, a failure), else the page rendered into its temporary file. Takes no folder lock.

    `keep_slot`: the returned page keeps this process's render slot until `discard`, so a copy waiting for
    the slot finds the page once it is published (the UI server's admission does this on its event loop)."""
    directory = Path(directory)
    source = Path(source) if source is not None else directory / "report.json"
    output = Path(output) if output is not None else directory / "report.html"
    # Judged by the path itself (its folder resolved, never the file): a link there is not the folder's page.
    in_folder = output.parent.resolve() / output.name == directory.resolve() / "report.html"
    copies_folder_page = reuse_current and not in_folder and source == directory / "report.json"
    render = render or (_render_in_child if isolate else render_file)
    if copies_folder_page and (copied := copy_current_page(directory, output)):
        return copied
    if refused := _refused(output, source, None, chosen=chosen, directory=directory):
        return refused  # Known before rendering; the run is compared again once the page is rendered.
    _render_slots.acquire()
    held, page = True, None
    try:
        # Another writer may have saved the current page while this one waited.
        if copies_folder_page and (copied := copy_current_page(directory, output)):
            return copied
        try:
            handle = tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False)
        except OSError as error:
            if in_folder and isinstance(error, (FileNotFoundError, NotADirectoryError)):
                return HTMLResult(DISCARDED, detail=CHANGED)  # The run folder is gone; never recreate it.
            return _failed(directory, error)
        temporary = Path(handle.name)
        handle.close()
        page = RenderedPage(directory, source, output, temporary, in_folder=in_folder,
                            max_run_storage=max_run_storage if in_folder else 0, chosen=chosen)
        if (result := page.render_with(render)) is not None:
            page.discard()
            return result
        if keep_slot:
            page.slot, held = _render_slots, False  # released by discard()
        return page
    except BaseException:
        if page is not None:
            page.discard()
        raise
    finally:
        if held:
            _render_slots.release()


@dataclass
class RenderedPage:
    """A page rendered into its temporary file, not yet published."""
    directory: Path
    source: Path
    output: Path
    temporary: Path
    in_folder: bool
    max_run_storage: int
    chosen: bool
    rendered: dict | None = None
    slot: threading.BoundedSemaphore | None = None  # the render slot this page keeps until discard()

    def render_with(self, render: Callable[[Path, Path], dict]) -> HTMLResult | None:
        """Render into the temporary file; the final result when there is nothing to publish."""
        directory, source = self.directory, self.source
        try:
            rendered = render(source, self.temporary)
        except HTMLInterrupted as interruption:
            return HTMLResult(INTERRUPTED, warning=html_warning(INTERRUPTED, directory=directory, detail=interruption.reason),
                              detail=_interruption(interruption.reason))
        except Exception as error:
            if not source.is_file():
                return HTMLResult(DISCARDED, detail=CHANGED)
            logger.debug("report.html could not be generated for %s", directory, exc_info=True)
            return HTMLResult(FAILED, warning=html_warning(FAILED, directory=directory, detail=error),
                              detail=" ".join(str(error).split()) or type(error).__name__, error=error)
        if rendered.get("sha256") is None:
            return HTMLResult(DISCARDED, detail=CHANGED)
        self.rendered = rendered
        return None

    def publish(self) -> HTMLResult:
        """Replace the destination with the page when its report.json is unchanged and the destination may be
        replaced. A page in the folder is replaced under the folder's lock, so no report.json writer can come
        between the check and the replacement (a caller that already holds it takes no second lock); a copy
        elsewhere needs no lock."""
        directory, source, output, temporary = self.directory, self.source, self.output, self.temporary
        rendered = self.rendered
        peak = rendered.get("peak_rss_bytes")
        try:
            with run_folder_lock(directory) if self.in_folder else contextlib.nullcontext():
                if _source_hash(source) != rendered["sha256"]:
                    return HTMLResult(DISCARDED, peak_rss_bytes=peak, detail=CHANGED)
                # The file there now decides, not the one seen before rendering.
                if refused := _refused(output, source, rendered["run_id"], chosen=self.chosen, directory=directory,
                                       peak=peak):
                    return refused
                if self.max_run_storage and source.stat().st_size + rendered["size"] > self.max_run_storage:
                    remove_giraffe_page(output)  # A page that does not fit is not kept, even an older one.
                    warning = html_warning(SKIPPED, directory=directory, detail=(rendered["size"], self.max_run_storage))
                    return HTMLResult(SKIPPED, warning=warning, peak_rss_bytes=peak, detail=warning)
                try:
                    temporary.replace(output)
                    fsync_directory(output.parent)
                except OSError as error:
                    if self.in_folder and isinstance(error, (FileNotFoundError, NotADirectoryError)):
                        raise  # The run folder is gone.
                    logger.debug("report.html could not be saved for %s", directory, exc_info=True)
                    _remove_stale(directory, output)
                    return _failed(directory, error, peak)
        except (FileNotFoundError, NotADirectoryError):
            return HTMLResult(DISCARDED, peak_rss_bytes=peak, detail=CHANGED)  # The folder or its report is gone.
        except OSError as error:
            return _failed(directory, error, peak)
        return HTMLResult(WRITTEN, path=output, peak_rss_bytes=peak)

    def discard(self) -> None:
        """Remove the temporary file (nothing is left once the page was published); release a kept slot."""
        with contextlib.suppress(OSError):
            self.temporary.unlink(missing_ok=True)
        slot, self.slot = self.slot, None
        if slot is not None:
            slot.release()


def _refused(output: Path, source: Path, run_id: str | None, *, chosen: bool, directory: Path,
             peak: int | None = None) -> HTMLResult | None:
    if (reason := html_write_refusal(output, source, run_id, default=not chosen)) is None:
        return None
    return HTMLResult(REFUSED, warning=html_warning(REFUSED, directory=directory, detail=reason),
                      peak_rss_bytes=peak, detail=reason)


def _failed(directory: Path, error: OSError, peak: int | None = None) -> HTMLResult:
    return HTMLResult(FAILED, warning=html_warning(FAILED, directory=directory, detail=error),
                      peak_rss_bytes=peak, detail=str(error), error=error)


def _remove_stale(directory: Path, page: Path) -> None:
    """Remove a Giraffe page that describes another report.json than the folder's current one."""
    if page.parent.resolve() == directory.resolve() and not is_current(directory, page):
        remove_giraffe_page(page)


def is_current(directory: Path, page: Path | None = None) -> bool:
    """Whether a saved page shows the current report.json of `directory`: the one freshness test.

    Only a page from this exporter can be current: the hash and folder it records must match report.json
    now.
    """
    handle = open_current_page(directory, page)
    if handle is None:
        return False
    handle.close()
    return True


def open_current_page(directory: Path, page: Path | None = None):
    """The folder's page opened once, when it is current for report.json now; ``None`` otherwise.

    The caller reads or streams this same handle. No lock is needed: a page is only ever replaced by rename,
    so the open file is the one whose recorded source (from this handle) matched report.json's hash
    (computed in chunks). A symbolic link is never current, whatever it points to.
    """
    from giraffe.report_export import page_source

    directory = Path(directory)
    handle = _open_regular(page or directory / "report.html")
    if handle is None:
        return None
    try:
        head = handle.read(HTML_MARKER_BYTES).decode("utf-8", "replace")
        source = page_source(head)
        if source is not None and source == {"report_sha256": _source_hash(directory / "report.json"),
                                             "run_dir": _display_dir(directory)}:
            handle.seek(0)
            return handle
    except OSError:
        pass
    except BaseException:
        handle.close()
        raise
    handle.close()
    return None


def companion_html(json_path: Path) -> Path | None:
    """The run directory's report.html, only when it is current for its report.json (see `is_current`)."""
    path = Path(json_path).parent / "report.html"
    return path if is_current(path.parent, path) else None


def _display_dir(directory: Path) -> str:
    from giraffe.report_export import display_path
    return display_path(directory)


def record_html_warning(directory: Path, warning: str | None) -> None:
    """Append a report.html warning to the run's saved status; never creates the folder.

    The warning is `error_kind` html_export unless the status already carries another error's kind:
    reconciliation then clears it once report.html exists (an earlier error keeps its own kind)."""
    if not warning:
        return
    try:
        with run_lock(directory):
            kind = read_run_metadata(Path(directory) / ".web.json").get("error_kind")
            update_metadata(directory, {} if kind else {"error_kind": states.ERROR_KIND_HTML_EXPORT},
                            append_error=warning)
    except (FileNotFoundError, NotADirectoryError):
        logger.debug("Run folder %s is gone; report.html warning not recorded: %s", directory, warning)
    except (OSError, ValueError):
        logger.exception("Could not record the report.html warning for %s", directory)
