"""Public API: Browser, Session, run_script.

Session tool methods are generated from the server's ``tools/list`` schemas —
one method per browser tool, with the tool name and its schema properties
in snake_case (``waitForSelector`` → ``wait_for_selector``, ``backendNodeId``
→ ``backend_node_id``). :meth:`Session.call` is the escape hatch that also
accepts the raw tool and property names.
"""

from __future__ import annotations

import base64
import functools
import importlib
import itertools
import json
import os
import re
import subprocess
from collections.abc import Iterable, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .client import Client, _documented, find_binary
from .errors import ScriptError, ToolError

_SESSION_TOOLS = {"save", "session_new", "session_list", "session_close"}


# A goto that landed on an error page or a bot challenge is an MCP error, but
# here it returns the page: the caller reads `http_status` and decides.
_PAGE_ERRORS = ("http_error", "blocked")


def _error_code(result: dict) -> str | None:
    return (result.get("_meta") or {}).get("io.lightpanda/errorCode")


class PageResult(str):
    """What a navigation or action answered: a sentence that also carries fields.

    ``goto`` and the action tools describe what they did in prose — which
    element was clicked, whether a new window took over — and separately
    report where that left the page. Dropping either would lose something, so
    this is the sentence, unchanged for printing and comparison, with the
    fields as attributes:

    ```python
    r = page.goto(url="https://example.com/missing")
    print(r)        # Navigated successfully. HTTP 404 Not Found.
    r.http_status   # 404
    ```

    ``http_status`` is None before any response has arrived, ``title`` on a
    document that has none.
    """

    url: str
    http_status: int | None
    title: str | None

    def __new__(cls, text: str, page_state: dict):
        self = super().__new__(cls, text)
        self.url = page_state["url"]
        self.http_status = page_state.get("httpStatus")
        self.title = page_state.get("title") or None
        return self


class PageVerdict:
    """What :meth:`Session.judge` found: is this page worth reading?

    Every preset of the ``classify`` tool, asked in one call. Each is a bool,
    true when the model's probability reaches the threshold; ``scores`` keeps
    the probabilities themselves (None where the model gave no answer). The
    browser decides which presets there are: one added after this release
    still appears in ``scores`` and as an attribute.

    More than one can be true: a cookie banner can sit on top of a login wall,
    and a bot block is usually an error page too. :attr:`reason` names the
    strongest one.

    The model is not deterministic, so the same page can score a little
    differently from one call to the next, and a score near the threshold can
    land on either side of it.

    ```python
    verdict = page.judge()
    if not verdict.ok:
        print("skipping:", verdict.reason)  # is_paywall
    verdict.scores["is_blocked"]        # 0.03
    ```

    Questions passed to :meth:`Session.judge` are asked in the same call, and
    their answers land in :attr:`answers`.

    A page that answered 4xx or 5xx is judged by its status alone, without
    asking the model: :attr:`http_status` holds it, the check it names is
    true, and every score and answer is None.
    """

    is_blocked: bool
    """The page is behind a CAPTCHA, a Cloudflare challenge or a bot block."""
    is_captcha: bool
    """A CAPTCHA or human verification challenge covers the content."""
    is_consent_wall: bool
    """A cookie consent banner covers the content."""
    is_empty_catalog: bool
    """A search or filter found nothing: no results, no matches, 0 items."""
    is_error_page: bool
    """An error, such as page not found, stands in for the content."""
    is_login_wall: bool
    """A sign-in form or prompt stands in for the content."""
    is_paywall: bool
    """A subscription or payment prompt hides or cuts off the content."""
    is_unsupported_browser: bool
    """The site says this browser is unsupported, or that JavaScript must be
    enabled: its scripts failed or rejected Lightpanda."""
    is_loading: bool
    """The page says it is still loading (spinners, placeholders, loading
    text). A page that is blank while it loads says nothing, so this misses it."""
    is_age_gate: bool
    """An age check covers the content, asking the visitor to confirm they are
    an adult or to enter their date of birth."""
    is_region_blocked: bool
    """The site says the content is not available in the visitor's country or
    region."""
    is_rate_limited: bool
    """The site says too many requests were sent, and to slow down or try again
    later."""
    scores: dict[str, float | None]
    """Each check's probability, keyed by its attribute name."""
    answers: dict
    """The answers to the questions passed to :meth:`Session.judge`, keyed as
    asked and shaped as :meth:`Session.classify` returns them. Empty when none
    were passed."""
    http_status: int | None
    """The 4xx or 5xx status that decided the verdict without the model, or
    None when the model was asked."""

    def __init__(self, answers: dict, threshold: float, asked: Iterable[str] = ()):
        asked = set(asked)
        self.answers = {key: answers.get(key) for key in asked}
        self.scores = {_snake(preset): score for preset, score in answers.items() if preset not in asked}
        for attr, score in self.scores.items():
            setattr(self, attr, score is not None and score >= threshold)
        self.http_status = None

    @classmethod
    def _from_status(cls, http_status: int, asked: Iterable[str]) -> PageVerdict:
        checks = [attr for attr, kind in cls.__annotations__.items() if kind == "bool"]
        verdict = cls(dict.fromkeys([*checks, *asked]), 0.5, asked)
        verdict.http_status = http_status
        setattr(verdict, _STATUS_CHECKS.get(http_status, "is_error_page"), True)
        return verdict

    @property
    def ok(self) -> bool:
        """True when no check fired."""
        return not any(getattr(self, attr) for attr in self.scores)

    @property
    def reason(self) -> str | None:
        """The check that fired with the highest score, e.g. ``"is_paywall"``,
        to answer "why skip this page?" in one word. None when :attr:`ok`."""
        fired = [attr for attr in self.scores if getattr(self, attr)]
        return max(fired, key=self.scores.__getitem__, default=None)

    def __repr__(self) -> str:
        fired = ", ".join(f"{attr}={self.scores[attr]}" for attr in self.scores if getattr(self, attr))
        return f"PageVerdict({fired})"


# Of 1,781 pages that answered 4xx or 5xx in the classifier's crawl, the model
# found none worth reading, so judge() skips them without asking it. The
# statuses that say why name their check; any other names an error page.
_STATUS_CHECKS = {401: "is_login_wall", 402: "is_paywall", 403: "is_blocked", 429: "is_rate_limited"}


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _generated(name: str) -> type:
    """The named class from ._methods, or an empty stub while
    scripts/generate_methods.py bootstraps (it imports this package before
    _methods.py exists; tool calls then rely on __getattr__)."""
    try:
        return getattr(importlib.import_module("._methods", __package__), name)
    except (ImportError, AttributeError):
        return type(name, (), {})


SessionMethods = _generated("SessionMethods")
ElementMethods = _generated("ElementMethods")

# Tools answering with a list of nodes, which `Session.call` returns as Elements.
_ELEMENT_TOOLS = {"findElement", "interactiveElements"}
# Element methods aim at the element itself: no other target, no navigation.
_ELEMENT_PARAMS = {"selector", "backendNodeId", "url", "timeout"}


@_documented
class Element(ElementMethods, dict):
    """A node :meth:`Session.find_element` or :meth:`Session.interactive_elements`
    found, which acts on itself.

    Still the dict the browser sent, so ``element["name"]`` reads its fields,
    with every action that takes a ``backend_node_id`` as a method aimed at
    this node:

    ```python
    found = page.find_element(role="button", name="Accept")
    if found:
        found[0].click()
    ```

    The element belongs to its page: once the page navigates away, its node
    is gone and the methods fail.
    """

    def __init__(self, fields: dict, session: Session):
        super().__init__(fields)
        self._session = session

    @property
    def backend_node_id(self) -> int:
        """The node's id, as :meth:`Session.click` and the others take it."""
        return self["backendNodeId"]

    def call(self, tool: str, **kwargs):
        """Invoke a browser tool on this node; see :meth:`Session.call`."""
        return self._session.call(tool, backendNodeId=self.backend_node_id, **kwargs)


@_documented
class Session(SessionMethods):
    """One isolated browsing context (own page, cookies, memory).

    Do not construct directly — use :meth:`Browser.new_session`.

    Browser actions are keyword-only methods, named in snake_case after the
    browser's own action names: the ``waitForSelector`` action is
    :meth:`wait_for_selector`, and its ``backendNodeId`` argument is
    ``backend_node_id``.

    Where a method accepts both ``selector`` and ``backend_node_id``, pass one
    of the two. ``selector`` is preferred for reproducibility and wins when
    both are given; ``backend_node_id`` takes the values returned by
    :meth:`tree`, :meth:`links` or :meth:`find_element`.

    :meth:`call` is the escape hatch that takes the action and argument names
    exactly as the browser declares them. A failed action raises
    :class:`ToolError`.
    """

    def __init__(self, browser: Browser, session_id: str):
        self._client = browser._client
        self._tools = browser._tools
        self._snake_map = browser._snake_map
        self._id = session_id
        self._closed = False
        # The status of the page the last navigation or action left us on.
        self._http_status: int | None = None

        self._client.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "lightpanda-python", "version": _version()},
            },
            session_id=self._id,
        )
        self._client.notify("notifications/initialized", session_id=self._id)

    @property
    def id(self) -> str:
        """The session id, as the browser knows it."""
        return self._id

    def call(self, tool: str, **kwargs):
        """Invoke a browser tool by name. The generated methods route here.

        Accepts the tool and argument names as the browser declares them
        (``waitForSelector``, ``backendNodeId``) as well as their snake_case
        forms. Returns parsed JSON for JSON-carrying tools, ``bytes`` for
        image results (``screenshot`` without ``path``), otherwise the result
        text. Raises :class:`ToolError` when the tool reports a failure.

        Args:
            tool: The tool name.
            **kwargs: The tool's arguments; ``None`` values are omitted.
        """
        if self._closed:
            raise ToolError(f"session {self._id} is closed")
        name = self._snake_map.get(tool, tool)
        if name not in self._tools:
            raise ToolError(f"unknown tool {tool!r}")
        # Params are sent under the schema's (camelCase) property names; the
        # generated methods take their snake_case forms, so map those back.
        properties = self._tools[name]["schema"].get("properties", {})
        snake_props = {_snake(prop): prop for prop in properties}
        kwargs = {snake_props.get(k, k): v for k, v in kwargs.items() if v is not None}
        # The server declares JSON-carrying params (e.g. extract's schema) as
        # strings; serialize dict/list values passed for any such param.
        for key, value in kwargs.items():
            if isinstance(value, (dict, list)) and properties.get(key, {}).get("type") == "string":
                kwargs[key] = json.dumps(value)

        result = self._client.request(
            "tools/call", {"name": name, "arguments": kwargs}, session_id=self._id
        )
        content = result.get("content") or []
        text = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
        if result.get("isError") and _error_code(result) not in _PAGE_ERRORS:
            raise ToolError(text or f"{name} failed")
        # Binary results (an inline screenshot) arrive as base64 image parts:
        # return the decoded bytes. Text results carrying JSON (extract, links,
        # tree, ...) are returned parsed, anything else as the raw string.
        images = [base64.b64decode(part["data"]) for part in content if part.get("type") == "image"]
        if images:
            return images[0] if len(images) == 1 else images
        # goto and the actions report where they left the page as fields too;
        # older binaries send only the sentence, which still falls through.
        page_state = result.get("structuredContent")
        if page_state is not None:
            self._http_status = page_state.get("httpStatus")
            return PageResult(text, page_state)
        try:
            parsed = json.loads(text)
        except ValueError:
            return text
        if name in _ELEMENT_TOOLS and isinstance(parsed, list):
            return [Element(node, self) for node in parsed]
        return parsed

    def judge(self, *, questions: dict | None = None, threshold: float = 0.5) -> PageVerdict:
        """Judge whether the page is worth reading: blocked, a login wall, a
        paywall, an error page and the rest of the ``classify`` presets, in a
        single call.

        Your own questions can ride along in that call instead of a second
        :meth:`classify`, which costs a whole round trip to the model; their
        answers land in :attr:`PageVerdict.answers`:

        ```python
        verdict = page.judge(questions={"has_price": "Does the page show a price?"})
        if verdict.ok:
            print(verdict.answers["has_price"])   # 0.99
        ```

        A page that answered 4xx or 5xx is not worth reading whatever it says,
        so its verdict comes from the status and the model is not asked; see
        :attr:`PageVerdict.http_status`.

        Args:
            questions: Questions in the object form :meth:`classify` takes.
            threshold: The probability at which a check counts as true.
        """
        if self._http_status is not None and self._http_status >= 400:
            return PageVerdict._from_status(self._http_status, asked=questions or ())
        if not questions:
            # An empty questions object asks the browser for every preset.
            return PageVerdict(self.call("classify", questions={}), threshold)
        answers = self.call("classify", questions=questions, presets=True)
        return PageVerdict(answers, threshold, asked=questions)

    def _resolve(self, attr: str) -> str | None:
        """The tool name behind a snake_case public attribute, if any."""
        name = self._snake_map.get(attr)
        return name if name is not None and name not in _SESSION_TOOLS else None

    def __getattr__(self, attr: str):
        if self.__dict__.get("_tools") and (name := self._resolve(attr)):
            return functools.partial(self.call, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {attr!r}")

    def close(self) -> None:
        """Release the session's page. Idempotent; calls made after this
        raise :class:`ToolError`. Closing the browser closes every session."""
        if not self._closed:
            self._closed = True
            self._client.delete_session(self._id)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()



class Browser:
    """A lightpanda browser process. Spawns the bundled binary on first use.

    Not fork-inheritable: after ``os.fork()``/``multiprocessing``, create a
    fresh Browser in the child.
    """

    def __init__(
        self,
        binary: str | os.PathLike | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 300.0,
        verbose: bool = False,
        args: Sequence[str] = (),
    ):
        """Spawn the browser process and fetch its tool list.

        Args:
            binary: Path to a lightpanda binary. When omitted, resolved from
                the ``LIGHTPANDA_BIN`` environment variable, then the binary
                bundled in the package, then ``PATH``.
            env: Extra environment variables for the spawned process.
            timeout: Seconds to wait for a response to any request before
                raising :class:`ProtocolError`.
            verbose: Let the browser's own logging through to stderr.
            args: Extra CLI flags for the spawned browser process, e.g.
                ``["--obey-robots"]`` to enforce ``robots.txt``,
                ``["--http-cache-dir", path]`` or cookie flags.
        """
        self._client = Client(binary=binary, env=env, timeout=timeout, verbose=verbose, args=args)
        self._seq = itertools.count(1)
        listed = self._client.request("tools/list")
        self._tools = {
            tool["name"]: {
                "description": tool.get("description", ""),
                "schema": tool.get("inputSchema") or {},
                "output_schema": tool.get("outputSchema"),
            }
            for tool in listed.get("tools", [])
        }
        self._snake_map = {_snake(name): name for name in self._tools}

    @property
    def tools(self) -> dict[str, dict]:
        """Tool name → {description, schema, output_schema}, as reported by
        the browser. ``output_schema`` is None for tools that declare none."""
        return self._tools

    def new_session(self) -> Session:
        """Open a new isolated browsing context: its own page, cookies and
        memory. Close it with :meth:`Session.close` or a ``with`` block."""
        # itertools.count is atomic, so concurrent callers (the async facade's
        # worker threads) can't mint duplicate session ids.
        return Session(self, f"py{next(self._seq)}")

    def close(self) -> None:
        """Stop the browser process, closing every session with it."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_script(
    script: str | os.PathLike,
    env: dict[str, str] | None = None,
    binary: str | os.PathLike | None = None,
    timeout: float | None = None,
    args: Sequence[str] = (),
) -> str:
    """Replay a saved lightpanda script (no LLM) and return its stdout.

    ``env`` entries (e.g. ``LP_*`` placeholder values) are added to the
    child's environment. ``args`` are extra CLI flags for the browser, e.g.
    ``["--obey-robots"]`` to enforce ``robots.txt``. Raises
    :class:`ScriptError` on a non-zero exit.
    """
    path = Path(script)
    proc = subprocess.run(
        [str(find_binary(binary)), "run", *args, str(path)],
        env=os.environ | (env or {}),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no output"
        raise ScriptError(
            f"{path.name} failed (exit {proc.returncode}): {detail}",
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    return proc.stdout


@functools.cache
def _version() -> str:
    try:
        return version("lightpanda")
    except PackageNotFoundError:
        return "0.0.0.dev0"


__all__ = ["Browser", "Session", "run_script"]
