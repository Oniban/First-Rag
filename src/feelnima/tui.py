"""Textual TUI: `uv run feelnima` with no arguments."""
import os
import time

from rich.markdown import Markdown, Paragraph
from rich.segment import Segment
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.theme import Theme
from textual.widgets import ContentSwitcher, DataTable, Footer, Input, LoadingIndicator, Select, Static
from textual.worker import get_current_worker

from .engine import ENHANCERS, MODES, RERANK_POOL, RERANKERS, STYLES, Engine, Result

# muted palette; each colour means one thing everywhere
ACCENT, BM25_COLOR, SEM_COLOR, MUTED, ERROR = "#8fa9c4", "#c4a7a0", "#9cb8a6", "#7c7c7c", "#d08770"

GRAPHITE = Theme(
    name="graphite", primary=ACCENT, secondary=SEM_COLOR, accent=BM25_COLOR,
    foreground="#d6d3cd", background="#141414", surface="#1a1a1a", panel="#212121",
    success=SEM_COLOR, warning="#d8b56a", error=ERROR, dark=True,
)

LIMIT = 10
LABELS = {
    "weighted": "Hybrid · weighted", "rrf": "Hybrid · RRF", "bm25": "BM25", "semantic": "Semantic",
    "cross_encoder": "Cross-encoder", "individual": "LLM · per movie", "batch": "LLM · batch",
    "spell": "LLM · fix spelling", "rewrite": "LLM · rewrite", "expand": "LLM · expand",
    "rag": "Recommend", "summarize": "Summary", "citation": "With citations", "question": "Chatty Q&A",
    "off": "Off",
}
OPTIONS = {  # select id -> (label, choices)
    "mode": ("Retrieval", MODES),
    "enhance": ("Query rewrite", ("off", *ENHANCERS)),
    "rerank": ("Rerank", ("off", *RERANKERS)),
    "style": ("Answer", ("off", *STYLES)),
}
COMPARE = (("bm25", "BM25", BM25_COLOR), ("semantic", "Semantic", SEM_COLOR), ("weighted", "Hybrid", ACCENT))
BLOCKS = " ▏▎▍▌▋▊▉"


def short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def score_bar(score: float, lo: float, hi: float, width: int = 12) -> Text:
    # scaled across the visible results (with a floor) so close hybrid scores still differ visibly
    frac = 0.15 + 0.85 * (score - lo) / (hi - lo) if hi > lo else 1.0
    cells = max(0.0, min(1.0, frac)) * width
    full, part = int(cells), int((cells - int(cells)) * 8)
    bar = "█" * full + (BLOCKS[part] if part and full < width else "")
    return Text.assemble((bar.ljust(width), ACCENT), (f" {score:.3f}", "dim"))


def rank(r: int | None, color: str) -> Text:
    return Text(f"#{r}", style=color) if r else Text("–", style="dim")


def fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


class _AnswerParagraph(Paragraph):
    def __rich_console__(self, console, options):
        self.text.highlight_regex(r"\[\d+(?:\s*,\s*\d+)*\]", style=f"bold {ACCENT}")
        yield from super().__rich_console__(console, options)


class _AnswerMarkdown(Markdown):
    elements = {**Markdown.elements, "paragraph_open": _AnswerParagraph}

    def __rich_console__(self, console, options):
        segments = iter(super().__rich_console__(console, options))
        # Rich emits a leading blank line when a document starts with a list
        first = next(segments, None)
        if first is not None and first != Segment.line():
            yield first
        yield from segments


def render_answer(text: str) -> Markdown:
    return _AnswerMarkdown(text)


class Splash(Screen):
    def __init__(self):
        super().__init__()
        self.steps: list[str] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="splash"):
            yield Static("feelnima", id="logo")
            yield Static("hybrid retrieval-augmented movie search", id="tagline")
            yield LoadingIndicator()
            yield Static("", id="steps")

    def add_step(self, step: str) -> None:
        self.steps.append(step)
        lines = [Text(f"{s}  done", style=MUTED) for s in self.steps[:-1]]
        lines.append(Text(f"{self.steps[-1]}...", style="bold"))
        self.query_one("#steps", Static).update(Text("\n").join(lines))


class FeelnimaApp(App):
    CSS_PATH = "tui.tcss"
    TITLE = "Feelnima"
    BINDINGS = [
        Binding("slash", "focus_search", "Search"),
        Binding("m", "cycle('mode')", "Retrieval"),
        Binding("e", "cycle('enhance')", "Rewrite"),
        Binding("r", "cycle('rerank')", "Rerank"),
        Binding("a", "cycle('style')", "Answer"),
        Binding("c", "toggle_compare", "Compare"),
        Binding("y", "copy_title", "Copy title"),
        Binding("q", "quit", "Quit"),
        Binding("escape", "focus_results", show=False),
        *(Binding(str(n), f"jump({n})", show=False) for n in range(1, 10)),
    ]

    def __init__(self):
        super().__init__()
        self.engine: Engine | None = None
        self.results: list[Result] = []
        self.last_query = ""
        self.compare_query = None  # query the compare view was last filled for
        self.splash = Splash()

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(Text.assemble(("feelnima", f"bold {ACCENT}"), ("  hybrid RAG movie search", MUTED)), id="brand")
            yield Static("loading…", id="sysinfo")
        yield Input(placeholder="Describe a movie, even vaguely… e.g. a boy and a man hide in a shed from flying "
                                "metal balls with blades", id="query")
        yield Static("", id="searched-as")
        with Horizontal(id="controls"):
            for key, (label, choices) in OPTIONS.items():
                with Vertical(classes="control"):
                    yield Static(label, classes="control-label")
                    yield Select([(LABELS[c], c) for c in choices], value=self._default(key), allow_blank=False,
                                 compact=True, id=key)
        with ContentSwitcher(initial="search-view", id="views"):
            with Horizontal(id="search-view"):
                yield DataTable(id="results", cursor_type="row", zebra_stripes=True)
            with Horizontal(id="compare-view"):
                for key, _, _ in COMPARE:
                    yield DataTable(id=f"cmp-{key}", cursor_type="none", zebra_stripes=True, classes="cmp")
        with VerticalScroll(id="answer-scroll"):
            yield Static(Text("Answers stream here when Answer is on (needs GEMINI_API_KEY).", style="dim"), id="answer")
        yield Static("", id="status")
        yield Footer()

    @staticmethod
    def _default(key: str) -> str:
        if key == "style":
            from dotenv import load_dotenv

            load_dotenv()
            return "rag" if os.environ.get("GEMINI_API_KEY") else "off"
        return OPTIONS[key][1][0]

    def on_mount(self) -> None:
        self.register_theme(GRAPHITE)
        self.theme = "graphite"
        table = self.query_one("#results", DataTable)
        table.add_columns("#", "Title", "Score", "BM25", "Sem")
        self.query_one("#search-view").border_title = "Results"
        self.query_one("#answer-scroll").border_title = "LLM's Response"
        for key, title, color in COMPARE:
            cmp = self.query_one(f"#cmp-{key}", DataTable)
            cmp.add_columns("#", "Title", "Score")
            cmp.border_title = f"[{color}]{title}[/]"
        self.query_one("#answer-scroll").display = self.query_one("#style", Select).value != "off"
        self.push_screen(self.splash)
        self.load_engine()

    # --- engine lifecycle ---

    @work(thread=True, exclusive=True, group="load")
    def load_engine(self) -> None:
        from .semantic import pick_device

        engine = Engine(progress=lambda step: self.call_from_thread(self.splash.add_step, step))
        self.call_from_thread(self._engine_ready, engine, pick_device())

    def _engine_ready(self, engine: Engine, device: str) -> None:
        self.engine = engine
        self.pop_screen()
        self.query_one("#sysinfo", Static).update(
            Text(f"{device} · {len(engine.movies):,} movies · {engine.semantic.num_chunks:,} chunks", style="dim"))
        self._set_status("ready", {})
        self.query_one("#status", Static).update(Text.assemble(
            ("ready", "bold"), ("   type a description and press Enter, Esc for shortcuts", MUTED)))
        self.query_one("#query", Input).focus()

    # --- searching ---

    @on(Input.Submitted, "#query")
    def _submitted(self) -> None:
        self.run_search()

    @on(Select.Changed)
    def _option_changed(self, event: Select.Changed) -> None:
        if event.select.id == "style":
            self.query_one("#answer-scroll").display = event.value != "off"
        if self.engine and self.last_query:
            self.run_search()

    def run_search(self) -> None:
        query = self.query_one("#query", Input).value.strip()
        if not query or self.engine is None:
            return
        opts = {k: self.query_one(f"#{k}", Select).value for k in OPTIONS}
        opts = {k: None if v == "off" else v for k, v in opts.items()}
        self.last_query = query
        self.query_one("#search-view").loading = True
        compare = self.query_one("#views", ContentSwitcher).current == "compare-view"
        self._search(query, opts, compare)

    @work(thread=True, exclusive=True, group="search")
    def _search(self, query: str, opts: dict, compare: bool) -> None:
        worker, e, timings = get_current_worker(), self.engine, {}

        def stage(name, fn):
            self.call_from_thread(self._set_status, f"{name}…", timings)
            t = time.perf_counter()
            out = fn()
            timings[name] = (time.perf_counter() - t) * 1000
            return out

        try:
            searched = stage("rewrite", lambda: e.enhance(query, opts["enhance"])) if opts["enhance"] else query
            cols = None
            if compare and not opts["rerank"] and opts["mode"] in ("bm25", "semantic", "weighted"):
                cols = stage("retrieve", lambda: e.retrieve_compare(searched, LIMIT))
                results = cols[opts["mode"]]
            elif opts["rerank"]:
                pool = stage("retrieve", lambda: e.retrieve(searched, opts["mode"], LIMIT * RERANK_POOL))
                results = stage("rerank", lambda: e.rerank(searched, pool, opts["rerank"], LIMIT))
            else:
                results = stage("retrieve", lambda: e.retrieve(searched, opts["mode"], LIMIT))
            if worker.is_cancelled:
                return
            self.call_from_thread(self._show_results, query, searched, results, bool(opts["style"]))
            if compare:
                if cols is None:
                    cols = e.retrieve_compare(searched, LIMIT)
                self.call_from_thread(self._show_compare, query, cols)
            if opts["style"] and results:
                self.call_from_thread(self._set_status, "generating…", timings)
                t, text = time.perf_counter(), ""
                for chunk in e.answer(query, results, opts["style"]):
                    if worker.is_cancelled:
                        return
                    text += chunk
                    self.call_from_thread(self._show_answer, text)
                timings["answer"] = (time.perf_counter() - t) * 1000
            self.call_from_thread(self._set_status, "done", timings)
        except Exception as err:  # LLM / network failures must not take the UI down
            self.call_from_thread(self._fail, err)

    # --- rendering (main thread) ---

    def _show_results(self, query: str, searched: str, results: list[Result], answering: bool) -> None:
        self.results = results
        search_view = self.query_one("#search-view")
        search_view.loading = False
        table = self.query_one("#results", DataTable)
        table.clear()
        lo, hi = min((r.score for r in results), default=0.0), max((r.score for r in results), default=0.0)
        for i, r in enumerate(results, 1):
            table.add_row(Text(str(i), style="dim"), Text(short(r.title, 56), style="bold"), score_bar(r.score, lo, hi),
                          rank(r.bm25_rank, BM25_COLOR), rank(r.sem_rank, SEM_COLOR), key=str(r.doc["id"]))
        search_view.border_subtitle = f"{len(results)} shown" if results else "no matches"
        self.query_one("#searched-as", Static).update(
            Text.assemble(("  searched as ", "dim"), (searched, f"italic {ACCENT}")) if searched != query else "")
        self.query_one("#answer", Static).update(Text("Generating…" if answering else "", style="dim"))
        if results:
            table.move_cursor(row=0)

    def _show_compare(self, query: str, cols: dict[str, list[Result]]) -> None:
        self.compare_query = query
        ids = [{r.doc["id"] for r in rs} for rs in cols.values()]
        in_all = set.intersection(*ids) if ids else set()
        for key, rs in cols.items():
            table = self.query_one(f"#cmp-{key}", DataTable)
            table.clear()
            lo, hi = min((r.score for r in rs), default=0.0), max((r.score for r in rs), default=0.0)
            for i, r in enumerate(rs, 1):
                style = f"bold {ACCENT}" if r.doc["id"] in in_all else ""
                table.add_row(Text(str(i), style="dim"), Text(short(r.title, 24), style=style),
                              score_bar(r.score, lo, hi, 6))
            table.border_subtitle = "highlighted = found by all three"

    def _show_answer(self, text: str) -> None:
        self.query_one("#answer", Static).update(render_answer(text))

    def _set_status(self, stage: str, timings: dict[str, float]) -> None:
        color = ERROR if stage == "error" else ACCENT if stage.endswith("…") else None
        parts = [Text(stage, style=f"bold {color}" if color else "bold")]
        parts += [Text.assemble((f"{k} ", "dim"), fmt_ms(v)) for k, v in timings.items()]
        self.query_one("#status", Static).update(Text("   ").join(parts))

    def _fail(self, err: Exception) -> None:
        self.query_one("#search-view").loading = False
        self._set_status("error", {})
        self.query_one("#answer", Static).update(Text(f"Error: {err}", style=ERROR))
        self.notify(str(err), title="Search failed", severity="error", timeout=8)

    # --- actions ---

    def action_focus_search(self) -> None:
        self.query_one("#query", Input).focus()

    def action_focus_results(self) -> None:
        self.query_one("#results", DataTable).focus()

    def action_cycle(self, key: str) -> None:
        select, choices = self.query_one(f"#{key}", Select), OPTIONS[key][1]
        select.value = choices[(choices.index(select.value) + 1) % len(choices)]

    def action_toggle_compare(self) -> None:
        views = self.query_one("#views", ContentSwitcher)
        views.current = "search-view" if views.current == "compare-view" else "compare-view"
        if views.current == "compare-view" and self.last_query and self.compare_query != self.last_query:
            self.run_search()

    def action_jump(self, n: int) -> None:
        if n <= len(self.results):
            table = self.query_one("#results", DataTable)
            table.move_cursor(row=n - 1)
            table.focus()

    def action_copy_title(self) -> None:
        table = self.query_one("#results", DataTable)
        if self.results:
            title = self.results[table.cursor_row].title
            self.copy_to_clipboard(title)
            self.notify(f"Copied “{title}”")


def run_tui() -> None:
    for var, val in (("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("TQDM_DISABLE", "1"),
                     ("TRANSFORMERS_VERBOSITY", "error"), ("TOKENIZERS_PARALLELISM", "false")):
        os.environ.setdefault(var, val)  # keep download/progress chatter from drawing over the UI
    FeelnimaApp().run()
