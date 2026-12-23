# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path

from nicegui import app, ui

from . import configs, results, runner
from .pipeline import PHASES, RUNNING, PipelineTracker, is_text, label, log_line

ASSETS = Path(__file__).resolve().parent / "assets"
STYLE = Path(__file__).resolve().parent / "style.css"
FADE = 0.3
STEP_DELAY = 0.5
LOG_DELAY = 0.1
SCROLL_START = 0.15
SCROLL_TIME = 0.6
LOG_OPEN_DELAY = 0.2
HOLD = 0.5
SCROLL = r"""
setTimeout(() => {
    const el = getHtmlElement(__ID__);
    const main = el.parentElement;
    const header = document.querySelector('.sg-header').offsetHeight;
    const target = () => el.getBoundingClientRect().top + window.scrollY - header - 12;
    const fit = () => {
        main.style.paddingBottom = '12px';
        const room = document.documentElement.scrollHeight - window.innerHeight;
        const top = target();
        if (top > room) main.style.paddingBottom = (12 + top - room) + 'px';
    };
    fit();
    const from = window.scrollY;
    const to = target();
    const ms = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : __MS__;
    if (!ms) {
        window.scrollTo(0, to);
        return;
    }
    const t0 = performance.now();
    const step = (now) => {
        const p = Math.min(1, (now - t0) / ms);
        const e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
        window.scrollTo(0, from + (to - from) * e);
        if (p < 1) requestAnimationFrame(step);
        else fit();
    };
    requestAnimationFrame(step);
}, __DELAY__);
"""
SCROLL_END = r"""
const main = getHtmlElement(__ID__).parentElement;
const base = 12;
const bottom = () => {
    const pad = parseFloat(getComputedStyle(main).paddingBottom) || 0;
    return document.documentElement.scrollHeight - pad + base - window.innerHeight;
};
const from = window.scrollY;
const ms = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : __MS__;
const finish = () => {
    const to = Math.max(from, bottom());
    main.style.paddingBottom = base + 'px';
    window.scrollTo(0, to);
};
if (!ms) {
    finish();
} else {
    const t0 = performance.now();
    const step = (now) => {
        const p = Math.min(1, (now - t0) / ms);
        const e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
        const to = Math.max(from, bottom());
        window.scrollTo(0, from + (to - from) * e);
        if (p < 1) requestAnimationFrame(step);
        else finish();
    };
    requestAnimationFrame(step);
}
"""
INDENT = """(e) => {
    if (e.shiftKey || e.target.readOnly) return;
    e.preventDefault();
    const t = e.target;
    if (!document.execCommand('insertText', false, '  ')) {
        t.setRangeText('  ', t.selectionStart, t.selectionEnd, 'end');
        t.dispatchEvent(new Event('input', {bubbles: true}));
    }
}"""
EDITOR = r"""
const wrap = getHtmlElement(__ID__);
if (!wrap._sgEditor) {
    const ta = wrap.querySelector('textarea');
    const gutter = document.createElement('div');
    const lines = document.createElement('div');
    const overlay = document.createElement('div');
    const code = document.createElement('div');
    gutter.className = 'sg-gutter';
    overlay.className = 'sg-highlight';
    gutter.append(lines);
    overlay.append(code);
    wrap.append(gutter, overlay);
    const token = /("(?:[^"\\\n]|\\.)*")(\s*:)?|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b/g;
    const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    const paint = (text) => {
        let html = '';
        let last = 0;
        for (const m of text.matchAll(token)) {
            let kind = 'num';
            if (m[1]) kind = m[2] ? 'key' : 'str';
            else if (m[0] === 'true' || m[0] === 'false') kind = 'bool';
            else if (/^[a-z]/.test(m[0])) kind = 'kw';
            else if (/[.eE]/.test(m[0])) kind = 'flt';
            const body = m[1] ? m[1] : m[0];
            html += escape(text.slice(last, m.index));
            html += `<span class="sg-${kind}">${escape(body)}</span>`;
            if (m[2]) html += escape(m[2]);
            last = m.index + m[0].length;
        }
        return html + escape(text.slice(last)) + '\n';
    };
    let count = 0;
    let shown = null;
    const render = () => {
        const value = ta.value;
        if (value !== shown) {
            shown = value;
            code.innerHTML = paint(value);
        }
        const n = value.split('\n').length;
        if (n !== count) {
            count = n;
            lines.textContent = Array.from({length: n}, (_, i) => i + 1).join('\n');
        }
        lines.style.transform = `translateY(${-ta.scrollTop}px)`;
        code.style.transform = `translate(${-ta.scrollLeft}px, ${-ta.scrollTop}px)`;
    };
    const descriptor = Object.getOwnPropertyDescriptor(
        HTMLTextAreaElement.prototype, 'value'
    );
    Object.defineProperty(ta, 'value', {
        configurable: true,
        get() { return descriptor.get.call(this); },
        set(v) { descriptor.set.call(this, v); render(); },
    });
    ta.addEventListener('input', render);
    ta.addEventListener('scroll', render);
    render();
    wrap._sgEditor = true;
}
"""
FOLLOW = r"""
const c = getElement(__ID__);
c._sgActive = __ACTIVE__;
if (!c._sgFollow) {
    const t = c.$refs.qRef.getScrollTarget();
    const content = t.querySelector('.q-scrollarea__content');
    const reduce = matchMedia('(prefers-reduced-motion: reduce)');
    let frame = 0;
    const down = () => {
        if (frame) return;
        frame = requestAnimationFrame(() => {
            frame = 0;
            if (!c._sgActive) return;
            c.shouldScroll = true;
            t.scrollTo({
                top: t.scrollHeight,
                behavior: reduce.matches ? 'auto' : 'smooth',
            });
        });
    };
    new MutationObserver(down).observe(content, {
        childList: true,
        subtree: true,
        characterData: true,
    });
    c._sgFollow = true;
}
"""
CALM = r"""
document.activeElement.blur();
const wrap = document.querySelector('.sg-status-wrap');
wrap.classList.add('sg-calm');
setTimeout(() => {
    const leave = (e) => {
        if (wrap.contains(e.target)) return;
        wrap.classList.remove('sg-calm');
        removeEventListener('mousemove', leave);
    };
    addEventListener('mousemove', leave);
}, 400);
"""
SELECT_ALL = """(e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'a') {
        e.preventDefault();
        const range = document.createRange();
        range.selectNodeContents(e.currentTarget.querySelector('.q-scrollarea__content'));
        const selection = getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
    }
}"""
RELOAD = """() => {
    history.scrollRestoration = 'manual';
    window.scrollTo({top: 0, behavior: 'instant'});
    location.reload();
}"""
GUARD = r"""
window.sgRunning = false;
window.socket.on('disconnect', () => {
    setTimeout(() => {
        if (!window.sgRunning || window.socket.connected) return;
        window.sgRunning = false;
        const wrap = document.querySelector('.sg-status-wrap');
        wrap.className = 'sg-status-wrap sg-mode-done';
        wrap.querySelector('.sg-status-text').textContent = 'Failed';
        wrap.querySelector('.sg-dot').className = 'sg-dot sg-dot-error';
        document.querySelector('.sg-log').classList.remove('sg-locked');
        const step = document.querySelector('.sg-step.sg-running');
        if (step) step.className = 'sg-step sg-error';
        const content = document.querySelector('.sg-log .q-scrollarea__content');
        const heading = document.createElement('div');
        heading.className = 'sg-log-heading';
        heading.textContent = 'Run failed: connection lost.';
        const end = document.createElement('div');
        end.className = 'sg-end';
        content.append(heading, end);
    }, 3000);
});
addEventListener('beforeunload', (e) => {
    if (window.sgRunning) {
        e.preventDefault();
        e.returnValue = '';
    }
});
addEventListener('keydown', (e) => {
    if (!window.sgRunning) return;
    const key = e.key.toLowerCase();
    if (e.key === 'F5' || ((e.metaKey || e.ctrlKey) && key === 'r')) {
        e.preventDefault();
        emitEvent('sg_reload');
    }
});
"""

app.add_static_files("/assets", ASSETS)
app.on_shutdown(runner.stop_all)


@ui.page("/")
def index():
    """
    Build the single-page SAGE interface for one connected client.

    Applies the theme, then lays out the header, config card, pipeline card, results card and
    footer. It defines the per-page closures (log, run, save, stop...) and starts the guard scripts.
    """
    ui.colors(
        primary="#d9d9d9",
        secondary="#8c8c8c",
        accent="#8c8c8c",
        dark="#161616",
        dark_page="#0f0f0f",
        positive="#8fb89a",
        negative="#c98a8a",
        warning="#d6b36a",
        info="#8c8c8c",
    )
    ui.add_css(STYLE)
    client = ui.context.client
    demo = configs.settings["demo"]

    tracker = PipelineTracker()
    state = {"run": None, "mode": "idle"}
    boxes = {}

    with (
        ui.header(fixed=True, elevated=False).classes("sg-header"),
        ui.element("div").classes("sg-header-inner"),
    ):
        with ui.element("div").classes("sg-brand"):
            ui.element("img").props('src="/assets/logo.svg" alt="SAGE"').classes(
                "sg-logo"
            )
            ui.label("SAGE").classes("sg-title-text")
        ui.space()
        with ui.element("div").classes("sg-status-wrap sg-mode-idle") as status_wrap:
            with ui.element("div").classes("sg-status"):
                status_label = ui.label("Idle").classes("sg-status-text")
                status_dot = ui.element("div").classes("sg-dot sg-dot-idle")
            ui.button("Stop", icon="stop", color=None, on_click=lambda: stop()).props(
                "no-caps unelevated"
            ).classes("sg-btn sg-action sg-stop")
            ui.button("Restart", icon="restart_alt", color=None).props(
                "no-caps unelevated"
            ).classes("sg-btn sg-action sg-restart").on("click", js_handler=RELOAD)

    def guard_box():
        """
        Create a container that reminds the user to restart while a run is active.

        Returns a div with the guard class whose click on itself calls remind_restart.
        """
        return (
            ui.element("div")
            .classes("sg-guard")
            .on("click.self", lambda: remind_restart())
        )

    with ui.element("div").classes("sg-main"):
        with ui.element("div").classes("sg-card"):
            ui.label("Config").classes("sg-section-title")
            with ui.element("div").classes("sg-config-bar"):
                with guard_box().classes("sg-guard-grow"):
                    select = (
                        ui.select(
                            [configs.DEMO_CONFIG.name]
                            if demo
                            else configs.list_configs(),
                            label="Select config",
                            value=configs.DEMO_CONFIG.name if demo else None,
                            on_change=None if demo else lambda e: pick(e.value),
                        )
                        .props(
                            "outlined dense options-dense"
                            " transition-show=fade transition-hide=fade transition-duration=300"
                        )
                        .classes("sg-select")
                    )
                with guard_box():
                    save_button = (
                        ui.button(
                            "Save", icon="save", color=None, on_click=lambda: save()
                        )
                        .props("no-caps unelevated")
                        .classes("sg-btn")
                    )
            with ui.element("div").classes("sg-editor-wrap") as editor_wrap:
                editor = (
                    ui.textarea(
                        placeholder="Write or paste a config JSON",
                        validation=configs.json_error,
                    )
                    .props("outlined spellcheck=false debounce=300 hide-bottom-space")
                    .classes("sg-select sg-editor")
                )
            editor.on("keydown.tab", js_handler=INDENT)
            if demo:
                editor.set_value(configs.read_demo_config())
                select.disable()
                save_button.disable()
            with guard_box().classes("sg-run-wrap"):
                run_button = (
                    ui.button(
                        "Run", icon="play_arrow", color=None, on_click=lambda: run()
                    )
                    .props("no-caps unelevated")
                    .classes("sg-btn sg-run")
                )

        with ui.element("div").classes("sg-card") as pipeline_card:
            ui.label("Pipeline").classes("sg-section-title")
            with ui.element("div").classes("sg-pipe"):
                for phase, stages in PHASES.items():
                    ui.label(phase).classes("sg-phase")
                    with ui.element("div").classes("sg-flow"):
                        for position, stage in enumerate(stages):
                            if position:
                                ui.element("div").classes("sg-line")
                            boxes[(phase, stage)] = ui.element("div").classes("sg-step")
                            with boxes[(phase, stage)]:
                                ui.label(label(stage))
            log = (
                ui.log(max_lines=5000)
                .classes("sg-log sg-hidden")
                .props("tabindex=0")
                .on("keydown", js_handler=SELECT_ALL)
            )

        with ui.element("div").classes("sg-card") as results_card:
            ui.label("Results").classes("sg-section-title")
            results_box = (
                ui.element("div")
                .classes("sg-results")
                .style(f"--sg-expand: {SCROLL_TIME}s")
            )

    ui.html(
        '&copy; <a href="https://antoniopelusi.github.io" target="_blank" '
        'rel="noopener noreferrer">Antonio Pelusi</a>',
        sanitize=False,
    ).classes("sg-footer")

    def show_message(text):
        """
        Show a plain muted message in the results card.

        Removes the grow class from the results box, clears it and adds a single muted label.
        """
        results_box.classes(remove="sg-grow")
        results_box.clear()
        with results_box:
            ui.label(text).classes("sg-muted")

    def show_results(ratings, details):
        """
        Render the run results in the results card.

        Clears the box and draws one tile per rating, colored by results.rating_color, followed
        by a list of detail rows. Values are formatted with results.fmt.
        """
        results_box.clear()
        results_box.classes("sg-grow")
        with results_box, ui.element("div").classes("sg-results-inner"):
            with ui.element("div").classes("sg-tiles"):
                for title, value in ratings:
                    with ui.element("div").classes("sg-tile"):
                        ui.label(title).classes("sg-tile-title")
                        tile = ui.label(results.fmt(value)).classes("sg-tile-value")
                        color = results.rating_color(value)
                        if color:
                            tile.style(f"color: {color}")
            with ui.element("div").classes("sg-details"):
                for title, value in details:
                    with ui.element("div").classes("sg-detail"):
                        ui.label(title)
                        ui.label(results.fmt(value))

    def scroll_to(card, delay=0.0):
        """
        Smoothly scroll the page to a card after an optional delay.

        Fills the __ID__, __MS__ and __DELAY__ placeholders of the SCROLL script and runs it in
        the browser.
        """
        ui.run_javascript(
            SCROLL.replace("__ID__", str(card.id))
            .replace("__MS__", str(int(SCROLL_TIME * 1000)))
            .replace("__DELAY__", str(int(delay * 1000)))
        )

    def scroll_to_end(card):
        """
        Smoothly scroll the page down to the end of a card.

        Fills the __ID__ and __MS__ placeholders of the SCROLL_END script and runs it in the
        browser.
        """
        ui.run_javascript(
            SCROLL_END.replace("__ID__", str(card.id)).replace(
                "__MS__", str(int(SCROLL_TIME * 1000))
            )
        )

    show_message("Results will appear here when the run completes.")
    ui.run_javascript(EDITOR.replace("__ID__", str(editor_wrap.id)))

    def follow_log(active):
        """
        Turn the auto-follow behavior of the log on or off.

        Toggles the locked class on the log element and runs the FOLLOW script with the
        __ACTIVE__ flag set accordingly.
        """
        if active:
            log.classes("sg-locked")
        else:
            log.classes(remove="sg-locked")
        ui.run_javascript(
            FOLLOW.replace("__ID__", str(log.id)).replace(
                "__ACTIVE__", "true" if active else "false"
            )
        )

    def set_status(text, kind):
        """
        Update the status text and dot shown in the header.

        Sets the label text and replaces the dot classes with the one for the given kind.
        """
        status_label.set_text(text)
        status_dot.classes(replace=f"sg-dot sg-dot-{kind}")

    def paint_all():
        """
        Repaint every pipeline step box with its current tracker status.

        Iterates over the tracker order and replaces each box classes with the matching status
        class.
        """
        for key in tracker.order:
            boxes[key].classes(replace=f"sg-step sg-{tracker.status[key]}")

    async def painter(queue):
        """
        Apply queued step status changes to the pipeline boxes forever.

        Reads (key, status) pairs from the queue, waits until STEP_DELAY has passed since the last
        step marked running, then repaints the box unless the client is gone. Runs until
        cancelled.
        """
        loop = asyncio.get_running_loop()
        last_start = None
        while True:
            key, status = await queue.get()
            if last_start is not None:
                await asyncio.sleep(max(0, last_start + STEP_DELAY - loop.time()))
            if not client.is_deleted:
                boxes[key].classes(replace=f"sg-step sg-{status}")
            if status == RUNNING:
                last_start = loop.time()
            queue.task_done()

    async def log_writer(queue):
        """
        Write queued process output into the log widget forever.

        Each item is (lines, partial). Lines are classified by log_line and rendered as rules,
        headings, phases or plain log lines, spaced by LOG_DELAY. The partial line is shown as a
        single live label that is replaced or removed as needed. Runs until cancelled.
        """
        loop = asyncio.get_running_loop()
        last_shown = None
        live = None
        banner = False
        while True:
            lines, partial = await queue.get()
            try:
                if client.is_deleted:
                    continue
                for line in lines:
                    kind, text, banner = log_line(line, banner)
                    if kind is None:
                        continue
                    if last_shown is not None:
                        await asyncio.sleep(
                            max(0, last_shown + LOG_DELAY - loop.time())
                        )
                    if live is not None:
                        with log:
                            log.remove(live)
                        live = None
                    if kind == "rule":
                        with log:
                            ui.element("div").classes("sg-end")
                    elif kind in ("heading", "phase"):
                        with log:
                            ui.label(text).classes(f"sg-log-{kind}")
                    else:
                        log.push(text)
                    last_shown = loop.time()
                if is_text(partial):
                    if live is None:
                        with log:
                            live = ui.label(partial).classes("sg-live")
                    else:
                        live.set_text(partial)
                elif live is not None:
                    with log:
                        log.remove(live)
                    live = None
            finally:
                queue.task_done()

    def stop_run():
        """
        Stop the active run, if any.

        Calls stop on the run stored in the page state when it is not None.
        """
        if state["run"] is not None:
            state["run"].stop()

    client.on_delete(stop_run)

    def guard(active):
        """
        Tell the browser whether a run is in progress.

        Sets the window.sgRunning flag to true or false through a JavaScript call.
        """
        ui.run_javascript(f"window.sgRunning = {'true' if active else 'false'};")

    async def confirm(text):
        """
        Ask the user to confirm an action in a modal dialog and return the choice as a bool.

        Blurs the active element, builds a dialog with the text and OK/Cancel buttons, and also
        accepts the Enter key as OK. It awaits the dialog, deletes it and returns True only for OK.
        """
        ui.run_javascript("document.activeElement.blur();")
        with (
            ui.dialog().props(
                "transition-show=fade transition-hide=fade transition-duration=300"
            ) as dialog,
            ui.element("div").classes("sg-card sg-dialog"),
        ):
            ui.label("Run in progress").classes("sg-section-title sg-warn")
            ui.label(text).classes("sg-muted")
            with ui.element("div").classes("sg-actions"):
                ui.button(
                    "OK",
                    icon="check",
                    color=None,
                    on_click=lambda: dialog.submit(True),
                ).props("no-caps unelevated").classes("sg-btn sg-btn-ok")
                ui.button(
                    "Cancel",
                    icon="close",
                    color=None,
                    on_click=lambda: dialog.submit(False),
                ).props("no-caps unelevated").classes("sg-btn sg-btn-cancel")
            ui.keyboard(
                lambda e: (
                    dialog.submit(True)
                    if dialog.value and e.key.enter and e.action.keydown
                    else None
                )
            )
        result = await dialog
        dialog.delete()
        return bool(result)

    def set_mode(mode):
        """
        Switch the page to a new mode.

        Stores the mode in the page state and replaces the header status wrapper classes with
        the one for that mode.
        """
        state["mode"] = mode
        status_wrap.classes(replace=f"sg-status-wrap sg-mode-{mode}")

    async def stop():
        """
        Handle the Stop button by stopping the active run after confirmation.

        Does nothing without a run. Otherwise asks for confirmation (calming the button on
        cancel), re-checks the run, then enters stopping mode, shows the status and calls stop_run.
        """
        if state["run"] is None:
            return
        if not await confirm(
            "The run will be stopped and cannot be resumed. Click OK to stop it."
        ):
            ui.run_javascript(CALM)
            return
        if state["run"] is None:
            return
        set_mode("stopping")
        set_status("Stopping", "running")
        stop_run()

    async def reload_page():
        """
        Reload the browser page, stopping any active run first.

        With a run in progress it asks for confirmation, returning on cancel and otherwise
        calling stop_run. It then clears the running flag and reloads the page via JavaScript.
        """
        if state["run"] is not None:
            if not await confirm(
                "Reloading the page will stop the run. Click OK to stop it and reload."
            ):
                return
            stop_run()
        ui.run_javascript("window.sgRunning = false; location.reload();")

    ui.on("sg_reload", lambda: reload_page())
    ui.run_javascript(GUARD)

    def refresh_options():
        """
        Refresh the config selector options.

        Reloads the list of available config files from configs.list_configs into the select.
        """
        select.set_options(configs.list_configs())

    def pick(name):
        """
        Load the selected config file into the editor.

        Ignores empty names, reads the file with configs.read_config and sets the editor value.
        On OSError or ValueError it shows a negative notification instead.
        """
        if not name:
            return
        try:
            editor.set_value(configs.read_config(name))
        except (OSError, ValueError):
            ui.notify("The selected file is not valid JSON.", type="negative")

    def current_config():
        """
        Return the (name, text) pair for the config currently in the editor.

        Checks that the text is valid JSON, then takes the name from configs.demo_name in demo
        mode, else from the selected file or one derived from the text. On failure it notifies
        the user and returns (None, None).
        """
        text = editor.value or ""
        try:
            json.loads(text)
            name = (
                configs.demo_name(text)
                if demo
                else select.value or configs.derive_name(text)
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            ui.notify(
                "The config is not valid JSON or is missing required fields.",
                type="negative",
            )
            return None, None
        return name, text

    async def save():
        """
        Save the editor content as a config file.

        Validates the config, asks for a target path through the native dialog or ask_file_name,
        and writes it with configs.save_config. It notifies on errors, or refreshes the options
        and notifies on success.
        """
        name, text = current_config()
        if name is None:
            return
        if configs.native_save_dialog_available():
            target = await configs.choose_save_path(name)
        else:
            target = await ask_file_name(name)
        if not target:
            return
        try:
            saved = configs.save_config(text, target)
        except ValueError:
            ui.notify(
                "Save the config inside configs/ with a valid file name.",
                type="negative",
            )
            return
        except OSError:
            ui.notify("The config could not be written to disk.", type="negative")
            return
        refresh_options()
        ui.notify(f"Saved {saved}", type="positive")

    async def ask_file_name(default):
        """
        Prompt for a file name in a dialog and return it.

        Shows an input prefilled with the default and Save/Cancel buttons. It awaits the dialog,
        deletes it and returns the typed name, or None when cancelled.
        """
        with (
            ui.dialog().props(
                "transition-show=fade transition-hide=fade transition-duration=300"
            ) as dialog,
            ui.element("div").classes("sg-card sg-dialog"),
        ):
            ui.label("Save config").classes("sg-section-title")
            name = (
                ui.input("File name", value=default)
                .props("outlined dense")
                .classes("sg-select")
            )
            with ui.element("div").classes("sg-actions"):
                ui.button(
                    "Save",
                    icon="save",
                    color=None,
                    on_click=lambda: dialog.submit(name.value),
                ).props("no-caps unelevated").classes("sg-btn")
                ui.button(
                    "Cancel",
                    icon="close",
                    color=None,
                    on_click=lambda: dialog.submit(None),
                ).props("no-caps unelevated").classes("sg-btn")
        result = await dialog
        dialog.delete()
        return result

    def remind_restart():
        """
        Notify the user that a restart is needed before starting a new run.

        Does nothing while the Run button is enabled. Otherwise shows a warning whose text
        depends on whether the run is still running or stopping, or has already finished.
        """
        if run_button.enabled:
            return
        ui.notify(
            "Stop the run, then restart to start a new one."
            if state["mode"] in ("running", "stopping")
            else "Restart to start a new run.",
            type="warning",
        )

    async def run():
        """
        Execute the pipeline from the editor config and show its progress and results.

        Validates the config, starts a runner.Run, locks the controls and streams output chunks
        to the log and step painters. When it ends it updates the status, then reads and shows
        the results, and always cleans up tasks, artifacts and page state.
        """
        if state["run"] is not None:
            return
        name, text = current_config()
        if name is None:
            return
        current = runner.Run(name, text)
        demo_artifacts = results.run_artifacts(name, text) if demo else []
        await asyncio.to_thread(runner.remove_artifacts, demo_artifacts)

        def lock(active):
            """
            Lock or unlock the controls during a run.

            Disables or enables the run button (plus save and select outside demo mode) and sets
            or removes the readonly property on the editor.
            """
            controls = [run_button] if demo else [run_button, save_button, select]
            for control in controls:
                control.disable() if active else control.enable()
            if active:
                editor.props("readonly")
            else:
                editor.props(remove="readonly")

        lock(True)
        tracker.reset()
        paint_all()
        log.clear()
        show_message("Results will appear here when the run completes.")
        scroll_to(pipeline_card, SCROLL_START)
        await asyncio.sleep(SCROLL_START + LOG_OPEN_DELAY)
        if client.is_deleted:
            return
        log.classes(remove="sg-hidden")
        follow_log(True)
        try:
            await current.start()
        except OSError:
            lock(False)
            log.classes("sg-hidden")
            follow_log(False)
            ui.notify("The pipeline could not be started.", type="negative")
            return
        state["run"] = current
        guard(True)
        set_status("Running", "running")
        set_mode("running")
        queue = asyncio.Queue()
        paint_task = asyncio.create_task(painter(queue))

        log_queue = asyncio.Queue()
        log_task = asyncio.create_task(log_writer(log_queue))

        def enqueue(keys):
            """
            Queue repaint jobs for the given pipeline steps.

            Puts a (key, current tracker status) pair on the painter queue for each key.
            """
            for key in keys:
                queue.put_nowait((key, tracker.status[key]))

        try:
            async for lines, partial in current.chunks():
                if client.is_deleted:
                    continue
                log_queue.put_nowait((lines, partial))
                for line in lines:
                    enqueue(tracker.feed(line))

            state["run"] = None
            guard(False)
            set_mode("finishing")
            enqueue(tracker.finish(current.returncode))
            await queue.join()
            await log_queue.join()
            if client.is_deleted:
                return
            done = asyncio.get_running_loop().time()
            ok = current.returncode == 0 and not current.stopped
            if current.stopped:
                set_status("Stopped", "error")
            else:
                set_status("Completed" if ok else "Failed", "done" if ok else "error")
            set_mode("done")
            with log:
                ui.element("div").classes("sg-end")
            await asyncio.sleep(LOG_DELAY)
            follow_log(False)
            if not ok:
                show_message(
                    "The run was stopped, so no results are available."
                    if current.stopped
                    else "The run failed, so no results are available."
                )
                return
            try:
                data = await asyncio.to_thread(results.read_results, name)
            except (OSError, ValueError, KeyError):
                show_message("The run completed, but its results could not be read.")
                return
            hold = done + FADE + HOLD - asyncio.get_running_loop().time()
            await asyncio.sleep(max(0, hold))
            if client.is_deleted:
                return
            show_results(*data)
            scroll_to_end(results_card)
        finally:
            paint_task.cancel()
            log_task.cancel()
            if not client.is_deleted:
                follow_log(False)
            runner.remove_artifacts(demo_artifacts)
            state["run"] = None
            if not client.is_deleted:
                guard(False)
                if state["mode"] != "done":
                    set_mode("done")


def main():
    """
    Launch the NiceGUI server for the SAGE app.

    Calls ui.run on 127.0.0.1:8080 with the dark theme, the SAGE title and logo favicon, no
    reload, and opens the browser.
    """
    ui.run(
        host="127.0.0.1",
        port=8080,
        title="SAGE",
        favicon=ASSETS / "logo.svg",
        dark=True,
        tailwind=False,
        binding_refresh_interval=None,
        reload=False,
        show=True,
    )
