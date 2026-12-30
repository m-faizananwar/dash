"""The whole interface, loaded without a screen."""

import os
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import pytest
from PySide6.QtQml import QQmlEngine, QQmlExpression
from PySide6.QtCore import QMetaObject, QObject, QPointF, QtMsgType, QUrl, qInstallMessageHandler
from PySide6.QtWidgets import QApplication

import dash_app
from dash_app.core import feedback, keys, paths
from dash_app.engine import providers
from dash_app.ui.shell import call

PAGES = ("session", "meetings", "practice", "history", "documents", "settings")
SECTIONS = ("general", "answers", "accounts", "listening", "overlay", "shortcuts", "privacy")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def spin(app, until, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def open_dash(app, settings, monkeypatch):
    """Starts the interface on its own settings; checks that nothing complained."""
    from dash_app.ui import shell as module

    monkeypatch.setenv("DASH_MODEL_HOST", "http://127.0.0.1:9")  # never download here
    said, shells = [], []

    def listen(kind, _where, text):
        said.append(text)
        if kind == QtMsgType.QtFatalMsg:  # Qt ends the program next, and pytest with it
            print(f"Qt gave up: {text}", file=sys.__stderr__, flush=True)

    before = qInstallMessageHandler(listen)

    def start(values=None):
        from dash_app.core.settings import Settings

        settings.update({"hotkey.double_tap": False, **(values or {})})
        original, module.Settings = module.Settings, lambda: settings
        try:
            shells.append(module.Shell(app))
        finally:
            module.Settings = original
        assert isinstance(settings, Settings)
        spin(app, lambda: False, 0.15)
        return shells[-1]

    yield start
    for one in shells:
        one._quitting()
        one.close()
    app.processEvents()
    qInstallMessageHandler(before)
    # Fonts, shaders and window masks do not exist here; mistakes in our own files do.
    assert [line for line in said if ".qml:" in line and "Shader" not in line] == []


def shown(shell, kind):
    return [item for item in shell.window.findChildren(QObject)
            if item.metaObject().className().startswith(kind)]


def test_first_start_opens_the_welcome(open_dash):
    dash = open_dash()
    assert dash.window.property("welcome") is True
    assert dash.settings.get("app.seen_edition") == ""


def test_finishing_the_welcome_skips_the_release_cards_for_new_people(open_dash, app):
    dash = open_dash({"app.welcome_step": 5})
    welcome = shown(dash, "Welcome")[0]
    QMetaObject.invokeMethod(welcome, "finish")
    assert spin(app, lambda: dash.settings.get("app.welcomed"))
    assert dash.settings.get("app.seen_edition") == dash.desk.property("edition")
    assert not shown(dash, "WhatsNew")


def test_returning_people_see_the_cards_once(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.reduce_motion": True})
    assert spin(app, lambda: bool(shown(dash, "WhatsNew")))
    QMetaObject.invokeMethod(shown(dash, "WhatsNew")[0], "finish")
    assert spin(app, lambda: dash.settings.get("app.seen_edition") == dash.desk.property("edition"))
    again = open_dash()
    assert not shown(again, "WhatsNew")


def test_every_page_and_settings_section_opens(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    for page in PAGES:
        dash.window.setProperty("page", page)
        assert spin(app, lambda p=page: bool(shown(dash, p.title())), 3), page
    for section in SECTIONS:
        dash.window.setProperty("section", section)
        spin(app, lambda: False, 0.08)


def test_a_wrong_key_is_explained_and_never_saved(open_dash, app):
    dash, results = open_dash(), []
    dash.keys.tested.connect(lambda name, good, detail: results.append((name, good, detail)))
    dash.keys.check("groq", "mock-bad-key")
    assert spin(app, lambda: results)
    assert results[0][:2] == ("groq", False) and results[0][2]["title"]
    assert keys.get("groq") == "" and dash.keys.ready is False


def test_a_good_key_is_saved_and_only_its_end_is_shown(open_dash, app):
    dash, results = open_dash(), []
    dash.keys.tested.connect(lambda name, good, detail: results.append(good))
    dash.keys.check("groq", " mock-good-key ")
    assert spin(app, lambda: results)
    assert results == [True] and keys.get("groq") == "mock-good-key"
    assert dash.keys.ready and "mock-good" not in str(dash.keys.hints)


def test_a_question_is_answered_and_kept(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: (dash.live.turn or {}).get("status") == "done")
    assert dash.live.count == 1 and dash.live.pieces
    assert spin(app, lambda: len(dash.past.items) > 0)


def test_a_screen_reader_can_read_the_page_and_the_answer(open_dash, app):
    from PySide6.QtGui import QAccessible

    def heard(item, control=None):
        for number in range(item.childCount()):
            child = item.child(number)
            name, role = child.text(QAccessible.Text.Name), child.role()
            assert not control or name != control, f"{name} is read twice"
            yield role, name
            yield from heard(child, name if role in (QAccessible.Role.Button, QAccessible.Role.RadioButton) else None)

    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.live.ask("What is recursion?")
    assert spin(app, lambda: (dash.live.turn or {}).get("status") == "done")
    spin(app, lambda: False, 0.3)
    page = list(heard(QAccessible.queryAccessibleInterface(dash.window)))
    texts = [name for role, name in page if role == QAccessible.Role.StaticText]
    answer = re.sub(r"\*\*|`|\\(?=\[|\])", "", dash.live.pieces[0]["text"])
    assert answer in texts and "What is recursion?" in texts, texts
    assert any(role == QAccessible.Role.Heading for role, _name in page)


def test_no_connection_leaves_a_way_to_ask_again(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings",
                      "groq.url": "http://127.0.0.1:9/openai/v1"})
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: (dash.live.turn or {}).get("status") == "failed", 15)
    assert dash.live.turn["problem"]["kind"] in ("offline", "no_connection", "network", "timeout")


def test_importing_an_old_setup_asks_first(open_dash, app, tmp_path):
    dash = open_dash()
    old = tmp_path / "old-settings.txt"
    old.write_text("GROQ_API_KEY=mock-good-key\nMIN_CLASSIFIER_CONFIDENCE=70\n", encoding="utf-8")
    found = dash.keys.preview_env(QUrl.fromLocalFile(str(old)))
    assert found["ok"] and found["keys"] == 1 and found["settings"] == 1
    assert keys.get("groq") == ""
    dash.keys.apply_env()
    assert keys.get("groq") == "mock-good-key"


def test_a_key_removed_during_its_test_stays_away(open_dash, app, monkeypatch):
    import threading
    waiting, started = threading.Event(), threading.Event()

    def slow(*_args):
        started.set()
        waiting.wait(5)
        return ["model"]

    dash = open_dash()
    monkeypatch.setattr(providers, "models", slow)
    dash.keys.check("groq", "mock-good-key")
    assert started.wait(5) and dash.keys.forget_all()
    waiting.set()
    assert spin(app, lambda: dash.keys.testing == "") and keys.get("groq") == ""


def test_an_old_setup_says_when_the_keys_were_refused(open_dash, monkeypatch, tmp_path):
    dash = open_dash()
    old = tmp_path / "old-settings.txt"
    old.write_text("GROQ_API_KEY=mock-good-key\nMIN_CLASSIFIER_CONFIDENCE=70\n", encoding="utf-8")
    dash.keys.preview_env(QUrl.fromLocalFile(str(old)))

    def refuse(*_args):
        raise keys.KeyStoreError("no")

    monkeypatch.setattr(keys, "put", refuse)
    assert dash.keys.apply_env() is False and dash.settings.get("question.confidence") == 70


def test_files_being_read_are_still_there_after_quitting(open_dash, app, monkeypatch, tmp_path):
    import json
    import threading
    from dash_app.engine import catalog

    dash, held = open_dash(), threading.Event()
    monkeypatch.setattr(type(catalog.UNDERSTANDING), "ready", property(lambda _self: True))

    def add(file, _kind, _progress):
        if file.name == "two.txt":
            held.wait(5)

    monkeypatch.setattr(dash.library, "add", add)
    files = [tmp_path / name for name in ("one.txt", "two.txt")]
    for file in files:
        file.write_text("Some notes about a long afternoon.")
    dash.docs.add([QUrl.fromLocalFile(str(file)) for file in files])
    assert spin(app, lambda: [name for name, _k in json.loads(
        paths.waiting_file().read_text(encoding="utf-8"))] == [str(files[1])])
    held.set()
    assert spin(app, lambda: not paths.waiting_file().exists() and dash.docs.busy == "")


def test_a_busy_history_file_is_asked_once(open_dash, app, monkeypatch):
    import sqlite3
    dash, asked = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"}), []
    dash.history.add("typed", "Kept", "Yes.", "groq", 1.0)
    dash.past.refresh()
    assert len(dash.past.items) == 1

    def busy(*_args):
        asked.append(1)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(dash.history, "find", busy)
        dash.past.refresh()
        assert len(dash.past.items) == 1 and dash.past.more is False and len(asked) == 1
        assert dash.past.stuck
        dash.past.refresh()
        assert dash.past.items and len(asked) == 1
    dash.history.add("typed", "Later", "Yes.", "groq", 1.0)
    dash.past._again()
    assert spin(app, lambda: len(dash.past.items) == 2) and not dash.past.stuck


def test_practice_gives_feedback(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.coach.submit("A hash table turns a key into a slot, so lookups take constant time.")
    assert spin(app, lambda: dash.coach.phase == "feedback"), dash.coach.phase
    assert all(dash.coach.feedback.values())
    assert providers  # the mock speaks the same protocol as the real providers


def test_the_stage_has_its_size_from_the_first_moment(open_dash, app):
    dash, sizes = open_dash({"app.welcomed": True, "app.guided": True, "app.seen_edition": "meetings"}), set()

    def look():
        sizes.update(round(ring.parentItem().height()) for ring in shown(dash, "VoiceRing_") if ring.property("side") > 200 and ring.isVisible())
        return False

    spin(app, look, 0.8)
    assert len(sizes) == 1, sizes


def test_the_stage_says_what_dash_is_doing(open_dash, app):
    keys.put("groq", "mock-slow-key")
    dash = open_dash({"app.welcomed": True, "app.guided": True, "app.seen_edition": "meetings"})

    def says(*words):
        return any(item.property("kind") == "title" and item.property("text") in words for item in shown(dash, "Txt_"))

    dash.session.state = "listening"
    dash.live._on_state("listening")
    assert spin(app, lambda: says("Listening"))
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: says("Thinking", "Answering")) and not says("Listening")
    assert spin(app, lambda: dash.live.turn["status"] == "done", 20) and spin(app, lambda: says("Listening"))
    dash.session.state = "off"
    dash.live._on_state("off")


def test_nothing_jumps_when_a_voice_is_heard_or_a_recording_starts(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.guided": True, "app.seen_edition": "meetings"})

    def place(*words):
        """How far down the page the first of these texts stands."""
        found = [item for kind in ("Txt_", "Push_") for item in shown(dash, kind) if item.property("text") in words and item.isVisible()]
        return round(found[0].mapToScene(QPointF(0, 0)).y()) if found else None

    def rest(words):
        """The same, once the page has come to rest."""
        for _ in range(20):
            now = place(words)
            spin(app, lambda: False, 0.3)
            if now is not None and place(words) == now:
                return now

    dash.session.state = "listening"
    dash.live._on_state("listening")
    before = rest("Listening")
    dash.session.state = "hearing"
    dash.live._on_state("hearing")
    dash.live._on_heard("So tell me")
    spin(app, lambda: False, 0.6)
    assert before is not None and place("Hearing a voice") == before
    dash.session.state = "off"
    dash.live._on_state("off")

    dash.window.setProperty("page", "practice")
    assert spin(app, lambda: place("Record"))
    before = rest("Record")
    dash.coach._set("recording")
    spin(app, lambda: False, 0.6)
    assert place("Stop and write it down") == before
    dash.coach._set("idle")


def test_a_mock_interview_from_a_job_description(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.window.setProperty("page", "practice")
    coach = dash.coach
    coach.make_own("Backend developer for a booking service")
    assert spin(app, lambda: len(coach.own) == 6) and coach.question["topic"] == "Yours"
    coach.start_mock(3)
    asked = []
    for number in range(3):
        assert coach.mock and len(coach.mock_answers) == number
        asked.append(coach.question["text"])
        coach.submit(f"My answer number {number}")
    assert coach.phase == "summary" and len(set(asked)) == 3
    assert spin(app, lambda: all(a["status"] == "done" for a in coach.mock_answers))
    assert coach.mock_answers[0]["improve"]
    assert spin(app, lambda: len(dash.history.find(source="practice")) == 3)     # saved off this thread
    coach.leave_mock()
    assert coach.phase == "ready" and not coach.mock


def test_leaving_really_leaves_even_when_closing_only_hides(open_dash, app):
    from PySide6.QtCore import QEvent

    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.window.close()
    assert not dash.window.isVisible() and dash.window.property("quitting") is False
    dash.show()
    assert dash.eventFilter(app, QEvent(QEvent.Type.Quit)) is False
    assert dash.window.property("quitting") is True


def test_starting_with_the_computer_keeps_the_window_away(app, settings):
    from dash_app.ui import shell as module

    settings.update({"app.welcomed": True, "app.seen_edition": "meetings", "hotkey.double_tap": False})
    dash = module.Shell(app, hidden=True)
    try:
        assert not dash.window.isVisible() and dash.live.on is False
        dash.show()
        assert dash.window.isVisible()
    finally:
        dash._quitting()
        dash.close()


class WordVectors:
    """Stands in for the language model: every passage gets the same direction."""

    def load(self):
        pass

    def sentences(self, texts):
        import numpy as np
        return np.ones((len(texts), 384), np.float32) / 384 ** 0.5


def test_files_wait_for_the_download_and_one_bad_file_stops_nothing(open_dash, app, tmp_path, monkeypatch):
    from dash_app.engine import catalog

    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.library._embedder = WordVectors()
    for name, text in (("good.txt", "I built a booking service for forty teams."), ("bad.pdf", "no pdf"),
                       ("photo.png", "x"), ("empty.txt", "")):
        (tmp_path / name).write_text(text, encoding="utf-8")
    dash.docs.add([QUrl.fromLocalFile(str(tmp_path / n)) for n in ("photo.png", "empty.txt")])
    assert dash.docs.problem["title"] == "2 files were not added" and not dash.docs.waiting
    dash.docs.add([QUrl.fromLocalFile(str(tmp_path / n)) for n in ("bad.pdf", "good.txt")])
    assert dash.docs.waiting == ["bad.pdf", "good.txt"] and not dash.docs.busy
    monkeypatch.setattr(catalog, "UNDERSTANDING", type("Ready", (), {"ready": True}))
    dash.models.finished.emit()
    assert spin(app, lambda: [d["name"] for d in dash.docs.items] == ["good.txt"] and not dash.docs.busy)
    assert dash.docs.problem["title"] == "3 files were not added" and "bad.pdf: " in dash.docs.problem["fix"]


def test_a_file_that_goes_leaves_no_empty_row(open_dash, app, tmp_path, monkeypatch):
    from dash_app.engine import catalog

    monkeypatch.setattr(catalog, "UNDERSTANDING", type("Ready", (), {"ready": True}))
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.library._embedder = WordVectors()
    texts = {"one.txt": "I built a booking service for forty teams.", "two.txt": "The shop opens at eight."}
    for name, text in texts.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    dash.docs.add([QUrl.fromLocalFile(str(tmp_path / name)) for name in texts])
    assert spin(app, lambda: len(dash.docs.items) == 2 and not dash.docs.busy)
    dash.window.setProperty("page", "documents")
    assert spin(app, lambda: shown(dash, "Files_"))
    files = shown(dash, "Files_")[0]

    def rows(item):
        for child in item.childItems():
            yield from [child] if child.property("shut") is not None else rows(child)

    assert spin(app, lambda: [row.height() for row in rows(files)] == [62, 62])
    before = files.height()
    files.setProperty("over", list(rows(files))[-1])     # the pointer rests on the last file
    app.processEvents()
    dash.docs.remove(dash.docs.items[-1]["id"])
    assert spin(app, lambda: files.height() == before - 62, 2), (before, files.height())
    assert files.property("over") is None


def test_deleted_history_is_not_sent_again_and_one_answer_can_come_back(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: len(dash.past.items) == 1)
    ident = dash.past.items[0]["id"]
    dash.past.remove(ident)
    assert spin(app, lambda: ident in dash.past._gone)
    assert dash.past.items == [] and len(dash.session.memory) == 0
    dash.past.undo(ident + 1)  # another answer's button changes nothing
    assert dash.past.items == []
    dash.past.undo(ident)
    assert spin(app, lambda: len(dash.past.items) == 1)
    dash.past.clear()
    assert dash.past.items == []


def test_a_typed_practice_answer_survives_another_page(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.coach.draft("I would start with the deadline.")
    dash.coach.record()
    assert dash.coach.problem["kind"] == "no_models"
    assert dash.coach.answer == "I would start with the deadline."


def test_the_same_keys_twice_name_the_other_shortcut(open_dash):
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.settings.set("hotkey.clear", dash.settings.get("hotkey.listen"))
    assert dash.desk.clashes["clear"] == "listen"


def test_other_keys_do_not_count_when_ollama_is_chosen(open_dash):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    assert dash.keys.ready
    dash.settings.set("provider", "ollama")
    assert not dash.keys.ready
    dash.settings.set("ollama.works", True)
    assert dash.keys.ready


def test_an_answer_from_ollama_needs_no_separate_check(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings", "provider": "ollama"})
    assert not dash.keys.ready
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: (dash.live.turn or {}).get("status") == "done")
    assert dash.live.turn["provider"] == "Ollama" and dash.keys.ready


def test_the_answer_window_stays_on_a_screen_and_explains_itself_once(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings", "overlay.seconds": 4,
                      "overlay.corner": "custom", "overlay.x": -9000, "overlay.y": 90000})
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: (dash.live.turn or {}).get("status") == "done")
    place, screen = dash.overlay.geometry(), app.primaryScreen().virtualGeometry()
    assert screen.adjusted(-30, -30, 30, 30).contains(place), place
    fade = dash.overlay.property("stay")
    assert fade >= 4000 and dash.settings.get("overlay.told") is False
    dash.overlay.setProperty("open", False)
    assert spin(app, lambda: not dash.overlay.property("open"))


def test_a_short_follow_up_keeps_its_question_in_the_history(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.live.ask("What is a hash table?")
    assert spin(app, lambda: dash.live.turn and dash.live.turn["status"] == "done")
    for count, words in ((2, "Make it shorter"), (3, "Give an example")):
        dash.live.refine(words)
        assert spin(app, lambda n=count: dash.live.turn["id"] == n and dash.live.turn["status"] == "done")
        assert dash.past.items[0]["question"] == f"{words}: What is a hash table?"
        assert dash.live.turn["question"] == words


def test_a_question_can_be_skipped_in_a_mock_interview(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.coach.start_mock(2)
    dash.coach.skip()
    assert dash.coach.mock and [one["status"] for one in dash.coach.mock_answers] == ["skipped"]
    dash.coach.submit("I listened first and then changed the plan.")
    assert dash.coach.phase == "summary"
    assert spin(app, lambda: dash.coach.mock_answers[1]["status"] == "done")
    assert len(dash.past.items) == 1  # nothing was sent or saved for the skipped one


def test_everything_about_a_person_can_go(open_dash, app):
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings", "profile.about": "A cook."})
    dash.coach.add_own("What makes a good soup?")
    dash.session.history.add("typed", "A very private question", "Yes.", "groq", 1.0)
    (paths.data_dir() / "dash-damaged-20260101-000000.db").write_text("old")
    dash.window.setProperty("page", "settings")
    dash.window.setProperty("section", "privacy")
    assert all([dash.coach.forget(), dash.prefs.forget(), dash.past.clear(), dash.docs.clear(),
                dash.keys.forget_all(), dash.desk.drop_damaged()])
    assert dash.settings.get("profile.about") == ""
    assert dash.coach.own == [] and not paths.own_questions_file().exists()
    assert not list(paths.data_dir().glob("*-damaged-*"))
    assert b"very private" not in paths.database_file().read_bytes()


def test_no_page_hides_an_object_behind_its_own_name(open_dash, app):
    """A file called Accounts.qml would hide the object of that name from its neighbours."""
    import re
    from dash_app.ui import shell as module

    code = open(module.__file__, encoding="utf-8").read()
    given = set(re.findall(r'setContextProperty\("(\w+)"', code))
    given |= set(re.findall(r'"(\w+)"', re.search(r"for name in \((.*?)\):\s+context", code)[1]))
    assert {"Prefs", "Coach", "Accounts", "Sound"} <= given
    assert not given & {file.stem for file in module.QML.rglob("*.qml")}
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.window.setProperty("page", "settings")
    dash.window.setProperty("section", "privacy")
    assert spin(app, lambda: bool(shown(dash, "Privacy")), 3)
    page = shown(dash, "Privacy")[0]
    done = QQmlExpression(QQmlEngine.contextForObject(page), page, "Accounts.forget_all()").evaluate()
    assert done and done[0] is not False and keys.get("groq") == ""


def test_what_was_deleted_does_not_come_back(open_dash, app):
    import mock_provider
    keys.put("groq", "mock-slow-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.coach.start_mock(2)
    dash.coach.submit("A very private answer.")
    dash.coach.make_own("A very private job")
    assert spin(app, lambda: len(mock_provider.Handler.requests) == 2)
    dash.coach.forget()
    assert dash.past.clear()
    spin(app, lambda: False, 4)
    assert dash.coach.own == [] and dash.past.items == [] and not dash.coach.making


def test_a_busy_history_never_holds_up_practice(open_dash, app):
    import sqlite3
    keys.put("groq", "mock-good-key")
    dash, told = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"}), []
    dash.desk.notice.connect(lambda text, _icon: told.append(text))
    holder = sqlite3.connect(paths.database_file())
    holder.execute("BEGIN EXCLUSIVE")
    dash.coach.submit("I listened first.")
    assert spin(app, lambda: dash.coach.phase == "feedback")
    assert spin(app, lambda: told) and "could not be saved" in told[0]
    holder.close()


def test_waiting_files_are_still_there_after_a_restart(open_dash, app, tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text("I built a booking service for forty teams.", encoding="utf-8")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.docs.add([QUrl.fromLocalFile(str(file))])
    again = open_dash()
    assert again.docs.waiting == ["notes.txt"]
    assert again.docs.clear() and not paths.waiting_file().exists()


def test_a_copied_picture_survives_the_selected_text_shortcut(open_dash, app, monkeypatch):
    from PySide6.QtGui import QGuiApplication, QImage
    from dash_app.ui.bridge import desk as module

    dash, heard = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"}), []
    dash.desk.selected.disconnect()
    dash.desk.selected.connect(heard.append)
    clipboard, picture = QGuiApplication.clipboard(), QImage(40, 30, QImage.Format.Format_RGB32)
    picture.fill(0xFF6A2B)
    clipboard.setImage(picture)
    count = iter([1, 2, 2, 2, 2])
    monkeypatch.setattr(module.desktop, "clipboard_number", lambda: next(count, 2))
    monkeypatch.setattr(module.desktop, "press_copy", lambda: None)
    dash.desk.read_selection()
    clipboard.setText("The selected words")
    assert spin(app, lambda: heard == ["The selected words"])
    assert clipboard.image().size() == picture.size()
    clipboard.clear()  # the pretend screen of the tests cannot end with something of ours on it


def test_hidden_answers_stay_hidden_until_the_person_asks(open_dash, app):
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    done = lambda number: spin(app, lambda: dash.live.turn and dash.live.turn["id"] == number
                               and dash.live.turn["status"] == "done")
    dash.live.ask("What is a hash table?")
    assert done(1) and dash.overlay.property("open")
    dash._pressed("hide")
    assert not dash.overlay.property("wanted")
    dash.session.ask("What is a queue?")  # heard, not asked for
    assert done(2) and not dash.overlay.property("wanted")
    dash.live.ask("What is a stack?")
    assert done(3) and dash.overlay.property("wanted")


def test_a_deleted_answer_is_not_carried_along(open_dash, app):
    import mock_provider
    keys.put("groq", "mock-good-key")
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings", "memory.turns": 0})
    done = lambda number: spin(app, lambda: dash.live.turn and dash.live.turn["id"] == number
                               and dash.live.turn["status"] == "done")
    dash.live.ask("What is a hash table?")
    assert done(1)
    dash.live.ask("And a queue?")
    assert done(2) and len(mock_provider.Handler.requests[-1]["body"]["messages"]) == 2
    dash.live.refine("Make it shorter")
    assert done(3) and len(mock_provider.Handler.requests[-1]["body"]["messages"]) == 4
    dash.past.remove(dash.past.items[0]["id"])
    assert spin(app, lambda: dash.live.count == 2) and dash.live.turn["question"] == "And a queue?"
    assert dash.past.clear() and dash.live.count == 0


def test_the_microphone_closes_with_the_window(open_dash, app, monkeypatch):
    from dash_app.ui.bridge import coach as module
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})

    class Quiet:
        label, stopped = "Mic", 0

        def start(self, _on_block):
            pass

        def stop(self):
            Quiet.stopped += 1

    monkeypatch.setattr(module, "needed", lambda _model: ())
    monkeypatch.setattr(module.sources, "create", lambda *_: Quiet())
    dash.show()
    dash.coach.record()
    dash.sound.start()
    assert spin(app, lambda: dash.coach.phase == "recording") and dash.sound.on
    assert "microphone" in dash.tray.toolTip()
    dash.window.hide()
    assert spin(app, lambda: Quiet.stopped == 2) and not dash.sound.on
    assert spin(app, lambda: dash.coach.phase == "ready") and "not listening" in dash.tray.toolTip()


def test_feedback_opens_a_page_that_learns_only_the_version_and_the_screen(open_dash, app, monkeypatch):
    opened = []
    monkeypatch.setattr("dash_app.ui.bridge.desk.QDesktopServices.openUrl", lambda url: opened.append(url.toString()))
    shell = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    shell.window.setProperty("page", "settings")
    shell.window.setProperty("section", "accounts")
    call(shell.window, "feedback", "review")
    assert opened == ["https://lab.m-faizananwar.com/feedback?product=dash&kind=review"
                      f"&version={dash_app.__version__}&page=settings/accounts&lang=en"]
    said = feedback.address("anything", "a <b> & 'c'?x=1 " * 9)
    assert "kind=problem" in said and re.search(r"&page=(?:[a-z0-9]|%20){1,40}&lang=en$", said)


def test_the_feedback_button_leaves_during_a_call(open_dash, app):
    shell = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    assert spin(app, lambda: shell.window.property("calm"))
    for state, calm in (("listening", False), ("off", True)):
        shell.session.state = state
        shell.live.receive("state", state)
        assert spin(app, lambda: shell.window.property("calm") is calm)


def test_answers_appear_although_the_main_window_never_opened(open_dash, app, monkeypatch):
    from dash_app.ui import shell as module

    real = module.Desk
    monkeypatch.setattr(module, "Desk", lambda settings, shots, _hidden: real(settings, shots, True))
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    assert not dash.window.isVisible()
    module.call(dash.overlay, "shortcut", "help")
    assert spin(app, dash.overlay.isVisible)


def test_a_window_that_cannot_be_hidden_says_so(open_dash, app, monkeypatch):
    from dash_app.ui import shell as module

    told, asked = [], []
    monkeypatch.setattr(module.desktop, "prepare_overlay",
                        lambda _window, shown: asked.append(shown) or shown)
    dash = open_dash({"app.welcomed": True, "app.seen_edition": "meetings"})
    dash.desk.notice.connect(lambda text, _icon: told.append(text))
    dash.settings.set("overlay.in_capture", False)
    assert spin(app, lambda: told and "still see it" in told[0])
    assert dash.settings.get("overlay.in_capture") is True and asked[-1] is True
