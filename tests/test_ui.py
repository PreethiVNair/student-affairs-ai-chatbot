from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_banner_and_emergency_button_always_visible():
    at = _app()
    assert not at.exception
    assert any("Educational PoC - FAQ content is from Winter 2024" in w.value for w in at.warning)
    assert any("Emergency" in b.label for b in at.sidebar.button)


def test_emergency_button_shows_resources():
    at = _app()
    at.sidebar.button(key="emergency").click().run()
    text = " ".join(e.value for e in at.sidebar.error)
    assert "911" in text and "988" in text


def test_question_and_empty_input_do_not_crash():
    at = _app()
    at.chat_input[0].set_value("How do I make a payment?").run()
    assert not at.exception and len(at.chat_message) >= 2
    at.chat_input[0].set_value("   ").run()
    assert not at.exception
