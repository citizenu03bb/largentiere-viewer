from geoviewer_ask.spec import SPEC_PATH, render


def test_web_spec_is_current():
    """The browser engine reads web/src/ask/spec.json: refresh it with `uv run python -m geoviewer_ask.spec`."""
    assert SPEC_PATH.read_text() == render()
