"""The reading player: an st.components.v2 element (no iframe).

Because it is not an iframe, it keeps its DOM and audio element across
Streamlit reruns. New ``data`` is applied in place, so changing the mood or
saving progress never interrupts playback.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"

_reader_component = st.components.v2.component(
    "kokoro_reader",
    js=(ASSETS / "player.js").read_text(encoding="utf-8"),
    css=(ASSETS / "player.css").read_text(encoding="utf-8"),
    isolate_styles=True,
)


def reader_player(data: dict, key: str = "reader"):
    """Mount the player. ``result.event`` holds the last event the player sent, if any."""
    return _reader_component(key=key, data=data, on_event_change=lambda: None, height="content")
