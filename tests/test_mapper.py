from __future__ import annotations

import pytest

from modules.models import NoteEvent
from modules.ukulele_mapper import (
    DISPLAY_ORDER,
    UKULELE_STRINGS,
    fold_into_range,
    format_ascii_tab,
    map_to_tab,
    positions_for_pitch,
)


def test_tuning_matches_high_g_ukulele():
    assert [s.name for s in UKULELE_STRINGS] == ["G", "C", "E", "A"]
    assert [s.open_pitch for s in UKULELE_STRINGS] == [67, 60, 64, 69]
    assert DISPLAY_ORDER == (3, 2, 1, 0)


@pytest.mark.parametrize(
    "pitch,expected",
    [(60, 60), (84, 84), (59, 71), (48, 60), (85, 73), (96, 84), (36, 60)],
)
def test_fold_into_range(pitch, expected):
    folded, _ = fold_into_range(pitch)
    assert folded == expected
    assert 60 <= folded <= 84


def test_positions_for_open_strings():
    assert [(p.string, p.fret) for p in positions_for_pitch(60)] == [(1, 0)]
    assert [(p.string, p.fret) for p in positions_for_pitch(69)] == [
        (0, 2),
        (1, 9),
        (2, 5),
        (3, 0),
    ]
    assert positions_for_pitch(59) == []


def test_mapping_is_physically_playable():
    notes = [
        NoteEvent(0.0, 0.4, 60, 0.9),
        NoteEvent(0.5, 0.9, 64, 0.8),
        NoteEvent(1.0, 1.4, 67, 0.8),
        NoteEvent(1.5, 2.2, 72, 0.9),
        NoteEvent(1.5, 2.2, 69, 0.9),
    ]
    tab = map_to_tab(notes, bpm=100, grid=4)
    assert tab.notes
    for note in tab.notes:
        spec = UKULELE_STRINGS[note.string]
        assert 0 <= note.fret <= 15
        assert note.pitch == spec.open_pitch + note.fret

    by_beat: dict[float, list[int]] = {}
    for note in tab.notes:
        by_beat.setdefault(round(note.beat, 4), []).append(note.string)
    for strings in by_beat.values():
        assert len(strings) == len(set(strings)), "струна не может звучать дважды"


def test_out_of_range_note_is_transposed():
    tab = map_to_tab([NoteEvent(0.0, 0.5, 47, 1.0)], bpm=100)
    assert len(tab.notes) == 1
    note = tab.notes[0]
    assert note.pitch == 59 + 12  # B3 -> B4
    assert note.fret == note.pitch - UKULELE_STRINGS[note.string].open_pitch
    assert any("октаву" in warning for warning in tab.warnings)


def test_prefers_open_strings_and_low_frets():
    notes = [
        NoteEvent(0.0, 0.4, 60, 1.0),
        NoteEvent(0.5, 0.9, 62, 1.0),
        NoteEvent(1.0, 1.4, 64, 1.0),
        NoteEvent(1.5, 1.9, 65, 1.0),
        NoteEvent(2.0, 2.4, 67, 1.0),
        NoteEvent(2.5, 2.9, 69, 1.0),
    ]
    tab = map_to_tab(notes, bpm=100, grid=4)
    frets = [note.fret for note in tab.notes]
    assert max(frets) <= 5
    assert 0 in frets


def test_ascii_tab_structure():
    notes = [
        NoteEvent(0.0, 0.4, 60, 1.0),
        NoteEvent(0.0, 0.4, 64, 1.0),
        NoteEvent(0.0, 0.4, 69, 1.0),
        NoteEvent(0.0, 0.4, 72, 1.0),
    ]
    tab = map_to_tab(notes, bpm=100, grid=4)
    lines = [
        line
        for line in tab.ascii_tab.splitlines()
        if line[:2] in {"A ", "E ", "C ", "G "}
    ]
    assert len(lines) == 4
    assert [line[0] for line in lines] == ["A", "E", "C", "G"]

    text, shown, truncated, total = format_ascii_tab(
        tab.notes, bpm=100, grid=4, max_bars=8
    )
    assert shown == 1
    assert total == 1
    assert not truncated
    for line in text.splitlines():
        if len(line) > 1 and line[1] == "|":
            assert line.count("|") == 2
            assert len(line) == 4 + 4 * 4 * 3


def test_long_tab_is_truncated():
    notes = [NoteEvent(i * 0.1, i * 0.1 + 0.05, 60 + (i % 12), 0.8) for i in range(80)]
    tab = map_to_tab(notes, bpm=100, grid=4, max_bars=2)
    assert tab.truncated
    assert tab.bars == 2
    assert tab.total_bars > 2
