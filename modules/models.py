"""Общие структуры данных для всего приложения."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class NoteEvent:
    """Нота, полученная из транскрибации (время в секундах)."""

    start: float
    end: float
    pitch: int  # MIDI, 60 = C4
    amplitude: float = 0.8
    source: str = "basic-pitch"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def shifted(self, semitones: int) -> "NoteEvent":
        return NoteEvent(
            start=self.start,
            end=self.end,
            pitch=self.pitch + semitones,
            amplitude=self.amplitude,
            source=self.source,
        )


@dataclass
class Transcript:
    """Результат работы transcriber.py."""

    notes: list[NoteEvent]
    duration: float
    sample_rate: int
    estimated_bpm: float
    midi_path: str | None = None
    source_path: str | None = None
    stem_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def note_count(self) -> int:
        return len(self.notes)


@dataclass
class TabNote:
    """Нота, разложенная по струне и ладу, с ритмической позицией."""

    pitch: int
    string: int  # индекс в ukulele_mapper.UKULELE_STRINGS (0 = G, 3 = A)
    fret: int
    start: float  # время в исходном аудио, сек
    end: float
    amplitude: float
    beat: float  # позиция в долях (квантованная)
    duration_beats: float

    @property
    def string_name(self) -> str:
        # импорт внутри, чтобы не было цикла
        from .ukulele_mapper import UKULELE_STRINGS

        return UKULELE_STRINGS[self.string].name


@dataclass
class TabResult:
    """Готовая ASCII-табулатура."""

    notes: list[TabNote]
    ascii_tab: str
    bars: int
    bpm: float
    grid: int  # число клеток на долю
    truncated: bool = False
    total_bars: int = 0
    warnings: list[str] = field(default_factory=list)


def midi_to_name(pitch: int) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


def midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))
