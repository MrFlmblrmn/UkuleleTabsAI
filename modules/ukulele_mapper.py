"""Перевод MIDI-нот в удобную табулатуру для укулеле (GCEA, High-G).

Идея алгоритма
--------------
1. Все ноты, выходящие за пределы укулеле, сдвигаются на октаву, пока не
   попадут в диапазон C4..C6 (MIDI 60..84).
2. Ноты с близким временем начала объединяются в аккорды (до 4 нот).
3. Для каждого аккорда перебираются все возможные комбинации «струна + лад»
   (без повторного использования струны).
4. Лучевой поиск (beam search) выбирает цепочку аппликатур с минимальной
   «стоимостью»: открытые струны поощряются, высокие лады и резкие скачки
   руки штрафуются, растяжение кисти более 4 ладов — сильно штрафуется.
5. Ноты квантуются по сетке (например, 1/16) и рисуется ASCII-табулатура.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import product
from typing import Iterable, Sequence

from .models import NoteEvent, TabNote, TabResult, midi_to_name

# ---------------------------------------------------------------------------
# Строй укулеле. Порядок физический: 4-я струна (G) -> 1-я (A).
# ---------------------------------------------------------------------------

MAX_FRET = 15
LOWEST_PLAYABLE = 60  # C4, открытая 3-я струна
HIGHEST_PLAYABLE = 84  # A4 + 15 ладов = C6


@dataclass(frozen=True)
class StringSpec:
    name: str
    number: int
    open_pitch: int
    label: str  # как подписывать в табулатуре


UKULELE_STRINGS: tuple[StringSpec, ...] = (
    StringSpec("G", 4, 67, "G"),
    StringSpec("C", 3, 60, "C"),
    StringSpec("E", 2, 64, "E"),
    StringSpec("A", 1, 69, "A"),
)

# Строки в том порядке, в котором они печатаются сверху вниз.
DISPLAY_ORDER: tuple[int, ...] = (3, 2, 1, 0)  # A, E, C, G

TUNING_NAME = "GCEA (High-G)"


@dataclass(frozen=True)
class FretPosition:
    pitch: int
    string: int
    fret: int


# ---------------------------------------------------------------------------
# Подбор позиций
# ---------------------------------------------------------------------------


def fold_into_range(
    pitch: int, low: int = LOWEST_PLAYABLE, high: int = HIGHEST_PLAYABLE
) -> tuple[int, int]:
    """Сдвигает MIDI-ноту октавами в диапазон [low, high].

    Возвращает (новая высота, число сдвигов в полутонах).
    """

    if low > high:
        raise ValueError("low должен быть <= high")
    shift = 0
    while pitch < low:
        pitch += 12
        shift += 12
    while pitch > high:
        pitch -= 12
        shift -= 12
    return pitch, shift


def positions_for_pitch(pitch: int, max_fret: int = MAX_FRET) -> list[FretPosition]:
    """Все варианты исполнения ноты на укулеле в пределах ладов 0..max_fret."""

    result: list[FretPosition] = []
    for idx, spec in enumerate(UKULELE_STRINGS):
        fret = pitch - spec.open_pitch
        if 0 <= fret <= max_fret:
            result.append(FretPosition(pitch=pitch, string=idx, fret=fret))
    return result


@dataclass
class _Chord:
    start: float
    end: float
    pitches: tuple[int, ...]
    amplitudes: tuple[float, ...]


def _group_chords(
    notes: Sequence[NoteEvent],
    onset_tolerance: float,
    max_notes: int,
) -> tuple[list[_Chord], int]:
    """Кластеризует ноты по началу и оставляет не более max_notes в аккорде."""

    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    chords: list[_Chord] = []
    dropped = 0

    cluster: list[NoteEvent] = []
    anchor = 0.0

    def flush() -> None:
        nonlocal dropped
        if not cluster:
            return
        # Громкие ноты важнее, одинаковые высоты не дублируем.
        picked: list[NoteEvent] = []
        seen: set[int] = set()
        for note in sorted(cluster, key=lambda n: (-n.amplitude, -n.pitch)):
            if note.pitch in seen:
                continue
            seen.add(note.pitch)
            picked.append(note)
        dropped += max(0, len(picked) - max_notes)
        picked = sorted(picked[:max_notes], key=lambda n: n.pitch, reverse=True)
        if picked:
            chords.append(
                _Chord(
                    start=min(n.start for n in picked),
                    end=max(n.end for n in picked),
                    pitches=tuple(n.pitch for n in picked),
                    amplitudes=tuple(n.amplitude for n in picked),
                )
            )

    for note in ordered:
        if not cluster:
            cluster = [note]
            anchor = note.start
        elif note.start - anchor <= onset_tolerance:
            cluster.append(note)
        else:
            flush()
            cluster = [note]
            anchor = note.start
    flush()
    return chords, dropped


class _Fingering:
    __slots__ = ("positions", "centroid", "fretted_span", "static_cost")

    def __init__(self, positions: tuple[FretPosition, ...]):
        self.positions = positions
        fretted = [p.fret for p in positions if p.fret > 0]
        self.centroid = sum(fretted) / len(fretted) if fretted else 0.0
        self.fretted_span = (max(fretted) - min(fretted)) if fretted else 0

        cost = 0.0
        for p in positions:
            if p.fret == 0:
                cost -= 1.1  # открытые струны звучат ярче и играются проще
            else:
                cost += 0.10 * p.fret + 0.22 * max(0, p.fret - 7) ** 2
        cost += 0.18 * self.fretted_span + 2.0 * max(0, self.fretted_span - 4) ** 2
        # Небольшой детерминированный штрих, чтобы выбор был стабильным.
        cost += 1e-6 * sum(p.fret for p in positions)
        self.static_cost = cost


def _transition_cost(prev: _Fingering | None, cur: _Fingering) -> float:
    if prev is None:
        return 0.0
    move = abs(cur.centroid - prev.centroid)
    # Плавное движение руки + квадратичный штраф за большие скачки.
    return 0.35 * move + 1.0 * max(0.0, move - 4.0) ** 2


@dataclass
class _BeamState:
    cost: float
    fingering: _Fingering | None = None
    chord: _Chord | None = None
    prev: "_BeamState | None" = None


def _chord_fingerings(
    pitches: Sequence[int], max_fret: int
) -> list[_Fingering]:
    """Все допустимые аппликатуры аккорда (одна струна — одна нота)."""

    variants: list[list[FretPosition]] = []
    for pitch in pitches:
        opts = positions_for_pitch(pitch, max_fret=max_fret)
        if not opts:
            return []
        variants.append(opts)

    fingerings: list[_Fingering] = []
    for combo in product(*variants):
        if len({p.string for p in combo}) != len(combo):
            continue
        fingerings.append(_Fingering(tuple(combo)))
    return fingerings


def _choose_fingerings(
    chords: Sequence[_Chord], max_fret: int, beam_width: int = 64
) -> tuple[list[tuple[_Chord, _Fingering]], int]:
    """Лучевой поиск лучшей цепочки аппликатур.

    Состояния ссылаются на предыдущее через parent-указатель, поэтому поиск
    не копирует весь путь на каждом шаге и остаётся быстрым на длинных треках.
    """

    beam: list[_BeamState] = [_BeamState(cost=0.0)]
    unplayable = 0

    for chord in chords:
        fingerings = _chord_fingerings(chord.pitches, max_fret=max_fret)
        if not fingerings:
            unplayable += 1
            continue

        # Для аккорда достаточно лучших по статической стоимости вариантов:
        # остальные почти наверняка проиграют и только раздуют поиск.
        fingerings.sort(key=lambda fing: fing.static_cost)
        fingerings = fingerings[:48]

        candidates: list[_BeamState] = []
        for state in beam:
            for fing in fingerings:
                total = (
                    state.cost
                    + fing.static_cost
                    + _transition_cost(state.fingering, fing)
                )
                candidates.append(
                    _BeamState(cost=total, fingering=fing, chord=chord, prev=state)
                )

        beam = heapq.nsmallest(beam_width, candidates, key=lambda item: item.cost)

    if not beam:
        return [], unplayable

    best = beam[0]
    path: list[tuple[_Chord, _Fingering]] = []
    state = best
    while state.chord is not None and state.fingering is not None:
        path.append((state.chord, state.fingering))
        state = state.prev
    path.reverse()
    return path, unplayable


# ---------------------------------------------------------------------------
# Квантование и ASCII
# ---------------------------------------------------------------------------


def _quantize(
    chosen: Sequence[tuple[_Chord, _Fingering]],
    bpm: float,
    grid: int,
) -> tuple[list[TabNote], list[str]]:
    warnings: list[str] = []
    seconds_per_beat = 60.0 / bpm
    quant: list[TabNote] = []

    for chord, fingering in chosen:
        # FretPosition идут в порядке pitches (он отсортирован по убыванию).
        by_pitch = {p.pitch: p for p in fingering.positions}
        for pitch, amp in zip(chord.pitches, chord.amplitudes):
            pos = by_pitch.get(pitch)
            if pos is None:
                continue
            start_beat = round(chord.start / seconds_per_beat * grid) / grid
            duration = max(chord.end - chord.start, seconds_per_beat / grid)
            duration_beats = max(1.0 / grid, round(duration / seconds_per_beat * grid) / grid)
            quant.append(
                TabNote(
                    pitch=pitch,
                    string=pos.string,
                    fret=pos.fret,
                    start=chord.start,
                    end=chord.end,
                    amplitude=amp,
                    beat=max(0.0, start_beat),
                    duration_beats=duration_beats,
                )
            )

    # Одна струна не может звучать дважды в одной клетке.
    unique: dict[tuple[int, int], TabNote] = {}
    collisions = 0
    for note in quant:
        key = (note.string, int(round(note.beat * grid)))
        prev = unique.get(key)
        if prev is None:
            unique[key] = note
        elif prev.fret == note.fret:
            if note.duration_beats > prev.duration_beats:
                prev.duration_beats = note.duration_beats
            prev.amplitude = max(prev.amplitude, note.amplitude)
        else:
            collisions += 1
            if note.amplitude > prev.amplitude:
                unique[key] = note

    notes = sorted(unique.values(), key=lambda n: (n.beat, n.string))
    if collisions:
        warnings.append(
            f"{collisions} нот совпали в одной клетке на одной струне — оставлена более громкая."
        )

    # На одной струне ноты не должны накладываться друг на друга.
    for string_idx in range(len(UKULELE_STRINGS)):
        line = sorted(
            (n for n in notes if n.string == string_idx), key=lambda n: n.beat
        )
        for current, nxt in zip(line, line[1:]):
            max_dur = max(1.0 / grid, nxt.beat - current.beat)
            if current.duration_beats > max_dur:
                current.duration_beats = max_dur

    return notes, warnings


def _grid_label(grid: int) -> str:
    return {1: "1/4", 2: "1/8", 4: "1/16", 8: "1/32"}.get(grid, f"1/{grid * 4}")


def format_ascii_tab(
    notes: Sequence[TabNote],
    bpm: float,
    grid: int = 4,
    max_bars: int = 128,
    beats_per_bar: int = 4,
    bars_per_block: int = 4,
    show_header: bool = True,
) -> tuple[str, int, bool, int]:
    """Рисует классическую ASCII-табулатуру.

    Возвращает (текст, число показанных тактов, признак обрезки, всего тактов).
    """

    if grid < 1:
        raise ValueError("grid должен быть >= 1")
    if beats_per_bar < 1:
        raise ValueError("beats_per_bar должен быть >= 1")

    steps_per_bar = grid * beats_per_bar
    cell_width = 3

    last_attack = max((n.beat for n in notes), default=0.0)
    # Хвост последней ноты не создаёт пустой такт в конце.
    total_bars = max(
        1, int(math.floor(last_attack / beats_per_bar + 1e-9)) + 1
    )
    shown_bars = min(total_bars, max_bars)
    truncated = total_bars > shown_bars

    # (string, шаг) -> лад
    cells: dict[tuple[int, int], int] = {}
    for note in notes:
        step = int(round(note.beat * grid))
        if step < 0 or step >= shown_bars * steps_per_bar:
            continue
        cells[(note.string, step)] = note.fret

    lines: list[str] = []
    if show_header:
        lines.append(
            f"Строй: {TUNING_NAME}    Темп: {bpm:g} BPM    "
            f"Сетка: {_grid_label(grid)}    Тактов: {shown_bars}"
        )
        lines.append("")

    for block_start in range(0, shown_bars, bars_per_block):
        block_end = min(shown_bars, block_start + bars_per_block)
        for string_idx in DISPLAY_ORDER:
            label = UKULELE_STRINGS[string_idx].label
            row = [f"{label} |"]
            for bar in range(block_start, block_end):
                bar_text = []
                for step_in_bar in range(steps_per_bar):
                    step = bar * steps_per_bar + step_in_bar
                    fret = cells.get((string_idx, step))
                    if fret is None:
                        bar_text.append("-" * cell_width)
                    elif fret == 0:
                        bar_text.append("-0-")
                    elif fret < 10:
                        bar_text.append(f"-{fret}-")
                    else:
                        bar_text.append(f"{fret}-")
                row.append("".join(bar_text))
                row.append("|")
            lines.append("".join(row))
        lines.append("")

    if truncated:
        lines.append(
            f"... табулатура обрезана: показано {shown_bars} из {total_bars} тактов. "
            "Увеличьте лимит тактов или уменьшите темп."
        )

    return "\n".join(lines).rstrip() + "\n", shown_bars, truncated, total_bars


def map_to_tab(
    notes: Iterable[NoteEvent],
    bpm: float = 100.0,
    grid: int = 4,
    max_fret: int = MAX_FRET,
    max_notes: int = 4,
    onset_tolerance: float = 0.07,
    max_bars: int = 128,
    fmin_midi: int = LOWEST_PLAYABLE,
    fmax_midi: int = HIGHEST_PLAYABLE,
) -> TabResult:
    """Главная точка входа: ноты -> аппликатуры -> ASCII-табулатура."""

    if bpm <= 0:
        raise ValueError("bpm должен быть > 0")

    notes = list(notes)
    warnings: list[str] = []

    folded: list[NoteEvent] = []
    shifted_count = 0
    for note in notes:
        new_pitch, shift = fold_into_range(note.pitch, fmin_midi, fmax_midi)
        if shift:
            shifted_count += 1
        folded.append(
            NoteEvent(
                start=note.start,
                end=note.end,
                pitch=new_pitch,
                amplitude=note.amplitude,
                source=note.source,
            )
        )

    chords, dropped_voices = _group_chords(
        folded, onset_tolerance=onset_tolerance, max_notes=max_notes
    )
    chosen, unplayable = _choose_fingerings(chords, max_fret=max_fret)
    tab_notes, quant_warnings = _quantize(chosen, bpm=bpm, grid=grid)
    warnings.extend(quant_warnings)

    if shifted_count:
        warnings.append(
            f"{shifted_count} нот были сдвинуты на октаву в диапазон укулеле."
        )
    if dropped_voices:
        warnings.append(
            f"{dropped_voices} нот отброшено: в аккорде больше {max_notes} звуков."
        )
    if unplayable:
        warnings.append(f"{unplayable} аккордов невозможно сыграть на укулеле.")

    ascii_tab, shown_bars, truncated, total_bars = format_ascii_tab(
        tab_notes, bpm=bpm, grid=grid, max_bars=max_bars
    )

    return TabResult(
        notes=tab_notes,
        ascii_tab=ascii_tab,
        bars=shown_bars,
        bpm=bpm,
        grid=grid,
        truncated=truncated,
        total_bars=total_bars,
        warnings=warnings,
    )


def describe_note(note: TabNote) -> str:
    return (
        f"{midi_to_name(note.pitch)} | {UKULELE_STRINGS[note.string].name} "
        f"струна, {note.fret} лад"
    )
