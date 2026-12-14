"""Генерирует демо-аудио (мелодия + аккорды укулеле) для быстрого старта.

Запуск:  .venv/bin/python scripts/make_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from modules.models import TabNote  # noqa: E402
from modules.synth import SynthSettings, render_notes  # noqa: E402

BPM = 100.0

# Аккорды в формате (pitch, string, fret). Строки: 0=G, 1=C, 2=E, 3=A.
CHORDS = {
    "C": [(67, 0, 0), (60, 1, 0), (64, 2, 0), (72, 3, 3)],
    "G": [(67, 0, 0), (62, 1, 2), (67, 2, 3), (71, 3, 2)],
    "Am": [(69, 0, 2), (60, 1, 0), (64, 2, 0), (69, 3, 0)],
    "F": [(69, 0, 2), (60, 1, 0), (65, 2, 1), (69, 3, 0)],
}

PROGRESSION = ["C", "G", "Am", "F", "C", "G", "F", "C"]

# Мелодия по тактам: (доля, pitch, струна, лад)
MELODY = [
    [(1.0, 76, 3, 7), (1.5, 72, 3, 3), (2.5, 79, 3, 10), (3.0, 76, 3, 7)],
    [(1.0, 74, 3, 5), (1.5, 71, 3, 2), (2.5, 74, 3, 5), (3.0, 79, 3, 10)],
    [(1.0, 72, 3, 3), (1.5, 76, 3, 7), (2.5, 72, 3, 3), (3.0, 69, 3, 0)],
    [(1.0, 69, 3, 0), (1.5, 72, 3, 3), (2.5, 74, 3, 5), (3.0, 72, 3, 3)],
    [(1.0, 76, 3, 7), (1.5, 79, 3, 10), (2.5, 76, 3, 7), (3.0, 72, 3, 3)],
    [(1.0, 74, 3, 5), (1.5, 71, 3, 2), (2.5, 67, 3, 0), (3.0, 74, 3, 5)],
    [(1.0, 72, 3, 3), (1.5, 69, 3, 0), (2.5, 65, 2, 1), (3.0, 69, 3, 0)],
    [(1.0, 72, 3, 3), (1.5, 76, 3, 7), (2.0, 79, 3, 10), (3.0, 72, 3, 3)],
]


def main() -> None:
    rng = np.random.default_rng(42)
    notes: list[TabNote] = []

    for bar, chord_name in enumerate(PROGRESSION):
        base = bar * 4.0

        # Аккорд «боем» на 1-й и 3-й доле.
        for beat_offset, amp in ((0.0, 0.95), (2.0, 0.8)):
            for pitch, string, fret in CHORDS[chord_name]:
                notes.append(
                    TabNote(
                        pitch=pitch,
                        string=string,
                        fret=fret,
                        start=(base + beat_offset) * 60.0 / BPM,
                        end=(base + beat_offset + 0.8) * 60.0 / BPM,
                        amplitude=float(amp * rng.uniform(0.9, 1.0)),
                        beat=base + beat_offset,
                        duration_beats=1.4,
                    )
                )

        for beat_offset, pitch, string, fret in MELODY[bar]:
            notes.append(
                TabNote(
                    pitch=pitch,
                    string=string,
                    fret=fret,
                    start=(base + beat_offset) * 60.0 / BPM,
                    end=(base + beat_offset + 0.6) * 60.0 / BPM,
                    amplitude=float(rng.uniform(0.85, 1.0)),
                    beat=base + beat_offset,
                    duration_beats=1.0,
                )
            )

    settings = SynthSettings(
        sample_rate=44100,
        damping=0.9973,
        brightness=0.62,
        strum_ms=14.0,
        velocity=1.0,
        stereo=False,
    )
    result = render_notes(notes, bpm=BPM, settings=settings, tail_seconds=1.2, seed=11)

    # Лёгкое сглаживание пиков без искусственной реверберации, чтобы
    # basic-pitch не «размазывал» ноты.
    sr = result.sample_rate
    dry = result.samples.astype(np.float64)
    dry = np.tanh(dry * 1.05)
    dry /= np.max(np.abs(dry)) or 1.0
    dry *= 0.92
    pcm = (dry * 32767).astype("<i2")

    out_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "demo_ukulele.wav"
    import wave

    with wave.open(str(out_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    print(f"Готово: {out_path} ({len(pcm) / sr:.1f} c)")


if __name__ == "__main__":
    main()
