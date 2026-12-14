"""Командная строка: аудио -> табулатура + синтез без веб-интерфейса.

Пример:
    .venv/bin/python cli.py song.mp3 --demucs --out-dir out
    .venv/bin/python cli.py song.wav --bpm 92 --grid 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modules.synth import SynthSettings, notes_to_midi_bytes, render_notes
from modules.transcriber import TranscribeSettings, transcribe
from modules.ukulele_mapper import map_to_tab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Конвертация MP3/WAV в табулатуру укулеле GCEA (High-G)"
    )
    parser.add_argument("audio", type=Path, help="Входной аудиофайл")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument(
        "--demucs", action="store_true", help="Разделить дорожки через Demucs"
    )
    parser.add_argument(
        "--stem",
        choices=["other", "vocals", "melody"],
        default="other",
        help="Что оставить после Demucs",
    )
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto"
    )
    parser.add_argument(
        "--bpm", type=float, default=0.0, help="0 = определить автоматически"
    )
    parser.add_argument("--grid", type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--max-notes", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--max-bars", type=int, default=256)
    parser.add_argument("--onset", type=float, default=0.5)
    parser.add_argument("--frame", type=float, default=0.3)
    parser.add_argument("--min-note-ms", type=float, default=80.0)
    parser.add_argument("--min-pitch", type=int, default=60)
    parser.add_argument("--max-pitch", type=int, default=84)
    parser.add_argument(
        "--no-fallback", action="store_true", help="Отключить резервный pyin"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.audio.exists():
        print(f"Файл не найден: {args.audio}", file=sys.stderr)
        return 2

    def progress(stage: str, pct: float) -> None:
        print(f"[{pct * 100:3.0f}%] {stage}", file=sys.stderr)

    settings = TranscribeSettings(
        use_demucs=args.demucs,
        demucs_stem=args.stem,
        demucs_device=args.device,
        onset_threshold=args.onset,
        frame_threshold=args.frame,
        min_note_length_ms=args.min_note_ms,
        min_pitch=args.min_pitch,
        max_pitch=args.max_pitch,
        allow_pyin_fallback=not args.no_fallback,
        cache_dir=str(Path(__file__).resolve().parent / ".cache"),
    )

    transcript = transcribe(args.audio, settings, progress=progress)
    bpm = args.bpm if args.bpm > 0 else transcript.estimated_bpm
    tab = map_to_tab(
        transcript.notes,
        bpm=bpm,
        grid=args.grid,
        max_notes=args.max_notes,
        max_bars=args.max_bars,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.audio.stem

    tab_path = out_dir / f"{stem}_ukulele_tab.txt"
    tab_path.write_text(tab.ascii_tab, encoding="utf-8")

    midi_bytes = notes_to_midi_bytes(tab.notes, bpm=bpm)
    midi_path = out_dir / f"{stem}_ukulele_tab.mid"
    if midi_bytes:
        midi_path.write_bytes(midi_bytes)

    wav_path = out_dir / f"{stem}_ukulele_preview.wav"
    render_notes(tab.notes, bpm=bpm, settings=SynthSettings()).save(wav_path)

    print(tab.ascii_tab)
    for warning in [*transcript.warnings, *tab.warnings]:
        print(f"! {warning}", file=sys.stderr)
    print(f"Нот: {len(tab.notes)} | тактов: {tab.bars} | BPM: {bpm:g}")
    print(f"Табулатура: {tab_path}")
    print(f"Синтез:     {wav_path}")
    if midi_bytes:
        print(f"MIDI:       {midi_path}")
    if transcript.stem_path:
        print(f"Demucs:     {transcript.stem_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
