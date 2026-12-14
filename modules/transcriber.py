"""Транскрибация аудио в MIDI-ноты.

Основной движок — basic-pitch (Spotify). Опционально перед распознаванием
дорожки разделяются Demucs (GPU/CUDA, если доступна), чтобы убрать вокал,
ударные и бас. Если basic-pitch недоступен, есть резервный монодекодер
librosa.pyin.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .models import NoteEvent, Transcript, midi_to_hz

ProgressCallback = Callable[[str, float], None]


@dataclass
class TranscribeSettings:
    use_demucs: bool = False
    demucs_stem: str = "other"  # other | vocals | melody
    demucs_model: str = "htdemucs"
    demucs_device: str = "auto"  # auto | cuda | cpu
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    min_note_length_ms: float = 80.0
    min_pitch: int = 60  # C4
    max_pitch: int = 84  # C6 (A4 + 15 ладов)
    onset_tolerance_ms: float = 70.0
    harmonic_filter: bool = False
    allow_pyin_fallback: bool = True
    cache_dir: str = ".cache"


@dataclass
class _RawNote:
    start: float
    end: float
    pitch: int
    amplitude: float


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_mono(path: Path, sr: int = 22050) -> tuple[np.ndarray, int]:
    import librosa

    y, sr = librosa.load(str(path), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError("Аудиофайл пуст или не читается")
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak * 0.95
    return y.astype(np.float32), int(sr)


def estimate_bpm(y: np.ndarray, sr: int) -> float:
    """Оценка темпа по аудио; при неудаче — 100 BPM."""

    try:
        import librosa

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr, units="time")
        value = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(value) or value <= 0:
            return 100.0
        while value < 60:
            value *= 2
        while value > 180:
            value /= 2
        return float(round(value))
    except Exception:
        return 100.0


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if _cuda_available() else "cpu"
    if device == "cuda" and not _cuda_available():
        return "cpu"
    return device


def _demucs_separator(model: str, device: str):
    from demucs.api import Separator

    return Separator(model=model, device=device, progress=True)


def separate_with_demucs(
    audio_path: str | Path,
    settings: TranscribeSettings,
    progress: ProgressCallback | None = None,
) -> Path:
    """Разделяет трек на дорожки Demucs и возвращает выбранную дорожку.

    Дорожки кэшируются по SHA-256 исходника, поэтому повторный запуск с теми
    же настройками не тратит время GPU.
    """

    audio_path = Path(audio_path).resolve()
    file_hash = _sha256_file(audio_path)
    cache_root = Path(settings.cache_dir).resolve() / "stems" / file_hash
    cache_root.mkdir(parents=True, exist_ok=True)

    stem_key = settings.demucs_stem if settings.demucs_stem != "melody" else "melody"
    out_path = cache_root / f"{settings.demucs_model}_{stem_key}.wav"
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path

    try:
        import soundfile as sf
        import torch
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError(
            "Demucs не установлен или недоступен. Установите его командой "
            "`uv pip install demucs` или отключите разделение дорожек."
        ) from exc

    device = _resolve_device(settings.demucs_device)
    if progress:
        progress(f"Demucs: загрузка модели {settings.demucs_model} ({device})", 0.05)

    # В torch >= 2.6 torch.load по умолчанию weights_only=True, а чекпойнты
    # Demucs содержат не только тензоры. Аккуратно расширяем режим загрузки.
    original_load = torch.load

    def _load_compat(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    def _separate(current_device: str):
        separator = _demucs_separator(settings.demucs_model, current_device)
        if progress:
            progress(f"Demucs: разделение дорожек на {current_device}", 0.15)
        result = separator.separate_audio_file(str(audio_path))
        return result, separator

    torch.load = _load_compat
    try:
        try:
            (_, separated), separator = _separate(device)
        except RuntimeError as exc:
            if device == "cuda" and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                device = "cpu"
                if progress:
                    progress("CUDA: недостаточно памяти, переключаюсь на CPU", 0.1)
                (_, separated), separator = _separate(device)
            else:
                raise

        sample_rate = int(getattr(separator, "samplerate", 44100))
        stem = settings.demucs_stem
        if stem == "melody":
            chosen = separated["vocals"] + separated["other"]
        elif stem in separated:
            chosen = separated[stem]
        else:
            chosen = separated["other"]

        # Demucs возвращает (channels, samples); приводим к виду для soundfile.
        audio = chosen.detach().cpu().numpy().T
        peak = float(np.max(np.abs(audio))) or 1.0
        audio = np.clip(audio / peak * 0.95, -1.0, 1.0)
        sf.write(str(out_path), audio, sample_rate, subtype="PCM_16")
        if progress:
            progress("Demucs: дорожка готова", 0.3)
        return out_path
    finally:
        torch.load = original_load
        try:
            import torch

            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass


_BASIC_PITCH_MODELS: dict[str, object] = {}


def _resolve_basic_pitch_model_path() -> Path:
    """Выбирает доступный формат модели basic-pitch.

    Linux: tflite-runtime. Windows: onnxruntime (tflite-runtime там нет).
    TensorFlow и CoreML тоже поддерживаются, если установлены.
    """

    from basic_pitch import ICASSP_2022_MODEL_PATH

    base = Path(ICASSP_2022_MODEL_PATH)

    for module_name in ("tflite_runtime", "tensorflow"):
        try:
            __import__(module_name)
            return base
        except ImportError:
            continue

    onnx_path = base.with_suffix(".onnx")
    if onnx_path.exists():
        try:
            import onnxruntime  # noqa: F401

            return onnx_path
        except ImportError:
            pass

    saved_model_dir = base.parent / "nmp"
    if (saved_model_dir / "saved_model.pb").exists():
        try:
            import tensorflow  # noqa: F401

            return saved_model_dir
        except ImportError:
            pass

    return base


def _basic_pitch_model():
    """Кэширует модель в памяти процесса (загрузка ~1–2 с)."""

    from basic_pitch.inference import Model

    model_path = _resolve_basic_pitch_model_path()
    key = str(model_path)
    model = _BASIC_PITCH_MODELS.get(key)
    if model is None:
        model = Model(model_path)
        _BASIC_PITCH_MODELS[key] = model
    return model


def _note_events_from_basic_pitch(
    note_events, min_pitch: int, max_pitch: int
) -> list[_RawNote]:
    notes: list[_RawNote] = []
    for item in note_events:
        if hasattr(item, "start_time"):
            start = float(item.start_time)
            end = float(item.end_time)
            pitch = int(item.pitch)
            amplitude = float(getattr(item, "velocity", getattr(item, "amplitude", 0.8)))
        else:
            start, end, pitch, amplitude = item[0], item[1], item[2], item[3]
            start, end, pitch, amplitude = (
                float(start),
                float(end),
                int(pitch),
                float(amplitude),
            )
        if min_pitch <= pitch <= max_pitch and end > start:
            notes.append(
                _RawNote(start=start, end=end, pitch=pitch, amplitude=amplitude)
            )
    return notes


def _postprocess_notes(
    notes: list[_RawNote],
    min_duration: float,
    onset_tolerance: float,
    harmonic_filter: bool,
) -> list[NoteEvent]:
    notes = [n for n in notes if (n.end - n.start) >= min_duration]
    notes.sort(key=lambda n: (n.start, n.pitch))

    # Склеиваем одинаковые высоты, звучащие почти без перерыва.
    merged: list[_RawNote] = []
    for note in notes:
        if (
            merged
            and merged[-1].pitch == note.pitch
            and note.start - merged[-1].end <= 0.06
        ):
            prev = merged[-1]
            prev.end = max(prev.end, note.end)
            prev.amplitude = max(prev.amplitude, note.amplitude)
        else:
            merged.append(note)
    notes = merged

    # Убираем тихие октавные «призвуки» basic-pitch, если включено.
    if harmonic_filter:
        keep: list[_RawNote] = []
        for note in notes:
            harmonic = False
            for other in notes:
                if other is note:
                    continue
                if (
                    note.pitch == other.pitch + 12
                    and note.start <= other.start + onset_tolerance
                    and note.end >= other.end - onset_tolerance
                    and note.amplitude < 0.45 * other.amplitude
                ):
                    harmonic = True
                    break
            if not harmonic:
                keep.append(note)
        notes = keep

    # Дубли одной высоты в одном онсете оставляем один раз.
    dedup: list[_RawNote] = []
    for note in notes:
        duplicate = next(
            (
                d
                for d in dedup
                if d.pitch == note.pitch
                and abs(d.start - note.start) <= onset_tolerance
            ),
            None,
        )
        if duplicate is not None:
            if note.amplitude > duplicate.amplitude:
                dedup[dedup.index(duplicate)] = note
        else:
            dedup.append(note)

    return [
        NoteEvent(
            start=n.start,
            end=n.end,
            pitch=n.pitch,
            amplitude=float(np.clip(n.amplitude, 0.05, 1.0)),
            source="basic-pitch",
        )
        for n in sorted(dedup, key=lambda n: (n.start, n.pitch))
    ]


def _pyin_fallback(
    y: np.ndarray,
    sr: int,
    settings: TranscribeSettings,
    min_duration: float,
) -> list[NoteEvent]:
    """Монодекодер на случай, если basic-pitch не смог запуститься."""

    import librosa

    hop = 256
    f0, voiced, probability = librosa.pyin(
        y,
        fmin=midi_to_hz(settings.min_pitch),
        fmax=midi_to_hz(settings.max_pitch),
        sr=sr,
        frame_length=2048,
        hop_length=hop,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    frame_dt = hop / sr
    notes: list[NoteEvent] = []
    current_pitch: int | None = None
    start = 0.0
    confidences: list[float] = []

    def flush(end: float) -> None:
        nonlocal current_pitch, start, confidences
        if current_pitch is not None and end - start >= max(min_duration, frame_dt):
            notes.append(
                NoteEvent(
                    start=float(start),
                    end=float(end),
                    pitch=int(current_pitch),
                    amplitude=float(np.mean(confidences)) if confidences else 0.7,
                    source="pyin",
                )
            )
        current_pitch = None
        confidences = []

    for idx, (t, f) in enumerate(zip(times, f0)):
        if f is None or not np.isfinite(f) or (voiced is not None and not voiced[idx]):
            flush(float(t))
            continue
        pitch = int(round(float(librosa.hz_to_midi(f))))
        if current_pitch is None:
            current_pitch = pitch
            start = float(t)
            confidences = [float(probability[idx])] if probability is not None else []
        elif pitch == current_pitch:
            if probability is not None:
                confidences.append(float(probability[idx]))
        else:
            flush(float(t))
            current_pitch = pitch
            start = float(t)
            confidences = [float(probability[idx])] if probability is not None else []
    flush(float(times[-1] + frame_dt) if len(times) else 0.0)

    # Склейка одинаковых соседних нот.
    merged: list[NoteEvent] = []
    for note in notes:
        if (
            merged
            and merged[-1].pitch == note.pitch
            and note.start - merged[-1].end <= 0.08
        ):
            merged[-1].end = max(merged[-1].end, note.end)
        else:
            merged.append(note)
    return merged


def _write_midi(notes: list[NoteEvent], bpm: float, path: Path) -> Path:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    instrument = pretty_midi.Instrument(program=24, name="Ukulele transcription")
    for note in notes:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(note.amplitude, 0.1, 1.0) * 112),
                pitch=int(note.pitch),
                start=float(note.start),
                end=float(max(note.end, note.start + 0.03)),
            )
        )
    pm.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))
    return path


def transcribe(
    audio_path: str | Path,
    settings: TranscribeSettings | None = None,
    progress: ProgressCallback | None = None,
) -> Transcript:
    """Полный пайплайн: (Demucs) -> basic-pitch -> фильтрация -> MIDI."""

    settings = settings or TranscribeSettings()
    audio_path = Path(audio_path).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    progress = progress or (lambda stage, pct: None)
    cache_dir = Path(settings.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    progress("Загрузка аудио", 0.02)
    y, sr = _load_mono(audio_path)
    duration = len(y) / sr

    source_path = audio_path
    stem_path: Path | None = None
    if settings.use_demucs:
        try:
            stem_path = separate_with_demucs(audio_path, settings, progress=progress)
            source_path = stem_path
            progress("Demucs: перечитываю выбранную дорожку", 0.35)
            y, sr = _load_mono(source_path)
        except Exception as exc:
            warnings.append(f"Demucs не сработал, использую оригинал: {exc}")
            source_path = audio_path
            stem_path = None

    progress("Оценка темпа", 0.4)
    bpm = estimate_bpm(y, sr)

    raw_notes: list[_RawNote] = []
    engine = "basic-pitch"
    progress("basic-pitch: распознавание нот", 0.45)
    try:
        from basic_pitch.inference import predict

        _, _, note_events = predict(
            str(source_path),
            model_or_model_path=_basic_pitch_model(),
            onset_threshold=float(settings.onset_threshold),
            frame_threshold=float(settings.frame_threshold),
            minimum_note_length=float(settings.min_note_length_ms),
            minimum_frequency=float(midi_to_hz(settings.min_pitch)),
            maximum_frequency=float(midi_to_hz(settings.max_pitch)),
            multiple_pitch_bends=False,
            melodia_trick=True,
        )
        raw_notes = _note_events_from_basic_pitch(
            note_events, settings.min_pitch, settings.max_pitch
        )
        progress("Постобработка нот", 0.8)
    except Exception as exc:
        if not settings.allow_pyin_fallback:
            raise RuntimeError(f"basic-pitch завершился с ошибкой: {exc}") from exc
        warnings.append(
            f"basic-pitch недоступен ({exc}). Использован резервный монодекодер pyin."
        )
        engine = "pyin"
        progress("Резервный декодер pyin", 0.6)

    notes = _postprocess_notes(
        raw_notes,
        min_duration=settings.min_note_length_ms / 1000.0,
        onset_tolerance=settings.onset_tolerance_ms / 1000.0,
        harmonic_filter=settings.harmonic_filter,
    )

    if engine == "pyin":
        notes = _pyin_fallback(
            y, sr, settings, min_duration=settings.min_note_length_ms / 1000.0
        )
    elif not notes and settings.allow_pyin_fallback:
        # basic-pitch запустился, но ничего не нашёл — пробуем pyin.
        try:
            fallback_notes = _pyin_fallback(
                y, sr, settings, min_duration=settings.min_note_length_ms / 1000.0
            )
            if fallback_notes:
                notes = fallback_notes
                warnings.append(
                    "basic-pitch не нашёл нот; результат получен резервным pyin."
                )
        except Exception:
            pass

    if not notes:
        raise RuntimeError(
            "Ноты не найдены. Попробуйте другой фрагмент, включите Demucs "
            "или понизьте пороги распознавания."
        )

    progress("Сохранение MIDI", 0.92)
    midi_path = (
        cache_dir
        / "transcriptions"
        / (
            f"{_sha256_file(audio_path)[:16]}_"
            f"{settings.min_pitch}-{settings.max_pitch}.mid"
        )
    )
    _write_midi(notes, bpm=bpm, path=midi_path)

    progress("Готово", 1.0)
    return Transcript(
        notes=notes,
        duration=duration,
        sample_rate=sr,
        estimated_bpm=bpm,
        midi_path=str(midi_path),
        source_path=str(source_path),
        stem_path=str(stem_path) if stem_path else None,
        warnings=warnings,
    )


def transcribe_bytes(
    data: bytes,
    filename: str = "upload.wav",
    settings: TranscribeSettings | None = None,
    progress: ProgressCallback | None = None,
) -> Transcript:
    """Удобно для Streamlit: сохраняет байты во временную папку."""

    suffix = Path(filename).suffix.lower() or ".wav"
    work_dir = Path(tempfile.gettempdir()) / "ukulele_tabs_ai"
    work_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:16]
    path = work_dir / f"{digest}{suffix}"
    if not path.exists() or path.stat().st_size != len(data):
        path.write_bytes(data)
    settings = settings or TranscribeSettings()
    settings.cache_dir = str(Path(settings.cache_dir).resolve())
    return transcribe(path, settings=settings, progress=progress)
