"""Синтез табулатуры в WAV на базе алгоритма Карплуса-Стронга.

Каждая нота — это щипок струны: короткий шумовой импульс, пропущенный через
линию задержки с усредняющим фильтром. Такой синтез дешёвый, не требует
SoundFont и хорошо имитирует нейлоновые струны укулеле.
"""

from __future__ import annotations

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from .models import TabNote, midi_to_hz
from .ukulele_mapper import UKULELE_STRINGS

# Панорама физических струн: G — левее, A — правее.
_STRING_PAN = (-0.32, -0.11, 0.11, 0.32)


@dataclass
class SynthSettings:
    sample_rate: int = 44100
    damping: float = 0.996  # коэффициент затухания линии задержки
    brightness: float = 0.55  # 0 = глухо, 1 = звонко
    strum_ms: float = 10.0  # задержка между струнами при «бое»
    velocity: float = 0.85
    stereo: bool = True

    def validate(self) -> None:
        self.damping = float(np.clip(self.damping, 0.90, 0.9995))
        self.brightness = float(np.clip(self.brightness, 0.0, 1.0))
        self.strum_ms = float(np.clip(self.strum_ms, 0.0, 80.0))
        self.velocity = float(np.clip(self.velocity, 0.05, 1.5))


@dataclass
class SynthResult:
    samples: np.ndarray  # shape (n,) или (n, 2), float32
    sample_rate: int
    duration: float
    wav_bytes: bytes

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.wav_bytes)
        return path


def _pluck(
    freq: float,
    duration: float,
    sample_rate: int,
    damping: float,
    brightness: float,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Одна щипковая нота (моно)."""

    delay = max(2, int(round(sample_rate / freq - 0.5)))
    n_samples = max(delay + 4, int(round((duration + 0.18) * sample_rate)))

    # Возбуждение: шум, сглаженный в зависимости от «яркости».
    noise = rng.uniform(-1.0, 1.0, delay).astype(np.float64)
    smoothing = 1 + int(round((1.0 - brightness) * 10))
    if smoothing > 1:
        noise = np.convolve(noise, np.ones(smoothing) / smoothing, mode="same")
    # Позиция щипка: вычитаем задержанную копию — убирает часть гармоник.
    pick = max(1, int(delay * 0.18))
    noise[pick:] -= 0.7 * noise[:-pick]
    noise -= noise.mean()
    if not np.any(noise):
        noise = rng.uniform(-1.0, 1.0, delay)

    excitation = np.zeros(n_samples, dtype=np.float64)
    excitation[:delay] = noise

    # y[n] = g * 0.5 * (y[n-N] + y[n-N-1])  ->  IIR-фильтр.
    a = np.zeros(delay + 2, dtype=np.float64)
    a[0] = 1.0
    a[delay] = -0.5 * damping
    a[delay + 1] = -0.5 * damping
    y = lfilter([1.0], a, excitation, axis=-1)

    # Убираем постоянную составляющую.
    sos = butter(2, 55.0, btype="highpass", fs=sample_rate, output="sos")
    y = sosfilt(sos, y)

    # Мягкое затухание в конце, чтобы не было щелчка.
    fade_len = min(len(y), int(0.12 * sample_rate))
    if fade_len > 1:
        y[-fade_len:] *= np.linspace(1.0, 0.0, fade_len) ** 1.5
    attack = min(len(y), int(0.002 * sample_rate))
    if attack > 1:
        y[:attack] *= np.linspace(0.0, 1.0, attack)

    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak) * amplitude


def _pan_gains(pan: float) -> tuple[float, float]:
    angle = (pan + 1.0) * math.pi / 4.0
    return math.cos(angle), math.sin(angle)


def render_notes(
    notes: Sequence[TabNote],
    bpm: float,
    settings: SynthSettings | None = None,
    tail_seconds: float = 0.5,
    seed: int = 7,
) -> SynthResult:
    """Рендерит ноты табулатуры в WAV с учётом темпа."""

    settings = settings or SynthSettings()
    settings.validate()
    if bpm <= 0:
        raise ValueError("bpm должен быть > 0")
    if not notes:
        raise ValueError("Нет нот для синтеза")

    sr = settings.sample_rate
    seconds_per_beat = 60.0 / bpm
    rng = np.random.default_rng(seed)

    # Смещение щипка внутри «аккорда»: от G к A, как при бое вниз.
    by_beat: dict[float, list[TabNote]] = {}
    for note in notes:
        by_beat.setdefault(round(note.beat, 6), []).append(note)
    strum_offsets: dict[int, float] = {}
    for idx, note in enumerate(notes):
        group = by_beat[round(note.beat, 6)]
        physical_order = sorted({n.string for n in group})
        order_idx = physical_order.index(note.string)
        strum_offsets[id(note)] = (
            order_idx * settings.strum_ms / 1000.0 if len(group) > 1 else 0.0
        )

    rendered: list[tuple[float, np.ndarray, str]] = []
    end_time = 0.0
    for note in notes:
        start = note.beat * seconds_per_beat + strum_offsets.get(id(note), 0.0)
        sounding = float(np.clip(note.duration_beats * seconds_per_beat, 0.18, 5.0))
        amp = (0.35 + 0.65 * float(np.clip(note.amplitude, 0.0, 1.0))) * settings.velocity / 4.0
        wave_data = _pluck(
            freq=midi_to_hz(note.pitch),
            duration=sounding,
            sample_rate=sr,
            damping=settings.damping,
            brightness=settings.brightness,
            amplitude=amp,
            rng=rng,
        )
        rendered.append((start, wave_data, note.string))
        end_time = max(end_time, start + len(wave_data) / sr)

    total = int(math.ceil((end_time + tail_seconds) * sr))
    if settings.stereo:
        mix = np.zeros((total, 2), dtype=np.float64)
    else:
        mix = np.zeros(total, dtype=np.float64)

    for start, wave_data, string_idx in rendered:
        offset = int(round(start * sr))
        if offset >= total:
            continue
        chunk = wave_data[: max(0, total - offset)]
        if settings.stereo:
            left, right = _pan_gains(_STRING_PAN[string_idx])
            mix[offset : offset + len(chunk), 0] += chunk * left
            mix[offset : offset + len(chunk), 1] += chunk * right
        else:
            mix[offset : offset + len(chunk)] += chunk

    # Мягкая нормализация и ограничение пиков.
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = mix / peak * 0.92
    mix = np.tanh(mix * 1.15) / math.tanh(1.15)

    fade = min(len(mix), int(0.02 * sr))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        if settings.stereo:
            mix[:fade] *= ramp[:, None]
            mix[-fade:] *= ramp[::-1, None]
        else:
            mix[:fade] *= ramp
            mix[-fade:] *= ramp[::-1]

    samples = mix.astype(np.float32)
    wav_bytes = _to_wav_bytes(samples, sr)
    return SynthResult(
        samples=samples,
        sample_rate=sr,
        duration=len(samples) / sr,
        wav_bytes=wav_bytes,
    )


def _to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """16-bit PCM WAV без зависимости от soundfile."""

    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(2 if pcm.ndim == 2 else 1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def render_to_file(
    notes: Sequence[TabNote],
    bpm: float,
    path: str | Path,
    settings: SynthSettings | None = None,
) -> Path:
    result = render_notes(notes, bpm=bpm, settings=settings)
    return result.save(path)


def notes_to_midi_bytes(notes: Sequence[TabNote], bpm: float) -> bytes | None:
    """Экспорт табулатуры в MIDI (если установлен pretty_midi)."""

    try:
        import pretty_midi
    except Exception:  # pragma: no cover - pretty_midi идёт с basic-pitch
        return None

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    instrument = pretty_midi.Instrument(program=24, name="Ukulele")  # nylon guitar
    spb = 60.0 / bpm
    for note in notes:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(note.amplitude, 0.2, 1.0) * 110),
                pitch=int(note.pitch),
                start=float(note.beat * spb),
                end=float((note.beat + max(note.duration_beats, 0.1)) * spb),
            )
        )
    pm.instruments.append(instrument)
    buffer = io.BytesIO()
    pm.write(buffer)
    return buffer.getvalue()
