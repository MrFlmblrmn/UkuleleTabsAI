from __future__ import annotations

import io
import wave

import numpy as np
import pretty_midi
import pytest

from modules.models import TabNote
from modules.synth import SynthSettings, notes_to_midi_bytes, render_notes


def make_note(pitch=69, fret=0, string=3, beat=0.0, duration=1.0, amplitude=1.0):
    return TabNote(
        pitch=pitch,
        string=string,
        fret=fret,
        start=beat * 0.6,
        end=(beat + duration) * 0.6,
        amplitude=amplitude,
        beat=beat,
        duration_beats=duration,
    )


def test_render_produces_valid_stereo_wav():
    result = render_notes([make_note()], bpm=100)
    assert result.wav_bytes.startswith(b"RIFF")
    assert result.duration > 1.0
    with wave.open(io.BytesIO(result.wav_bytes)) as wav:
        assert wav.getframerate() == 44100
        assert wav.getnchannels() == 2
        assert wav.getsampwidth() == 2
    assert result.samples.ndim == 2
    assert np.max(np.abs(result.samples)) > 0.5


def test_mono_mode():
    result = render_notes(
        [make_note()], bpm=100, settings=SynthSettings(stereo=False)
    )
    assert result.samples.ndim == 1
    with wave.open(io.BytesIO(result.wav_bytes)) as wav:
        assert wav.getnchannels() == 1


def test_tempo_changes_duration():
    notes = [make_note(beat=i, duration=0.5) for i in range(8)]
    slow = render_notes(notes, bpm=60)
    fast = render_notes(notes, bpm=120)
    assert slow.duration > fast.duration * 1.5


def test_fundamental_frequency_is_close():
    result = render_notes(
        [make_note(pitch=69, duration=2.0)],
        bpm=100,
        settings=SynthSettings(stereo=False, damping=0.998),
    )
    samples = result.samples.astype(np.float64)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), 1 / result.sample_rate)
    peak = freqs[np.argmax(spectrum)]
    assert abs(peak - 440.0) < 12.0


def test_empty_notes_rejected():
    with pytest.raises(ValueError):
        render_notes([], bpm=100)


def test_midi_export_is_valid():
    notes = [make_note(beat=0), make_note(pitch=72, fret=3, beat=1)]
    payload = notes_to_midi_bytes(notes, bpm=100)
    assert payload is not None and payload.startswith(b"MThd")
    midi = pretty_midi.PrettyMIDI(io.BytesIO(payload))
    assert len(midi.instruments) == 1
    assert len(midi.instruments[0].notes) == 2
    assert {n.pitch for n in midi.instruments[0].notes} == {69, 72}
