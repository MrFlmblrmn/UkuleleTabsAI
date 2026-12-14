from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("basic_pitch")

from modules.transcriber import (  # noqa: E402
    TranscribeSettings,
    _resolve_basic_pitch_model_path,
    transcribe,
)
from modules.ukulele_mapper import map_to_tab  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "assets" / "demo_ukulele.wav"


def test_basic_pitch_model_backend_is_available():
    path = _resolve_basic_pitch_model_path()
    assert path.exists()
    assert path.suffix in {".tflite", ".onnx"} or path.is_dir()


@pytest.mark.slow
def test_transcribe_demo_end_to_end():
    if not DEMO.exists():
        pytest.skip("Демо-файл не сгенерирован: python scripts/make_demo.py")

    settings = TranscribeSettings(
        use_demucs=False,
        onset_threshold=0.5,
        frame_threshold=0.35,
        min_note_length_ms=90,
        min_pitch=60,
        max_pitch=84,
    )
    transcript = transcribe(DEMO, settings)

    assert transcript.note_count > 20
    assert transcript.estimated_bpm >= 60
    assert transcript.duration > 10
    assert transcript.midi_path and Path(transcript.midi_path).exists()

    starts = [n.start for n in transcript.notes]
    assert starts == sorted(starts)
    for note in transcript.notes:
        assert 60 <= note.pitch <= 84
        assert note.end > note.start

    tab = map_to_tab(transcript.notes, bpm=transcript.estimated_bpm, grid=4)
    assert tab.notes
    assert tab.bars >= 1
    assert len(tab.ascii_tab.splitlines()) >= 4


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("RUN_DEMUCS_TESTS") != "1",
    reason="Demucs-тест тяжёлый; включите RUN_DEMUCS_TESTS=1",
)
def test_demucs_separation():
    if not DEMO.exists():
        pytest.skip("Демо-файл не сгенерирован")
    settings = TranscribeSettings(
        use_demucs=True,
        demucs_stem="other",
        demucs_device="auto",
        min_note_length_ms=90,
    )
    transcript = transcribe(DEMO, settings)
    assert transcript.stem_path
    assert Path(transcript.stem_path).exists()
    assert transcript.note_count > 0
