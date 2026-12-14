"""Ukulele Tab AI — локальное веб-приложение.

Загрузите MP3/WAV, при необходимости отделите инструментал Demucs, получите
табулатуру для укулеле GCEA и послушайте синтезированный предпросмотр.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from modules.models import TabNote, midi_to_name
from modules.synth import SynthSettings, notes_to_midi_bytes, render_notes
from modules.transcriber import TranscribeSettings, transcribe_bytes
from modules.ukulele_mapper import UKULELE_STRINGS, map_to_tab

ROOT = Path(__file__).resolve().parent
DEMO_PATH = ROOT / "assets" / "demo_ukulele.wav"

st.set_page_config(
    page_title="Ukulele Tab AI",
    page_icon="🎸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem;}
    div[data-testid="stMetricValue"] {font-size: 1.45rem;}
    code {font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Кэшируемые обёртки (не кэшируем объекты с обратными вызовами)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=32)
def build_tab(notes_data: tuple, bpm: float, grid: int, max_notes: int, max_bars: int):
    from modules.models import NoteEvent

    notes = [
        NoteEvent(start=s, end=e, pitch=p, amplitude=a, source=src)
        for (s, e, p, a, src) in notes_data
    ]
    return map_to_tab(
        notes,
        bpm=bpm,
        grid=grid,
        max_notes=max_notes,
        max_bars=max_bars,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def build_audio(
    tab_rows: tuple,
    bpm: float,
    sample_rate: int,
    damping: float,
    brightness: float,
    strum_ms: float,
    velocity: float,
    stereo: bool,
) -> bytes:
    notes = [
        TabNote(
            pitch=p,
            string=s,
            fret=f,
            start=0.0,
            end=0.0,
            amplitude=a,
            beat=b,
            duration_beats=d,
        )
        for (p, s, f, a, b, d) in tab_rows
    ]
    settings = SynthSettings(
        sample_rate=sample_rate,
        damping=damping,
        brightness=brightness,
        strum_ms=strum_ms,
        velocity=velocity,
        stereo=stereo,
    )
    return render_notes(notes, bpm=bpm, settings=settings).wav_bytes


def notes_signature(notes) -> tuple:
    return tuple(
        (round(n.start, 4), round(n.end, 4), n.pitch, round(n.amplitude, 4), n.source)
        for n in notes
    )


def tab_signature(notes) -> tuple:
    return tuple(
        (
            n.pitch,
            n.string,
            n.fret,
            round(n.amplitude, 3),
            round(n.beat, 4),
            round(n.duration_beats, 4),
        )
        for n in notes
    )


def audio_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    return {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
    }.get(ext, "audio/wav")


# ---------------------------------------------------------------------------
# Состояние
# ---------------------------------------------------------------------------

for key, value in {
    "bpm": 100,
    "grid": 4,
    "max_notes": 4,
    "max_bars": 64,
    "demo_loaded": False,
    "transcript": None,
    "transcript_source": None,
    "transcript_sig": None,
    "source_sig": None,
}.items():
    st.session_state.setdefault(key, value)

if st.session_state.pop("_apply_estimated_bpm", None) is not None:
    st.session_state["bpm"] = int(st.session_state.pop("_estimated_bpm_value", 100))


def reset_result() -> None:
    st.session_state["transcript"] = None
    st.session_state["transcript_source"] = None
    st.session_state["transcript_sig"] = None


# ---------------------------------------------------------------------------
# Боковая панель
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🎸 Ukulele Tab AI")
    st.caption("Аудио → ноты → удобная табулатура → звук")

    with st.expander("1️⃣ Распознавание", expanded=True):
        use_demucs = st.checkbox(
            "Разделять дорожки (Demucs)",
            value=False,
            help="Убирает вокал, ударные и бас. Первый запуск скачает веса модели "
            "и может занять несколько минут.",
        )
        stem_label = st.selectbox(
            "Что оставить",
            ["Инструментал (other)", "Вокал (vocals)", "Инструментал + вокал"],
            index=0,
            disabled=not use_demucs,
        )
        stem_map = {
            "Инструментал (other)": "other",
            "Вокал (vocals)": "vocals",
            "Инструментал + вокал": "melody",
        }
        device_label = st.selectbox(
            "Устройство Demucs",
            ["auto", "cuda", "cpu"],
            index=0,
            disabled=not use_demucs,
            help="auto выберет CUDA, если доступна.",
        )
        onset_threshold = st.slider(
            "Порог атаки (onset)", 0.1, 0.95, 0.5, 0.05,
            help="Ниже — больше тихих нот, выше — только уверенные атаки.",
        )
        frame_threshold = st.slider(
            "Порог кадра (frame)", 0.05, 0.9, 0.3, 0.05,
            help="Определяет, когда нота считается звучащей.",
        )
        min_note_ms = st.slider(
            "Минимальная длительность ноты, мс", 30, 400, 80, 10
        )
        pitch_range = st.select_slider(
            "Диапазон распознавания",
            options=list(range(55, 91)),
            value=(60, 84),
            format_func=midi_to_name,
            help="По умолчанию C4–C6: открытые струны и 15 ладов укулеле.",
        )
        harmonic_filter = st.checkbox(
            "Убирать тихие октавные призвуки",
            value=False,
            help="Помогает против гармоник basic-pitch, но может убрать реальные октавы.",
        )
        pyin_fallback = st.checkbox(
            "Резервный декодер pyin", value=True,
            help="Если basic-pitch не сработает, будет использован монодекодер librosa.",
        )

    with st.expander("2️⃣ Табулатура", expanded=True):
        st.slider(
            "Темп табулатуры, BPM", 40, 220, key="bpm",
            help="Влияет на ритмическую сетку и скорость предпросмотра.",
        )
        st.selectbox(
            "Ритмическая сетка",
            [2, 4, 8],
            key="grid",
            format_func=lambda g: {2: "1/8", 4: "1/16", 8: "1/32"}[g],
        )
        st.slider(
            "Максимум нот в аккорде", 1, 4, key="max_notes",
            help="На укулеле четыре струны, поэтому не больше 4.",
        )
        st.number_input(
            "Максимум тактов в табулатуре", 8, 512, key="max_bars", step=8
        )

    with st.expander("3️⃣ Синтез", expanded=False):
        sample_rate = st.selectbox("Частота дискретизации", [44100, 48000], index=0)
        damping = st.slider(
            "Затухание струны", 0.950, 0.999, 0.996, 0.001,
            help="Ближе к 1 — дольше звенит.",
        )
        brightness = st.slider("Яркость щипка", 0.0, 1.0, 0.55, 0.05)
        strum_ms = st.slider(
            "Задержка боя между струнами, мс", 0.0, 30.0, 10.0, 1.0
        )
        velocity = st.slider("Громкость синтеза", 0.2, 1.4, 0.85, 0.05)
        stereo = st.checkbox("Стерео (струны разнесены по панораме)", value=True)

    st.divider()
    st.caption(
        "basic-pitch (Spotify) · Demucs · Karplus–Strong\n\n"
        "Строй GCEA High-G · лады 0–15 · Python 3.10"
    )

transcribe_settings = TranscribeSettings(
    use_demucs=use_demucs,
    demucs_stem=stem_map[stem_label],
    demucs_device=device_label,
    onset_threshold=onset_threshold,
    frame_threshold=frame_threshold,
    min_note_length_ms=float(min_note_ms),
    min_pitch=int(pitch_range[0]),
    max_pitch=int(pitch_range[1]),
    harmonic_filter=harmonic_filter,
    allow_pyin_fallback=pyin_fallback,
    cache_dir=str(ROOT / ".cache"),
)

transcribe_sig = (
    use_demucs,
    stem_map[stem_label],
    device_label,
    round(onset_threshold, 3),
    round(frame_threshold, 3),
    min_note_ms,
    int(pitch_range[0]),
    int(pitch_range[1]),
    harmonic_filter,
    pyin_fallback,
)

synth_sig = (
    sample_rate,
    round(damping, 4),
    round(brightness, 3),
    round(strum_ms, 2),
    round(velocity, 3),
    stereo,
)


# ---------------------------------------------------------------------------
# Исходный файл
# ---------------------------------------------------------------------------

st.title("Укулеле-табулатура из аудио")
st.markdown(
    "Загрузите инструментальный **MP3/WAV** — приложение распознает ноты, "
    "подберёт удобные струны и лады для строя **GCEA (High-G)** и синтезирует "
    "предпросмотр, чтобы сравнить с оригиналом."
)

up_col, demo_col = st.columns([4, 1])
with up_col:
    uploaded = st.file_uploader(
        "Аудиофайл",
        type=["mp3", "wav", "flac", "ogg"],
        help="Лучше всего работают чистые инструментальные записи или соло.",
        label_visibility="collapsed",
    )
with demo_col:
    if st.button("🎧 Демо", width="stretch"):
        if DEMO_PATH.exists():
            st.session_state["demo_loaded"] = True
            reset_result()
        else:
            st.error("Демо-файл не найден. Запустите `python scripts/make_demo.py`.")

source_bytes: bytes | None = None
source_name = ""
if uploaded is not None:
    source_bytes = uploaded.getvalue()
    source_name = uploaded.name
    st.session_state["demo_loaded"] = False
elif st.session_state["demo_loaded"] and DEMO_PATH.exists():
    source_bytes = DEMO_PATH.read_bytes()
    source_name = "demo_ukulele.wav"
    st.info("Загружено демо: простая мелодия с аккордами укулеле. Можно заменить своим файлом.")

if source_bytes is None:
    st.markdown("---")
    st.markdown(
        "**Как пользоваться**\n\n"
        "1. Загрузите аудио или нажмите «Демо».\n"
        "2. Настройте распознавание слева и нажмите **Распознать ноты**.\n"
        "3. Получите ASCII-табулатуру, скачайте `.txt` и послушайте синтез.\n"
        "4. Регулируйте темп и удобство аппликатуры, не запуская распознавание заново."
    )
    st.stop()

source_sig = hashlib.sha256(source_bytes).hexdigest()[:16] + ":" + source_name
if st.session_state["source_sig"] != source_sig:
    st.session_state["source_sig"] = source_sig
    reset_result()

st.audio(source_bytes, format=audio_mime(source_name))

left, right = st.columns([1, 2])
with left:
    recognize = st.button(
        "🚀 Распознать ноты", type="primary", width="stretch"
    )
with right:
    st.caption(
        "Распознавание не запускается при каждом изменении темпа: табулатура "
        "пересчитывается мгновенно из уже найденных нот."
    )

stale = (
    st.session_state["transcript"] is not None
    and st.session_state["transcript_sig"] != transcribe_sig
)
if stale:
    st.warning(
        "Настройки распознавания изменились. Нажмите **Распознать ноты**, "
        "чтобы применить их к аудио."
    )

if recognize:
    with st.status("Распознаю аудио…", expanded=True) as status:

        def report(stage: str, pct: float) -> None:
            status.update(label=f"{stage} ({int(pct * 100)}%)")

        try:
            transcript = transcribe_bytes(
                source_bytes,
                filename=source_name,
                settings=transcribe_settings,
                progress=report,
            )
            st.session_state["transcript"] = transcript
            st.session_state["transcript_source"] = source_name
            st.session_state["transcript_sig"] = transcribe_sig
            status.update(label="Готово!", state="complete", expanded=False)
            st.session_state["_apply_estimated_bpm"] = True
            st.session_state["_estimated_bpm_value"] = int(round(transcript.estimated_bpm))
            st.rerun()
        except Exception as exc:
            status.update(label="Не удалось распознать", state="error", expanded=True)
            st.exception(exc)

transcript = st.session_state["transcript"]
if transcript is None:
    st.stop()

st.success(
    f"Распознано **{transcript.note_count}** нот за {transcript.duration:.1f} с. "
    f"Автоопределённый темп: **{transcript.estimated_bpm:g} BPM**."
)

for warning in transcript.warnings:
    st.warning(warning)

# ---------------------------------------------------------------------------
# Табулатура
# ---------------------------------------------------------------------------

bpm = float(st.session_state["bpm"])
grid = int(st.session_state["grid"])
tab = build_tab(
    notes_signature(transcript.notes),
    bpm=bpm,
    grid=grid,
    max_notes=int(st.session_state["max_notes"]),
    max_bars=int(st.session_state["max_bars"]),
)

for warning in tab.warnings:
    st.info(warning)

metric_cols = st.columns(4)
metric_cols[0].metric("Нот в табулатуре", len(tab.notes))
metric_cols[1].metric("Тактов", tab.bars)
metric_cols[2].metric("Темп", f"{bpm:g} BPM")
metric_cols[3].metric("Длительность", f"{transcript.duration:.0f} с")

tabs = st.tabs(["🎼 Табулатура", "🔊 Прослушать", "📋 Ноты", "⚙️ Диагностика"])

with tabs[0]:
    st.code(tab.ascii_tab, language="text")
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "⬇️ Скачать табулатуру (.txt)",
            data=tab.ascii_tab.encode("utf-8"),
            file_name=f"{Path(source_name).stem}_ukulele_tab.txt",
            mime="text/plain",
            width="stretch",
        )
    with dl_col2:
        midi_bytes = notes_to_midi_bytes(tab.notes, bpm=bpm)
        if midi_bytes is not None:
            st.download_button(
                "⬇️ Скачать табулатуру (.mid)",
                data=midi_bytes,
                file_name=f"{Path(source_name).stem}_ukulele_tab.mid",
                mime="audio/midi",
                width="stretch",
            )
    st.caption(
        "Струны сверху вниз: A · E · C · G. Цифра — лад, `0` — открытая струна. "
        "Ноты, выходящие за диапазон укулеле, автоматически сдвинуты на октаву."
    )

with tabs[1]:
    audio_col1, audio_col2 = st.columns(2)
    with audio_col1:
        st.subheader("Оригинал")
        st.audio(source_bytes, format=audio_mime(source_name))
        if transcript.stem_path and Path(transcript.stem_path).exists():
            st.markdown("**Дорожка после Demucs**")
            st.audio(Path(transcript.stem_path).read_bytes())

    with audio_col2:
        st.subheader("Синтез по табулатуре")
        try:
            wav_bytes = build_audio(
                tab_signature(tab.notes),
                bpm=bpm,
                sample_rate=sample_rate,
                damping=damping,
                brightness=brightness,
                strum_ms=strum_ms,
                velocity=velocity,
                stereo=stereo,
            )
            st.audio(wav_bytes, format="audio/wav")
            st.download_button(
                "⬇️ Скачать синтез (.wav)",
                data=wav_bytes,
                file_name=f"{Path(source_name).stem}_ukulele_preview.wav",
                mime="audio/wav",
                width="stretch",
            )
            st.caption(
                "Измените темп или параметры синтеза слева — звук пересоберётся "
                "автоматически."
            )
        except Exception as exc:
            st.error(f"Синтез не удался: {exc}")

with tabs[2]:
    source_label = transcript.notes[0].source if transcript.notes else "—"
    rows = [
        {
            "Время, с": round(n.start, 2),
            "Нота": midi_to_name(n.pitch),
            "Струна": UKULELE_STRINGS[n.string].name,
            "Лад": n.fret,
            "Длительность, с": round(max(n.end - n.start, 0.0), 2),
            "Амплитуда": round(n.amplitude, 2),
            "Источник": source_label,
        }
        for n in tab.notes
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Ноты после сдвига октав и подбора аппликатуры — именно они звучат "
        "в табулатуре и синтезе."
    )

with tabs[3]:
    st.markdown(
        f"""
**Файл:** `{source_name}`  
**Длительность:** {transcript.duration:.2f} с  
**Sample rate анализа:** {transcript.sample_rate} Гц  
**Оценка темпа:** {transcript.estimated_bpm:g} BPM  
**Нот после фильтрации:** {transcript.note_count}  
**Demucs:** {transcript.stem_path or "выключен"}  
**MIDI транскрибации:** `{transcript.midi_path}`
"""
    )
    if transcript.midi_path and Path(transcript.midi_path).exists():
        st.download_button(
            "⬇️ Скачать MIDI транскрибации",
            data=Path(transcript.midi_path).read_bytes(),
            file_name=f"{Path(source_name).stem}_transcription.mid",
            mime="audio/midi",
        )
    if transcript.warnings:
        st.markdown("**Предупреждения**")
        for warning in transcript.warnings:
            st.write("- " + warning)
    st.markdown(
        """
**Ограничения метода**

- basic-pitch — нейросетевая модель, она ошибается на плотных миксах, реверберации
  и ударных. Для лучшего результата используйте Demucs и инструментальные фрагменты.
- Табулатура квантуется по выбранной сетке; при неверном темпе ритм будет выглядеть
  «рваным». Подберите BPM вручную.
- Аппликатура оптимизируется эвристикой (открытые струны, низкие лады, плавные
  переходы), а не физической моделью руки.
"""
    )

st.divider()
st.caption(
    "Локальное приложение: аудио не покидает ваш компьютер. "
    "basic-pitch © Spotify, Demucs © Meta, синтез — Karplus–Strong."
)
