"""
Standalone local HTTP ASR server (FastAPI + Qwen3-ASR).

Run:
  uv run uvicorn server:app --host 127.0.0.1 --port 8787

Optional auth:
  export ASR_TOKEN=your-secret

Optional raw model output logging (off by default):
  export ASR_RAW_LOG=1
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import (
    SAMPLE_RATE,
    normalize_audio_input,
    split_audio_into_chunks,
)

_model: Qwen3ASRModel | None = None
_LOG_DIR = Path(__file__).resolve().parent / "log"

# Long-audio chunking: 70s window, ~60s effective advance, sentence boundary preferred.
CHUNK_WINDOW_SEC = 70.0
CHUNK_TARGET_SEC = 60.0
CHUNK_FALLBACK_SEARCH_SEC = 5.0
MIN_ADVANCE_SEC = 5.0
_COMMIT_TIME_EPS = 0.05

_ALL_PUNCTUATION = set("。！？，、；：…!?,;:.")
_COMMA = set("，,")


def _segment_from_forced_align_item(item):
    text = getattr(item, "text", None)
    start = getattr(item, "start_time", None)
    end = getattr(item, "end_time", None)
    if text is None or start is None or end is None:
        return None
    return float(start), float(end), str(text)


def _group_into_sentences(full_text, time_stamps, short_threshold=6, merge_max_chars=20):
    segments = []
    for item in time_stamps:
        parsed = _segment_from_forced_align_item(item)
        if parsed:
            segments.append(parsed)

    raw_clauses = []
    buf = ""
    for ch in full_text:
        buf += ch
        if ch in _ALL_PUNCTUATION:
            raw_clauses.append(buf)
            buf = ""
    if buf.strip():
        raw_clauses.append(buf)

    seg_idx = 0
    clauses: list[tuple[float, float, str, str]] = []
    for clause_text in raw_clauses:
        pure = "".join(
            ch for ch in clause_text if ch not in _ALL_PUNCTUATION and not ch.isspace()
        )
        if not pure:
            continue

        clause_start = None
        clause_end = None
        chars_matched = 0
        while chars_matched < len(pure) and seg_idx < len(segments):
            s, e, t = segments[seg_idx]
            if clause_start is None:
                clause_start = s
            clause_end = e
            chars_matched += len(t)
            seg_idx += 1

        if clause_start is not None:
            stripped = clause_text.strip()
            trailing = stripped[-1] if stripped and stripped[-1] in _ALL_PUNCTUATION else ""
            clauses.append((clause_start, clause_end, stripped, trailing))

    sentences: list[tuple[float, float, str]] = []
    i = 0
    while i < len(clauses):
        s, e, t, sep = clauses[i]
        if (
            i + 1 < len(clauses)
            and len(t) < short_threshold
            and sep in _COMMA
            and len(t) + len(clauses[i + 1][2]) <= merge_max_chars
        ):
            e = clauses[i + 1][1]
            t += clauses[i + 1][2]
            i += 2
        else:
            i += 1
        if t.strip():
            sentences.append((s, e, t.rstrip("".join(_ALL_PUNCTUATION))))
    return sentences


def _safe_time_range(start: float, end: float):
    if end < start:
        start, end = end, start
    if end == start:
        end = start + 0.2
    return start, end


def _load_model() -> Qwen3ASRModel:
    global _model
    if _model is not None:
        return _model

    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    _model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=1,
        max_new_tokens=512,
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=dict(
            dtype=dtype,
            device_map=device,
        ),
    )
    return _model


def _verify_token(authorization: str | None) -> None:
    expected = os.environ.get("ASR_TOKEN", "").strip()
    if not expected:
        return
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _iter_time_stamp_items(time_stamps):
    if time_stamps is None:
        return []
    items = getattr(time_stamps, "items", time_stamps)
    return items


def _raw_model_log_enabled() -> bool:
    return os.environ.get("ASR_RAW_LOG", "").strip().lower() in ("1", "true", "yes", "on")


def _log_raw_model_result(filename: str, result) -> None:
    if not _raw_model_log_enabled():
        return
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^\w\-.]", "_", Path(filename).stem)[:80] or "audio"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = _LOG_DIR / f"{ts}_{safe_stem}.json"
        payload = {
            "filename": filename,
            "language": result.language,
            "text": result.text,
            "time_stamps": [
                {
                    "text": item.text,
                    "start_time": item.start_time,
                    "end_time": item.end_time,
                }
                for item in _iter_time_stamp_items(result.time_stamps)
            ],
        }
        log_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


def _build_transcription_json_from_sentences(full_text: str, sentences: list[tuple[float, float, str]]) -> dict:
    rows: list[dict] = []
    for start, end, text in sentences:
        s, e = _safe_time_range(start, end)
        rows.append(
            {
                "begin_time": int(s * 1000),
                "end_time": int(e * 1000),
                "text": text,
                "words": None,
            }
        )
    return {
        "transcripts": [
            {
                "channel_id": 0,
                "text": full_text,
                "sentences": rows,
            }
        ]
    }


def _text_before_sec(result, commit_sec: float) -> str:
    parts: list[str] = []
    for item in _iter_time_stamp_items(result.time_stamps):
        if float(item.end_time) <= commit_sec + _COMMIT_TIME_EPS:
            parts.append(str(item.text))
    return "".join(parts)


def _find_sentence_commit_sec(result, window_sec: float) -> float | None:
    sentences = _group_into_sentences(result.text, result.time_stamps)
    if not sentences:
        return None
    _, last_end, _ = sentences[-1]
    if last_end < MIN_ADVANCE_SEC:
        return None
    if len(sentences) == 1 and last_end >= window_sec - 1.5:
        return None
    return min(float(last_end), window_sec)


def _energy_commit_sec(window_wav: np.ndarray, window_sec: float) -> float:
    if window_sec <= CHUNK_TARGET_SEC:
        return window_sec
    parts = split_audio_into_chunks(
        wav=window_wav,
        sr=SAMPLE_RATE,
        max_chunk_sec=CHUNK_TARGET_SEC,
        search_expand_sec=CHUNK_FALLBACK_SEARCH_SEC,
    )
    return len(parts[0][0]) / float(SAMPLE_RATE)


def _resolve_commit_point(
    window_wav: np.ndarray,
    window_sec: float,
    result,
    absolute_start_sec: float,
    filename: str,
    *,
    is_final_window: bool,
) -> tuple[float, bool]:
    if is_final_window:
        return window_sec, False

    commit_rel = _find_sentence_commit_sec(result, window_sec)
    if commit_rel is not None:
        return commit_rel, False

    commit_rel = _energy_commit_sec(window_wav, window_sec)
    print(
        f"[asr-chunk] fallback energy split for {filename!r}: "
        f"no sentence boundary in window {absolute_start_sec:.2f}s-"
        f"{absolute_start_sec + window_sec:.2f}s, "
        f"commit at {absolute_start_sec + commit_rel:.2f}s",
        flush=True,
    )
    return commit_rel, True


def _commit_chunk_result(
    result,
    commit_rel: float,
    absolute_start_sec: float,
) -> list[tuple[float, float, str]]:
    chunk_sentences = _group_into_sentences(result.text, result.time_stamps)
    committed = [
        (s, e, t)
        for s, e, t in chunk_sentences
        if e <= commit_rel + _COMMIT_TIME_EPS
    ]
    if committed:
        return [
            (absolute_start_sec + s, absolute_start_sec + e, t)
            for s, e, t in committed
        ]

    partial = _text_before_sec(result, commit_rel)
    if partial.strip():
        return [(absolute_start_sec, absolute_start_sec + commit_rel, partial)]
    return []


def _transcribe_long_audio(
    model: Qwen3ASRModel,
    wav: np.ndarray,
    language: str | None,
    filename: str,
) -> dict:
    total_sec = len(wav) / float(SAMPLE_RATE)
    pos_sec = 0.0
    merged_sentences: list[tuple[float, float, str]] = []
    text_parts: list[str] = []
    chunk_idx = 0

    while pos_sec < total_sec - 1e-6:
        remaining = total_sec - pos_sec
        window_sec = min(CHUNK_WINDOW_SEC, remaining)
        is_final_window = window_sec >= remaining - 1e-6
        start_sample = int(pos_sec * SAMPLE_RATE)
        end_sample = int((pos_sec + window_sec) * SAMPLE_RATE)
        window_wav = wav[start_sample:end_sample]

        results = model.transcribe(
            audio=(window_wav, SAMPLE_RATE),
            language=language,
            return_time_stamps=True,
        )
        if not results:
            raise ValueError("No transcription result")
        result = results[0]
        _log_raw_model_result(f"{filename}#chunk{chunk_idx}", result)

        commit_rel, _ = _resolve_commit_point(
            window_wav,
            window_sec,
            result,
            pos_sec,
            filename,
            is_final_window=is_final_window,
        )
        if commit_rel <= 1e-6:
            commit_rel = min(window_sec, max(MIN_ADVANCE_SEC, remaining))
            print(
                f"[asr-chunk] forced advance for {filename!r} at {pos_sec:.2f}s "
                f"by {commit_rel:.2f}s to avoid stalling",
                flush=True,
            )

        committed = _commit_chunk_result(result, commit_rel, pos_sec)
        for _, _, text in committed:
            text_parts.append(text)
        merged_sentences.extend(committed)

        pos_sec += commit_rel
        chunk_idx += 1

        if is_final_window and commit_rel >= window_sec - 1e-6:
            break

    return _build_transcription_json_from_sentences("".join(text_parts), merged_sentences)


def _build_transcription_json(result) -> dict:
    sentences = _group_into_sentences(result.text, result.time_stamps)
    return _build_transcription_json_from_sentences(result.text, sentences)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(_load_model)
    yield


app = FastAPI(title="jison-local-asr-server", lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True, "model_loaded": _model is not None}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str | None = None,
    authorization: str | None = Header(default=None),
):
    _verify_token(authorization)

    raw_name = file.filename or "audio"
    suffix = Path(raw_name).suffix or ".bin"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        path = tmp.name

    def run_transcribe() -> dict:
        model = _load_model()
        lang = language if language else None
        wav = normalize_audio_input(path)
        total_sec = len(wav) / float(SAMPLE_RATE)

        if total_sec <= CHUNK_WINDOW_SEC:
            results = model.transcribe(
                audio=(wav, SAMPLE_RATE),
                language=lang,
                return_time_stamps=True,
            )
            if not results:
                raise ValueError("No transcription result")
            result = results[0]
            _log_raw_model_result(raw_name, result)
            return _build_transcription_json(result)

        return _transcribe_long_audio(model, wav, lang, raw_name)

    try:
        try:
            return await asyncio.to_thread(run_transcribe)
        except ValueError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
