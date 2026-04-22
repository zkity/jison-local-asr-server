"""
Standalone local HTTP ASR server (FastAPI + Qwen3-ASR).

Run:
  uv run uvicorn server:app --host 127.0.0.1 --port 8787

Optional auth:
  export ASR_TOKEN=your-secret
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from qwen_asr import Qwen3ASRModel

_model: Qwen3ASRModel | None = None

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


def _build_transcription_json(result) -> dict:
    sentences = _group_into_sentences(result.text, result.time_stamps)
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
                "text": result.text,
                "sentences": rows,
            }
        ]
    }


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
        results = model.transcribe(audio=path, language=lang, return_time_stamps=True)
        if not results:
            raise ValueError("No transcription result")
        return _build_transcription_json(results[0])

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
