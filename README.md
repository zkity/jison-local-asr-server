# jison-local-asr-server

见声的本地ASR服务，基于 FastAPI + Qwen3-ASR。

## 特性

- 本地启动 HTTP 服务，默认 `127.0.0.1:8787`
- 首次启动自动加载 Qwen3-ASR 与对齐模型（后续请求复用）

## 环境要求

- Python 3.12+
- 推荐 macOS Apple Silicon（支持 MPS）；其他平台会回退到 CPU
- 安装 `uv`（https://docs.astral.sh/uv/）

## 安装

直接安装本项目依赖（已包含 `qwen-asr`）：

```bash
uv sync
```

说明：
- `qwen-asr` 包会随 `uv sync` 自动安装；
- 首次推理时会自动下载 `Qwen/Qwen3-ASR-1.7B` 与 `Qwen/Qwen3-ForcedAligner-0.6B` 权重；
- 如需手动预下载模型，可参考官方文档（Hugging Face 页面中的 Quickstart / Environment Setup）。

## 启动服务

```bash
uv run uvicorn server:app --host 127.0.0.1 --port 8787
```

首次启动会下载并加载模型，耗时较长，属于正常现象。

## 接口说明

### 健康检查

```bash
curl http://127.0.0.1:8787/health
```

返回示例：

```json
{"ok": true, "model_loaded": true}
```

### 转写接口

- 方法：`POST /transcribe`
- Content-Type：`multipart/form-data`
- 表单字段：
  - `file`：音频文件（二进制）
  - `language`：可选，例如 `Chinese`、`English`；不传则自动识别

示例：

```bash
curl -X POST "http://127.0.0.1:8787/transcribe" \
  -F "file=@/absolute/path/to/audio.mp3" \
  -F "language=Chinese"
```

返回结构示例（简化）：

```json
{
  "transcripts": [
    {
      "channel_id": 0,
      "text": "...",
      "sentences": [
        {"begin_time": 0, "end_time": 1520, "text": "...", "words": null}
      ]
    }
  ]
}
```