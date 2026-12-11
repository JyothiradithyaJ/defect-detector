"""Hugging Face Spaces (Gradio SDK / CPU Basic) entrypoint serving web/dist + FastAPI /infer."""

from __future__ import annotations

import os
import uvicorn

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")

from server.app import app  # noqa: E402

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
