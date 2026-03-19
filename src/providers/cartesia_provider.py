"""Cartesia Sonic TTS + STT provider using the official SDK.

Requires CARTESIA_API_KEY environment variable.
"""

import logging
import os
import time
import wave
from pathlib import Path

import cartesia

from .base import TTSSTTProvider

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
BACKOFF_BASE = 2.0


class CartesiaProvider(TTSSTTProvider):
    """Cartesia TTS + STT round-trip provider using the official Python SDK."""

    def __init__(self, voice_id: str = "95d51f79-c397-46f9-b49a-23763d3eaa2d") -> None:
        self._api_key = os.environ.get("CARTESIA_API_KEY", "")
        if not self._api_key:
            raise ValueError("CARTESIA_API_KEY environment variable is required")
        self._voice_id = voice_id
        self._client = cartesia.Cartesia(api_key=self._api_key)

    @property
    def name(self) -> str:
        return "cartesia"

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Generate speech using Cartesia TTS SDK (tts.bytes)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(MAX_RETRIES):
            try:
                audio_iter = self._client.tts.bytes(
                    model_id="sonic",
                    transcript=text,
                    voice={"mode": "id", "id": self._voice_id},
                    output_format={
                        "container": "wav",
                        "encoding": "pcm_s16le",
                        "sample_rate": 16000,
                    },
                    language="hi",
                )
                # Collect all bytes from the iterator
                audio_bytes = b"".join(audio_iter)
                output_path.write_bytes(audio_bytes)
                return output_path

            except cartesia.RateLimitError:
                if attempt < MAX_RETRIES - 1:
                    wait = BACKOFF_BASE ** (attempt + 1)
                    logger.warning(f"Rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                raise
            except cartesia.APIError as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"API error (attempt {attempt + 1}): {e}")
                    time.sleep(BACKOFF_BASE)
                    continue
                raise

        return output_path

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe audio using Cartesia STT SDK (stt.transcribe)."""
        for attempt in range(MAX_RETRIES):
            try:
                with open(audio_path, "rb") as f:
                    response = self._client.stt.transcribe(
                        file=f,
                        model="ink-whisper",
                    )
                # Extract text from response
                return getattr(response, "text", "") or getattr(response, "transcript", "") or ""

            except cartesia.RateLimitError:
                if attempt < MAX_RETRIES - 1:
                    wait = BACKOFF_BASE ** (attempt + 1)
                    logger.warning(f"Rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                raise
            except cartesia.APIError as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"API error (attempt {attempt + 1}): {e}")
                    time.sleep(BACKOFF_BASE)
                    continue
                raise

        return ""

    def close(self) -> None:
        """Close the client."""
        if hasattr(self, "_client"):
            self._client.close()
