"""Deepgram Nova-3 STT provider.

Uses Cartesia TTS for audio generation, Deepgram for transcription.
Requires DEEPGRAM_API_KEY environment variable.
"""

import logging
import os
import time
from pathlib import Path

import httpx

from .base import TTSSTTProvider

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
BACKOFF_BASE = 2.0


class DeepgramProvider(TTSSTTProvider):
    """Cartesia TTS + Deepgram Nova-3 STT provider.

    Uses Cartesia for speech generation (same audio as cartesia provider)
    and Deepgram Nova-3 for transcription, enabling direct comparison.
    """

    def __init__(self, cartesia_voice_id: str = "95d51f79-c397-46f9-b49a-23763d3eaa2d") -> None:
        self._deepgram_key = os.environ.get("DEEPGRAM_API_KEY", "")
        if not self._deepgram_key:
            raise ValueError("DEEPGRAM_API_KEY environment variable is required")

        # Reuse Cartesia for TTS
        cartesia_key = os.environ.get("CARTESIA_API_KEY", "")
        if not cartesia_key:
            raise ValueError("CARTESIA_API_KEY environment variable is required (for TTS)")

        import cartesia
        self._cartesia = cartesia.Cartesia(api_key=cartesia_key)
        self._voice_id = cartesia_voice_id

        self._http = httpx.Client(timeout=60.0)

    @property
    def name(self) -> str:
        return "deepgram"

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Generate speech using Cartesia TTS (same audio for fair comparison)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if audio already exists from a previous Cartesia run
        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path

        for attempt in range(MAX_RETRIES):
            try:
                audio_iter = self._cartesia.tts.bytes(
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
                audio_bytes = b"".join(audio_iter)
                output_path.write_bytes(audio_bytes)
                return output_path
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"TTS error (attempt {attempt + 1}): {e}")
                    time.sleep(BACKOFF_BASE)
                    continue
                raise

        return output_path

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe audio using Deepgram Nova-3."""
        audio_bytes = audio_path.read_bytes()

        for attempt in range(MAX_RETRIES):
            try:
                response = self._http.post(
                    "https://api.deepgram.com/v1/listen?language=hi&model=nova-3",
                    headers={"Authorization": f"Token {self._deepgram_key}"},
                    content=audio_bytes,
                )
                response.raise_for_status()
                result = response.json()
                return result["results"]["channels"][0]["alternatives"][0]["transcript"]

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429 and attempt < MAX_RETRIES - 1:
                    wait = BACKOFF_BASE ** (attempt + 1)
                    logger.warning(f"Rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                raise
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"STT error (attempt {attempt + 1}): {e}")
                    time.sleep(BACKOFF_BASE)
                    continue
                raise

        return ""

    def close(self) -> None:
        if hasattr(self, "_http"):
            self._http.close()
