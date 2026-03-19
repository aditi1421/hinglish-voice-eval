"""OpenAI Whisper STT provider (local, no API calls).

Uses Cartesia TTS for audio generation, local Whisper for transcription.
Requires: openai-whisper, ffmpeg
"""

import logging
import os
from pathlib import Path

from .base import TTSSTTProvider

logger = logging.getLogger(__name__)


class WhisperProvider(TTSSTTProvider):
    """Cartesia TTS + local OpenAI Whisper STT provider."""

    def __init__(
        self,
        model_size: str = "large-v3",
        cartesia_voice_id: str = "95d51f79-c397-46f9-b49a-23763d3eaa2d",
    ) -> None:
        self._model_size = model_size
        self._model = None  # Lazy load

        cartesia_key = os.environ.get("CARTESIA_API_KEY", "")
        if not cartesia_key:
            raise ValueError("CARTESIA_API_KEY environment variable is required (for TTS)")

        import cartesia
        self._cartesia = cartesia.Cartesia(api_key=cartesia_key)
        self._voice_id = cartesia_voice_id

    def _get_model(self):
        """Lazy-load Whisper model (large-v3 is ~3GB)."""
        if self._model is None:
            import whisper
            logger.info(f"Loading Whisper {self._model_size} model...")
            self._model = whisper.load_model(self._model_size)
            logger.info("Whisper model loaded.")
        return self._model

    @property
    def name(self) -> str:
        return f"whisper-{self._model_size}"

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Reuse existing Cartesia TTS audio if available."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path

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

    def transcribe(self, audio_path: Path) -> str:
        """Transcribe audio using local Whisper model."""
        model = self._get_model()
        result = model.transcribe(str(audio_path))
        return result["text"].strip()
