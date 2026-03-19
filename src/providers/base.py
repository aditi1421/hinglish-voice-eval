"""Base provider interface for TTS/STT services."""

from abc import ABC, abstractmethod
from pathlib import Path


class TTSSTTProvider(ABC):
    """Abstract base class for TTS + STT round-trip providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name used in results."""
        ...

    @abstractmethod
    def synthesize(self, text: str, output_path: Path) -> Path:
        """Convert text to speech and save audio file.

        Returns the path to the saved audio file.
        """
        ...

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str:
        """Convert audio file back to text.

        Returns the transcribed text.
        """
        ...
