"""Mock provider for testing without external API calls.

Simulates realistic TTS→STT round-trip errors:
- Domain terms are more likely to be corrupted
- Code-switch boundaries introduce errors
- Common Hinglish phonetic confusions are simulated
"""

import random
import struct
import wave
from pathlib import Path

from .base import TTSSTTProvider

# Realistic error patterns observed in voice AI systems processing Hinglish
SUBSTITUTION_MAP: dict[str, list[str]] = {
    # Legal terms that get misheard
    "quash": ["cash", "squash", "crush"],
    "petition": ["position", "partition"],
    "bail": ["bell", "bill", "bale"],
    "cognizance": ["recognizance", "cognizant"],
    "adjournment": ["adjustment", "adornment"],
    "affidavit": ["after david", "affidavid"],
    "suo motu": ["so moto", "su motu"],
    "vakalatnama": ["waqalatnama", "vakalt nama"],
    "chargesheet": ["charge sheet", "chargeseet"],
    "challan": ["channel", "chalan"],
    "pairvi": ["parvi", "pervi"],
    "arbitration": ["arbitrition", "arbi tration"],
    # Medical terms that get misheard
    "angioplasty": ["angio plasty", "angioplasti"],
    "levothyroxine": ["levo thyroxine", "levothyroxin"],
    "cholecystectomy": ["cole cyst ectomy", "cholecystectomi"],
    "metformin": ["metforming", "met formin"],
    "physiotherapy": ["physio therapy", "physiotherapi"],
    "nebulizer": ["nebuliser", "nebu lizer"],
    "creatinine": ["creatinin", "creatine"],
    "bilirubin": ["billy rubin", "bili rubin"],
    "laparoscopic": ["laproscopic", "laparo scopic"],
    "valproate": ["val proate", "valproat"],
    # Hindi words that get corrupted by English-biased models
    "zaroori": ["zaruri", "jaroori"],
    "chahiye": ["chahie", "chaiye"],
    "padega": ["padega", "padaga"],
    "zaroorat": ["zarurat", "jaroorat"],
    "isliye": ["is liye", "islye"],
}

# Words likely to be dropped entirely
DROP_CANDIDATES = {
    "hai", "ke", "ka", "ki", "mein", "ko", "se", "pe",
    "aur", "lekin", "toh", "abhi", "bhi", "tak",
}


class MockProvider(TTSSTTProvider):
    """Simulates voice AI with realistic Hinglish error patterns.

    Args:
        error_rate: Base probability of any word being corrupted (0.0 to 1.0).
        domain_error_multiplier: How much more likely domain terms are to be corrupted.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        error_rate: float = 0.12,
        domain_error_multiplier: float = 2.5,
        seed: int = 42,
    ) -> None:
        self._error_rate = error_rate
        self._domain_error_multiplier = domain_error_multiplier
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        return "mock"

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Generate a silent WAV file (mock TTS)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_rate = 16000
        duration_sec = max(1.0, len(text.split()) * 0.3)
        n_samples = int(sample_rate * duration_sec)

        with wave.open(str(output_path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            # Write silence (zeros)
            wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))

        return output_path

    def transcribe(self, audio_path: Path, original_text: str = "", domain_terms: list[str] | None = None) -> str:
        """Simulate STT transcription with realistic errors.

        The mock uses the original text and injects errors to simulate
        real-world TTS→STT round-trip degradation.
        """
        if not original_text:
            return ""

        domain_terms = domain_terms or []
        domain_terms_lower = {t.lower() for t in domain_terms}
        words = original_text.split()
        result_words: list[str] = []

        for i, word in enumerate(words):
            word_lower = word.lower().strip(".,;:!?")

            # Check if this word is part of a domain term
            is_domain = any(word_lower in dt.lower().split() for dt in domain_terms)

            # Calculate error probability for this word
            p = self._error_rate
            if is_domain:
                p *= self._domain_error_multiplier

            if self._rng.random() < p:
                # Apply an error
                error_type = self._rng.choices(
                    ["substitution", "deletion", "insertion"],
                    weights=[0.55, 0.30, 0.15],
                )[0]

                if error_type == "substitution" and word_lower in SUBSTITUTION_MAP:
                    replacement = self._rng.choice(SUBSTITUTION_MAP[word_lower])
                    result_words.append(replacement)
                elif error_type == "deletion" and word_lower in DROP_CANDIDATES:
                    continue  # Drop the word
                elif error_type == "deletion" and len(word) > 4:
                    continue  # Drop longer words occasionally
                elif error_type == "insertion":
                    result_words.append(word)
                    # Insert a filler word
                    fillers = ["the", "uh", "a", "and"]
                    result_words.append(self._rng.choice(fillers))
                else:
                    # Generic character-level corruption
                    corrupted = self._corrupt_word(word)
                    result_words.append(corrupted)
            else:
                result_words.append(word)

        return " ".join(result_words)

    def _corrupt_word(self, word: str) -> str:
        """Apply character-level corruption to a word."""
        if len(word) <= 2:
            return word

        chars = list(word)
        idx = self._rng.randint(1, len(chars) - 1)
        mutation = self._rng.choice(["swap", "drop", "duplicate"])

        if mutation == "swap" and idx < len(chars) - 1:
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        elif mutation == "drop":
            chars.pop(idx)
        elif mutation == "duplicate":
            chars.insert(idx, chars[idx])

        return "".join(chars)
