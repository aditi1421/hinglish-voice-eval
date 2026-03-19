"""Prosody analysis for code-switch boundaries in TTS audio.

Analyzes pitch contours and pause patterns around code-switch points.
This module is optional — it requires librosa and real (non-silent) audio.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ProsodyMetrics:
    """Prosody analysis metrics for a single audio file."""

    test_id: str
    audio_duration_sec: float = 0.0
    mean_pitch_hz: float = 0.0
    pitch_std_hz: float = 0.0
    num_pauses: int = 0
    mean_pause_duration_sec: float = 0.0
    pitch_reset_count: int = 0
    smoothness_score: float = 0.0  # 0.0 (robotic) to 1.0 (natural)


@dataclass
class ProsodyAnalysis:
    """Aggregate prosody analysis results."""

    metrics: list[ProsodyMetrics] = field(default_factory=list)
    mean_smoothness: float = 0.0


def analyze_prosody(audio_path: Path, test_id: str = "") -> ProsodyMetrics:
    """Analyze prosody of a single audio file.

    Returns basic pitch and pause metrics. For silent/mock audio,
    returns zero metrics gracefully.
    """
    try:
        import librosa
    except ImportError:
        logger.warning("librosa not available, skipping prosody analysis")
        return ProsodyMetrics(test_id=test_id)

    if not audio_path.exists():
        return ProsodyMetrics(test_id=test_id)

    try:
        y, sr = librosa.load(str(audio_path), sr=16000)
    except Exception:
        logger.warning(f"Could not load audio: {audio_path}")
        return ProsodyMetrics(test_id=test_id)

    duration = len(y) / sr

    # Check if audio is silent (mock provider)
    if np.max(np.abs(y)) < 0.001:
        return ProsodyMetrics(test_id=test_id, audio_duration_sec=duration)

    # Extract pitch (F0) using pyin
    f0, voiced_flag, _ = librosa.pyin(y, fmin=75, fmax=600, sr=sr)
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])

    if len(voiced_f0) == 0:
        return ProsodyMetrics(test_id=test_id, audio_duration_sec=duration)

    mean_pitch = float(np.mean(voiced_f0))
    pitch_std = float(np.std(voiced_f0))

    # Detect pauses (unvoiced segments > 150ms)
    frame_length = len(f0)
    hop_sec = duration / frame_length if frame_length > 0 else 0.01
    pause_threshold = int(0.15 / hop_sec) if hop_sec > 0 else 15

    pauses: list[float] = []
    current_pause = 0
    for is_voiced in (voiced_flag if voiced_flag is not None else []):
        if not is_voiced:
            current_pause += 1
        else:
            if current_pause >= pause_threshold:
                pauses.append(current_pause * hop_sec)
            current_pause = 0

    # Detect pitch resets (sudden drops > 50Hz between frames)
    pitch_diffs = np.abs(np.diff(voiced_f0))
    pitch_resets = int(np.sum(pitch_diffs > 50))

    # Smoothness score: fewer resets and smaller pitch std = smoother
    max_resets = max(10, pitch_resets)
    smoothness = max(0.0, 1.0 - (pitch_resets / max_resets) - (pitch_std / 200.0))
    smoothness = min(1.0, max(0.0, smoothness))

    return ProsodyMetrics(
        test_id=test_id,
        audio_duration_sec=duration,
        mean_pitch_hz=mean_pitch,
        pitch_std_hz=pitch_std,
        num_pauses=len(pauses),
        mean_pause_duration_sec=sum(pauses) / len(pauses) if pauses else 0.0,
        pitch_reset_count=pitch_resets,
        smoothness_score=smoothness,
    )


def analyze_prosody_batch(audio_dir: Path, test_ids: list[str]) -> ProsodyAnalysis:
    """Analyze prosody for a batch of audio files."""
    all_metrics: list[ProsodyMetrics] = []

    for test_id in test_ids:
        audio_path = audio_dir / f"{test_id}.wav"
        metrics = analyze_prosody(audio_path, test_id)
        all_metrics.append(metrics)

    smoothness_scores = [m.smoothness_score for m in all_metrics if m.audio_duration_sec > 0]
    mean_smooth = sum(smoothness_scores) / len(smoothness_scores) if smoothness_scores else 0.0

    return ProsodyAnalysis(metrics=all_metrics, mean_smoothness=mean_smooth)
