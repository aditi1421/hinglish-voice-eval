# Vāk-Parīkṣā (वाक् परीक्षा) — Indian Code-Switching Voice AI Evaluation

> Can you build a Hinglish voice agent that actually works? This benchmark answers that question.

## Why This Exists

India has over 400 million Hinglish speakers. Voice agent platforms — Cartesia Line, Google CCAI, Amazon Lex — are racing to capture Indian enterprise verticals like healthcare and BFSI. But "supporting Hindi" and "handling real professional Hinglish" are vastly different problems.

A lawyer doesn't speak pure Hindi or pure English. They say:
> *"Respondent ne Section 482 ke under quash petition file ki hai lekin High Court ne stay de diya"*

A doctor doesn't either:
> *"CT scan normal hai lekin headache persist karta hai toh neurologist ko dikhao"*

Voice agents need the full loop — user speaks (STT) → agent reasons (LLM) → agent responds (TTS). If STT can't accurately transcribe "Section 482" or "levothyroxine" from Hinglish speech, the entire agent pipeline breaks. The LLM receives garbage, and the response is useless.

No public benchmark tests for this. This framework fills that gap.

## Key Findings

We tested **130 Hinglish test cases** across legal, healthcare, and general professional domains. Same Cartesia TTS audio (Arushi Hinglish voice) was fed to three STT engines — Cartesia's ink-whisper, Deepgram Nova-3, and OpenAI Whisper large-v3-turbo (open source, run locally).

### STT Comparison: 3-Way Benchmark

**Word Error Rate (lower = better):**

| Domain | Ink-Whisper | Deepgram Nova-3 | Whisper Turbo |
|--------|-----------|----------------|--------------|
| General | 69.1% | **54.4%** | 85.2% |
| Legal | **67.9%** | 61.7% | 77.6% |
| Healthcare | 79.0% | **67.8%** | 89.7% |
| **Overall** | 72.5% | **62.4%** | 84.0% |

**Domain Term Survival Rate (higher = better):**

| Domain | Ink-Whisper | Deepgram Nova-3 | Whisper Turbo |
|--------|-----------|----------------|--------------|
| General | 74.6% | **86.4%** | 39.0% |
| Legal | **72.5%** | 68.0% | 58.8% |
| Healthcare | 65.5% | **72.4%** | 41.4% |
| **Overall** | 70.3% | **74.6%** | 46.7% |

**All three STT engines fail at professional Hinglish. The best result (Deepgram, 62.4% WER) still means nearly two-thirds of words are wrong. OpenAI Whisper — the most widely used open-source STT — loses over half of all domain terms.**

### How Each STT Breaks

Each engine fails in a fundamentally different way:

**Ink-Whisper** (Cartesia) — "translate everything to English"
- Converts Hindi to English: "Aapka" → "your", "hai" → "is", "karo" → "do"
- Preserves English domain terms well (levothyroxine, quash petition survive)
- Aggressively deletes Hindi function words (106 deletions in general, 183 in healthcare)
- Result: readable English, but all Hindi context is erased

**Deepgram Nova-3** — "mixed Devanagari + Roman script"
- Outputs: "आपका blood pressure थोड़ा high है एक सौ चालीस over नब्बे"
- Keeps almost every word (only 8 deletions in general)
- But converts numbers to Hindi words: "482" → "चार सौ बयासी", "140" → "एक सौ चालीस"
- Result: more complete, but Section 482 becomes Section चार सौ बयासी — useless for a legal agent

**OpenAI Whisper Turbo** (open source) — "hallucinate and guess"
- Worst overall performance (84% WER), loses over half of domain terms
- `base` model literally hallucinated: produced "Skin ! Skin ! Skin !" for a healthcare sentence
- `turbo` is better but still mangles most Hindi and many domain terms
- Result: unreliable for any production use case

### Dangerous Failures

| Original | Ink-Whisper heard | Deepgram heard | Why it matters |
|----------|------------------|----------------|----------------|
| Section **307** IPC | Section **360** IPC | Section **तीन सौ साठ** IPC | 307 = attempted murder. 360 = kidnapping. Wrong charge. |
| **FIR** mein | **I will do** | (dropped) | FIR is a legal document. "I will do" is meaningless. |
| **levothyroxine** 50 mcg | **levothyroxine** 50-mogeroz | **पचास मांग** | Drug name mangled → wrong prescription risk |
| **quash petition** | **cross-proclaimed position** (generic voice) | **underquash petition** | Legal term destroyed with wrong TTS voice |
| **stay** de diya | **given** it | **stay** दे दिया | Legal "stay" ≠ common word "given". Deepgram wins here. |

### The TTS Side Works

Cartesia's Arushi (Hinglish Speaker) voice produces natural-sounding code-switched audio. The TTS is not the bottleneck — the STT is. This matters for voice agent platforms because:

1. TTS quality determines if the *user* understands the *agent* → working
2. STT quality determines if the *agent* understands the *user* → broken

### What This Means for Indian Voice Agents

No Indian enterprise can ship a reliable professional Hinglish voice agent today:
- A legal voice agent that hears "Section 360" when the user said "Section 307" is a liability
- A healthcare voice agent that can't transcribe medication names is dangerous
- A BFSI voice agent that converts account numbers to Hindi words is useless

The opportunity: build an STT model with native Hinglish code-switching support — not "Hindi mode" or "English mode" but actual bilingual understanding. Cartesia's SSM architecture could be well-suited for this, since SSMs can model the continuous language-switching patterns that attention-based models (Whisper) struggle with.

## Quick Start

```bash
# Clone
git clone https://github.com/aditi1421/hinglish-voice-eval.git
cd hinglish-voice-eval

# Install (requires Python 3.11+ and uv)
uv sync

# Run evaluation with mock provider (no API keys needed)
uv run python evaluate.py --provider mock --dataset all --output results/

# Run with Cartesia
export CARTESIA_API_KEY=your_key_here
uv run python evaluate.py --provider cartesia --dataset all --output results/

# Run with Deepgram (uses Cartesia TTS + Deepgram STT)
export CARTESIA_API_KEY=your_key_here
export DEEPGRAM_API_KEY=your_key_here
uv run python evaluate.py --provider deepgram --dataset all --output results/

# Launch dashboard
uv run streamlit run dashboard.py
```

## Dataset

130 hand-crafted test cases across three domains:

| Domain | Cases | Description |
|--------|-------|-------------|
| Legal | 50 | Court proceedings, client consultations, FIR/chargesheet language, bail hearings, IPC sections |
| Healthcare | 50 | Doctor-patient dialogue, caregiver instructions, medical history, prescriptions, lab results |
| General | 30 | Office meetings, IT support, customer service — everyday professional Hinglish |

Each test case includes:
- Natural Hinglish text (how people actually talk, not textbook Hindi)
- Annotated domain-specific terms (Section 482, angioplasty, metformin)
- Code-switch point indices (where language transitions occur)
- Difficulty rating and contextual notes

## How It Works

The benchmark simulates a voice agent conversation turn:

```
"Respondent ne Section 482 ke under     →  Cartesia TTS  →  Audio  →  STT Engine  →  "Respondent has section
 quash petition file ki hai"               (Arushi voice)              (ink-whisper     482 under quash petition
                                                                        or Deepgram)     file, but..."

                                                                                              ↓
                                                                              Compare with original text
                                                                              Measure domain term survival
                                                                              Classify error patterns
```

This round-trip is what happens every turn in a voice agent pipeline. If the STT corrupts domain terms, the LLM receives bad input and the entire conversation breaks.

## Metrics

- **Word Error Rate (WER)**: Overall transcription accuracy (lower = better)
- **Domain Term WER**: Accuracy specifically for legal/medical terminology
- **Domain Term Survival Rate**: % of specialized terms that survive the round-trip
- **Error Taxonomy**: Substitutions vs deletions vs insertions, broken down by STT engine
- **Code-Switch Density Correlation**: Whether more language switches = more errors

## Project Structure

```
vak-pariksha/
├── data/                              # 130 test cases (legal, healthcare, general)
├── src/
│   ├── dataset.py                     # Dataset loading and validation
│   ├── tts_roundtrip.py               # TTS→STT round-trip evaluation
│   ├── domain_accuracy.py             # Domain-specific accuracy analysis
│   ├── prosody_analysis.py            # Audio prosody analysis (optional)
│   ├── report_generator.py            # Auto-generated analysis report
│   ├── utils.py                       # WER calculation, text normalization
│   └── providers/
│       ├── base.py                    # Provider interface
│       ├── mock_provider.py           # Mock with realistic error patterns
│       ├── cartesia_provider.py       # Cartesia Sonic TTS + ink-whisper STT
│       └── deepgram_provider.py       # Cartesia TTS + Deepgram Nova-3 STT
├── evaluate.py                        # Main CLI
├── dashboard.py                       # Streamlit visualization
├── tests/                             # Test suite (51 tests)
├── results/                           # Evaluation output (gitignored)
└── report/                            # Generated analysis reports
```

## Methodology

See [METHODOLOGY.md](METHODOLOGY.md) for the full methodology explanation.

## Adding a New Provider

Implement the `TTSSTTProvider` interface in `src/providers/`:

```python
from src.providers.base import TTSSTTProvider

class MyProvider(TTSSTTProvider):
    @property
    def name(self) -> str:
        return "my-provider"

    def synthesize(self, text: str, output_path: Path) -> Path:
        # Your TTS implementation
        ...

    def transcribe(self, audio_path: Path) -> str:
        # Your STT implementation
        ...
```

Then register it in `evaluate.py`'s `_get_provider()` function.

## Adding Test Cases

Add entries to the JSON files in `data/`. Each test case requires:

```json
{
  "id": "legal_051",
  "text": "Your Hinglish text here",
  "domain": "legal",
  "languages": ["hi", "en"],
  "domain_terms": ["specific", "terms", "to", "track"],
  "code_switch_points": [0, 3, 5],
  "difficulty": "medium",
  "notes": "Context about this test case"
}
```

## Contributing

1. Fork the repo
2. Add test cases or providers
3. Run `uv run pytest` to verify
4. Submit a PR

## License

MIT
