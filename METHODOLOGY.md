# Methodology

## Objective

Evaluate how well current voice AI systems handle Hindi-English code-switching in professional Indian contexts, specifically legal proceedings and healthcare consultations.

## Research Questions

1. How does domain-specific Hinglish code-switching affect TTS→STT round-trip accuracy compared to general conversational Hinglish?
2. Which domain-specific terms are most likely to be lost or corrupted in the TTS→STT pipeline?
3. Do errors cluster at language transition boundaries (code-switch points)?
4. Is there a correlation between code-switch density and transcription error rate?

## Dataset Design

### Construction Principles

Test cases were manually crafted to reflect real-world speech patterns observed in Indian professional settings. The guiding principle was naturalism — text should sound like what a real lawyer, doctor, or office worker would actually say, not like a textbook exercise in Hindi or English.

### Domain Selection

**Legal (50 cases)**: Indian courts operate in a distinctive register where English legal terminology (bail, petition, Section 302, FIR) is embedded within Hindi conversational structure. Three sub-categories capture the range:
- Procedural language (20 cases): Court orders, filing language, hearing dialogue
- Client consultation (15 cases): Lawyer-client exchanges about case status and options
- Courtroom dialogue (15 cases): Arguments, cross-examination, procedural requests

**Healthcare (50 cases)**: Indian clinical settings similarly blend English medical terminology with Hindi patient communication. Three sub-categories:
- Doctor-patient dialogue (20 cases): Diagnoses, treatment plans, test results
- Caregiver instructions (15 cases): Post-discharge care, medication timing, emergency protocols
- Medical history narration (15 cases): Patient self-reports of conditions and medications

**General Hinglish (30 cases)**: Professional workplace conversation serving as the baseline. Covers office meetings, IT support, customer service, and project management — domains where code-switching is common but domain-specific terminology is minimal.

### Annotation Schema

Each test case is annotated with:
- **Domain terms**: Specialized vocabulary (legal or medical) whose preservation is critical for meaning
- **Code-switch points**: Word indices where the language transitions from Hindi to English or vice versa
- **Difficulty**: Easy (few switches, common terms), medium (moderate switching, some specialized terms), hard (dense switching, rare/complex terminology)

## Evaluation Pipeline

### TTS→STT Round-Trip

The core evaluation tests how well meaning is preserved through a complete voice AI pipeline:

1. **Text → Speech (TTS)**: The original Hinglish text is synthesized into audio using the provider's TTS engine
2. **Speech → Text (STT)**: The generated audio is transcribed back to text using the provider's STT engine
3. **Comparison**: The transcription is compared against the original text

This round-trip approach captures the compound error of both TTS and STT stages, which mirrors real-world voice assistant behavior where a user's spoken input is processed and a response is spoken back.

### Metrics

**Word Error Rate (WER)**: Computed using the `jiwer` library after text normalization (lowercase, punctuation removal, whitespace normalization). WER = (Substitutions + Deletions + Insertions) / Reference Length.

**Domain Term WER**: WER computed only on annotated domain-specific terms. This isolates the system's ability to handle specialized vocabulary from its general transcription accuracy.

**Domain Term Survival Rate**: The percentage of annotated domain terms that appear in the transcription. A binary measure — either the term survived the round-trip or it didn't.

**Error Taxonomy**: Classification of each error as:
- Substitution: A word was replaced with a different word
- Deletion: A word was dropped entirely
- Insertion: An extra word was added

**Code-Switch Density Correlation**: Test cases are bucketed by their code-switch density (switches per word) and mean WER is computed per bucket to test whether more frequent switching degrades accuracy.

### Text Normalization

Before WER computation, both reference and hypothesis texts are normalized:
- Convert to lowercase
- Remove punctuation (periods, commas, semicolons, etc.)
- Normalize whitespace to single spaces
- Standardize common abbreviations (Rs., Dr., etc.)

This prevents superficial formatting differences from inflating error rates.

## Provider Implementation

### Mock Provider

For development and baseline testing, a mock provider simulates realistic TTS→STT errors:
- Domain terms are corrupted at 2.5x the base error rate (reflecting real-world observation that specialized vocabulary is harder for voice AI)
- A curated substitution map captures common phonetic confusions (e.g., "quash" → "cash", "angioplasty" → "angio plasty")
- Hindi function words (hai, ke, ka, mein) are more likely to be deleted
- Error distribution follows a 55/30/15 split for substitution/deletion/insertion

### Cartesia Provider

For real-world evaluation, the Cartesia provider uses:
- Sonic TTS engine for speech synthesis (Hindi voice, 16kHz WAV output)
- Ink-Whisper STT engine for transcription
- Exponential backoff for rate limit handling
- Retry logic (3 attempts) for transient failures

## Limitations

1. **Dataset size**: 130 test cases provide indicative results but are not statistically definitive. A production benchmark would need 500+ cases per domain.

2. **Annotation subjectivity**: Code-switch point identification involves judgment calls, especially for loanwords that have been naturalized into Hindi (e.g., "hospital," "doctor").

3. **Single-speaker evaluation**: TTS evaluation uses a single voice per provider. Real-world accuracy varies by voice, accent, and speaking rate.

4. **Synthetic evaluation gap**: The mock provider simulates but does not replicate real TTS/STT behavior. Real provider evaluations are necessary for production conclusions.

5. **Temporal sensitivity**: Voice AI models are updated frequently. Results represent a point-in-time snapshot.

6. **No semantic evaluation**: WER measures surface-level text accuracy, not whether the meaning was preserved. A substitution of "quash" with "crush" has different semantic impact than "petition" with "position," but both count equally in WER.

## Reproducibility

All evaluation code is open source. To reproduce:
1. Install dependencies with `uv sync`
2. Run `python evaluate.py --provider mock --dataset all`
3. Results are saved to `results/` as JSON with full per-case detail
4. The report generator produces `report/analysis.md` automatically
