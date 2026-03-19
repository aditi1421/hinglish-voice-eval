# Vāk-Parīkṣā — Evaluation Report

**Provider:** whisper-turbo  
**Dataset:** all  
**Total test cases:** 130

## Executive Summary

- Overall mean WER: **84.0%**
- General Hinglish baseline WER: **85.2%**
- Legal Hinglish WER: **77.6%**
  - Delta from general baseline: **-7.6%**
- Healthcare Hinglish WER: **89.7%**
  - Delta from general baseline: **+4.6%**
- Domain term survival rate: **46.7%**

## Results by Domain

### General

| Metric | Value |
|--------|-------|
| Test cases | 30 |
| Mean WER | 85.2% |
| Mean domain term WER | 63.5% |
| Domain term survival rate | 39.0% |
| Terms tested | 118 |
| Terms survived | 46 |
| Terms missed | 72 |

### Legal

| Metric | Value |
|--------|-------|
| Test cases | 50 |
| Mean WER | 77.6% |
| Mean domain term WER | 44.5% |
| Domain term survival rate | 58.8% |
| Terms tested | 153 |
| Terms survived | 90 |
| Terms missed | 63 |

### Healthcare

| Metric | Value |
|--------|-------|
| Test cases | 50 |
| Mean WER | 89.7% |
| Mean domain term WER | 58.4% |
| Domain term survival rate | 41.4% |
| Terms tested | 174 |
| Terms survived | 72 |
| Terms missed | 102 |

## Domain Term Analysis

### Most Frequently Failed Legal Terms

| Term | Failure Count |
|------|---------------|
| Writ petition | 1 |
| Article 226 | 1 |
| State of Maharashtra | 1 |
| Honourable Court | 1 |
| FIR | 1 |
| Section 302 | 1 |
| 307 IPC | 1 |
| Section 13B | 1 |
| Consumer forum | 1 |
| compensation | 1 |

### Most Frequently Failed Healthcare Terms

| Term | Failure Count |
|------|---------------|
| insulin | 2 |
| dose | 2 |
| 500mg | 2 |
| 140 over 90 | 1 |
| weakness | 1 |
| stroke | 1 |
| recovery | 1 |
| Sugar level | 1 |
| fasting | 1 |
| Discharge | 1 |

## Error Type Distribution

| Domain | Substitutions | Deletions | Insertions |
|--------|---------------|-----------|------------|
| General | 259 | 30 | 17 |
| Legal | 365 | 64 | 34 |
| Healthcare | 498 | 45 | 56 |
| Overall | 1122 | 139 | 107 |

## Code-Switch Point Analysis

- **Low Switch Density**: 19 cases, mean WER: 87.5%
- **Medium Switch Density**: 96 cases, mean WER: 84.8%
- **High Switch Density**: 15 cases, mean WER: 74.6%

## Recommendations

1. **Domain-specific pronunciation dictionaries**: Add frequently failed terms to custom pronunciation lexicons.
2. **Code-switch aware training**: Fine-tune models on real Hinglish code-switching data, especially at language boundaries.
3. **Domain adaptation**: Create domain-specific voice AI profiles for legal and healthcare verticals.
4. **Evaluation benchmarks**: Adopt this framework as a standard benchmark for Indian enterprise voice AI.

## Limitations

- Dataset of 130 test cases is small; results are indicative, not statistically definitive.
- Mock provider simulates but does not replicate real TTS/STT behavior.
- Prosody analysis requires real (non-silent) audio from actual TTS providers.
- Single evaluation run; production benchmarks should average over multiple runs.
- Code-switch point annotations are approximate.
