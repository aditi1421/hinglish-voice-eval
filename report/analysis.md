# Vāk-Parīkṣā — Evaluation Report

**Provider:** deepgram  
**Dataset:** all  
**Total test cases:** 130

## Executive Summary

- Overall mean WER: **62.4%**
- General Hinglish baseline WER: **54.4%**
- Legal Hinglish WER: **61.7%**
  - Delta from general baseline: **+7.3%**
- Healthcare Hinglish WER: **67.8%**
  - Delta from general baseline: **+13.4%**
- Domain term survival rate: **74.6%**

## Results by Domain

### General

| Metric | Value |
|--------|-------|
| Test cases | 30 |
| Mean WER | 54.4% |
| Mean domain term WER | 13.8% |
| Domain term survival rate | 86.4% |
| Terms tested | 118 |
| Terms survived | 102 |
| Terms missed | 16 |

### Legal

| Metric | Value |
|--------|-------|
| Test cases | 50 |
| Mean WER | 61.7% |
| Mean domain term WER | 33.2% |
| Domain term survival rate | 68.0% |
| Terms tested | 153 |
| Terms survived | 104 |
| Terms missed | 49 |

### Healthcare

| Metric | Value |
|--------|-------|
| Test cases | 50 |
| Mean WER | 67.8% |
| Mean domain term WER | 27.4% |
| Domain term survival rate | 72.4% |
| Terms tested | 174 |
| Terms survived | 126 |
| Terms missed | 48 |

## Domain Term Analysis

### Most Frequently Failed Legal Terms

| Term | Failure Count |
|------|---------------|
| Section 482 | 1 |
| Writ petition | 1 |
| Article 226 | 1 |
| State of Maharashtra | 1 |
| Honourable Court | 1 |
| interim stay | 1 |
| FIR | 1 |
| Section 302 | 1 |
| 307 IPC | 1 |
| Appeal | 1 |

### Most Frequently Failed Healthcare Terms

| Term | Failure Count |
|------|---------------|
| 500mg | 2 |
| 140 over 90 | 1 |
| Sugar level | 1 |
| Wound dressing | 1 |
| Walking frame | 1 |
| angioplasty | 1 |
| levothyroxine | 1 |
| 50 mcg | 1 |
| Knee replacement | 1 |
| Platelets count | 1 |

## Error Type Distribution

| Domain | Substitutions | Deletions | Insertions |
|--------|---------------|-----------|------------|
| General | 185 | 8 | 3 |
| Legal | 335 | 17 | 17 |
| Healthcare | 405 | 22 | 29 |
| Overall | 925 | 47 | 49 |

## Code-Switch Point Analysis

- **Low Switch Density**: 19 cases, mean WER: 75.4%
- **Medium Switch Density**: 96 cases, mean WER: 61.7%
- **High Switch Density**: 15 cases, mean WER: 50.0%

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
