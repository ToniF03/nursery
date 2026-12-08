# Nursery OCR – Language Quality Audit

- **Samples:** 10,000
- **Template families:** 120
- **Unique texts:** 10,000
- **Findings:** 1,272
- **Affected samples:** 1,065

## Findings by severity
- **CRITICAL:** 0
- **ERROR:** 224
- **WARNING:** 960
- **INFO:** 88

## Findings by category
- **medical_semantics:** 499
- **temporal:** 378
- **grammar:** 228
- **orthography:** 167

## Families with most findings
- **nursing_03**: 164 findings across 84/84 samples
- **nursing_01**: 137 findings across 84/84 samples
- **nursing_14**: 129 findings across 83/83 samples
- **nursing_02**: 92 findings across 69/84 samples
- **nursing_20**: 46 findings across 46/83 samples
- **narrative_14**: 43 findings across 38/83 samples
- **patient_04**: 43 findings across 43/84 samples
- **medication_15**: 39 findings across 39/83 samples
- **laboratory_13**: 33 findings across 33/83 samples
- **laboratory_17**: 31 findings across 31/83 samples
- **laboratory_02**: 30 findings across 30/84 samples
- **laboratory_03**: 30 findings across 30/84 samples
- **laboratory_05**: 30 findings across 30/84 samples
- **laboratory_06**: 30 findings across 30/84 samples
- **laboratory_08**: 29 findings across 29/83 samples
- **laboratory_18**: 29 findings across 29/83 samples
- **narrative_08**: 29 findings across 29/83 samples
- **medication_11**: 28 findings across 28/83 samples
- **narrative_09**: 28 findings across 28/83 samples
- **laboratory_04**: 27 findings across 27/84 samples

## Rule counts
- `MED_VITAL_SIGN_IN_LAB_TEMPLATE`: 471
- `TIME_SHIFT_MISMATCH`: 251
- `FORMAT_MISSING_UHR`: 167
- `TIME_APPOINTMENT_UNUSUAL`: 88
- `GER_CASE_DURING_SHIFT`: 84
- `GER_NURSING_INFINITIVE_AFTER_WURDE`: 43
- `GER_GENDERED_PATIENT_LABEL`: 43
- `DATE_RANGE_REVERSED`: 39
- `MED_PRN_MAINTENANCE_DRUG`: 28
- `GER_NURSING_NOMINALIZATION`: 23
- `GER_GENITIVE_CHRONIC_PAIN`: 18
- `GER_SINGULAR_DAY`: 17

## Limitations
- Regelbasierte Prüfung; keine vollständige deutsche Grammatikprüfung.
- Medizinische Auffälligkeiten sind Prüfhinweise und keine klinischen Diagnosen oder Therapieempfehlungen.
- Zeitfenster für Früh-/Spät-/Nachtdienst sind grobe Heuristiken und müssen an lokale Dienstmodelle angepasst werden.
- Sprachliche Natürlichkeit und Variation benötigen zusätzlich eine menschliche Stichprobenprüfung.
