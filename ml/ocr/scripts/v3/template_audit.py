"""
Nursery OCR V4 – role-aware template audit.

Read-only diagnostic for synthetic OCR text datasets (JSONL).
It separates natural-language templates from structured fields and metadata,
uses generator-compatible extraction, and avoids treating low skeleton counts
as defects for structured document fields.

Usage:
    python template_audit_v4.py
    python template_audit_v4.py --input path/to/texts.jsonl --output-dir path/to/reports
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FAMILY_TYPES = {
    "fragment": "SHORT_FIELD",
    "laboratory": "LABORATORY",
    "patient": "PATIENT_DATA",
    "medication": "MEDICATION",
    "nursing": "NURSING",
    "narrative": "MEDICAL_NARRATIVE",
}

ANALYTES = (
    "Hämoglobin", "Leukozyten", "Thrombozyten", "CRP", "Glukose",
    "Natrium", "Kalium", "Kreatinin", "Temperatur", "Blutdruck",
    "Puls", "Sauerstoffsättigung",
)
ANALYTE_ALT = "|".join(re.escape(x) for x in sorted(ANALYTES, key=len, reverse=True))
ANALYTE_RE = re.compile(rf"(?<!\w)({ANALYTE_ALT})(?!\w)", re.I)
MEDICATIONS = (
    "Metformin", "Ibuprofen", "Paracetamol", "Ramipril", "Amlodipin",
    "Pantoprazol", "Bisoprolol", "Simvastatin", "Novaminsulfon",
    "Omeprazol", "Amoxicillin", "Candesartan", "Atorvastatin",
    "Cetirizin", "Furosemid",
)
MEDICATION_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(x) for x in sorted(MEDICATIONS, key=len, reverse=True)) + r")(?!\w)", re.I
)
STRENGTH_RE = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?\s*(?:mg|µg|μg|g|ml|IE))(?!\w)", re.I)
FORM_RE = re.compile(r"\b(Tablette|Filmtablette|magensaftresistente Tablette|Kapsel|Hartkapsel|Tropfen)\b", re.I)
DOSAGE_RE = re.compile(r"(?<!\w)(\d+(?:/\d+)?-\d+(?:/\d+)?-\d+(?:/\d+)?(?:-\d+(?:/\d+)?)?)(?!\w)")
TIME_RE = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b")
DATE_RE = re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
ID_RE = re.compile(r"\b(?:PAT|FALL|BELEG|AUFTRAG|VERSICHERTEN?)[- ]?\d{3,}\b", re.I)
UNIT = r"(?:mg/dl|mmol/l|g/dl|/µl|/μl|/nl|mmhg|°c|ml|mg|µg|μg|%)"
# Both "Analyte: 13,7 g/dl" and "Analyte wurde ... mit 13,7 g/dl dokumentiert".
LAB_VALUE_PATTERNS = [
    re.compile(rf"(?<!\w)({ANALYTE_ALT})(?!\w)\s*:\s*([+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)\s*({UNIT})?", re.I),
    re.compile(rf"(?<!\w)({ANALYTE_ALT})(?!\w).{{0,100}}?\bmit\s+([+-]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)\s*({UNIT})", re.I),
]
STOPWORDS = {
    "am","an","auf","aus","bei","bis","der","die","das","den","dem","des",
    "ein","eine","einer","einem","einen","er","sie","es","für","im","in",
    "mit","nach","um","und","vom","von","vor","wurde","wurden","ist","sind",
    "wird","werden","hat","haben","durch","zur","zum","über","unter","als",
    "oder","dokumentiert","kontrolle","befund","patient","patientin",
}
TOKEN_RE = re.compile(r"\d{1,4}(?:[.,:/-]\d{1,4})*|[A-Za-zÄÖÜäöüßµμ]+|[^\w\s]", re.UNICODE)

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\u00b5", "\u03bc")
    return re.sub(r"\s+", " ", text.strip().lower())

def family_kind(family_id: str) -> str:
    for prefix, kind in FAMILY_TYPES.items():
        if family_id.startswith(prefix + "_"):
            return kind
    return "UNKNOWN"

def lexical_words(text: str) -> set[str]:
    return {t.casefold() for t in TOKEN_RE.findall(text)
            if re.search(r"[A-Za-zÄÖÜäöüßµμ]", t) and t.casefold() not in STOPWORDS}

def skeleton(text: str, kind: str) -> str:
    value = normalize(text)
    value = TIME_RE.sub("<TIME>", value)
    value = DATE_RE.sub("<DATE>", value)
    value = ID_RE.sub("<ID>", value)
    value = ANALYTE_RE.sub("<ANALYTE>", value)
    value = MEDICATION_RE.sub("<MEDICATION>", value)
    value = STRENGTH_RE.sub("<STRENGTH>", value)
    value = NUMBER_RE.sub("<NUM>", value)
    return value

def extract_lab(texts: list[str]) -> dict[str, Any]:
    analytes, values, units = Counter(), set(), Counter()
    for text in texts:
        for m in ANALYTE_RE.finditer(text):
            analytes[m.group(1).casefold()] += 1
        for pattern in LAB_VALUE_PATTERNS:
            for m in pattern.finditer(text):
                a, v, u = m.group(1).casefold(), re.sub(r"\s+", "", m.group(2)), (m.group(3) or "").casefold()
                values.add((a, v, u))
                if u:
                    units[u] += 1
        # Trend rows can carry two glucose values without the usual analyte/value order.
        if re.search(r"\bvorheriger wert\b", text, re.I):
            for v in re.findall(r"(?<!\w)(\d+(?:[.,]\d+)?)\s*mg/dl", text, re.I):
                values.add(("glukose", v, "mg/dl"))
    return {
        "analyte_types": len(analytes),
        "analyte_mentions": sum(analytes.values()),
        "analytes": dict(analytes),
        "distinct_lab_measurements": len(values),
        "lab_units": dict(units),
    }

def extract_medication(texts: list[str]) -> dict[str, Any]:
    names, strengths, forms, dosages = Counter(), Counter(), Counter(), Counter()
    for text in texts:
        names.update(m.group(1).casefold() for m in MEDICATION_RE.finditer(text))
        strengths.update(re.sub(r"\s+", " ", m.group(1).lower()).strip() for m in STRENGTH_RE.finditer(text))
        forms.update(m.group(1).casefold() for m in FORM_RE.finditer(text))
        dosages.update(m.group(1) for m in DOSAGE_RE.finditer(text))
    return {
        "medication_name_types": len(names), "medication_mentions": sum(names.values()),
        "medication_names": dict(names), "strength_types": len(strengths),
        "dosage_form_types": len(forms), "dosage_scheme_types": len(dosages),
    }

def infer_role(kind: str, texts: list[str]) -> str:
    joined = " ".join(texts)
    low = joined.casefold()
    if kind == "LABORATORY":
        lab = extract_lab(texts)
        if lab["distinct_lab_measurements"] or (lab["analyte_types"] and re.search(r"\b(mit|wert|:)\b", low)):
            return "LAB_RESULT"
        if re.search(r"\b(blutentnahme|laboranforderung|auftrag|probe)\b", low):
            return "LAB_METADATA"
        return "LABORATORY_OTHER"
    if kind == "MEDICATION":
        med = extract_medication(texts)
        if med["medication_mentions"] or med["dosage_scheme_types"] or med["strength_types"]:
            return "MEDICATION_ORDER"
        if re.search(r"\b(medikationsstatus|einnahmezeit|verordnung|kontrolle|wirkstoff|einnahme|verordnende stelle)\b", low):
            return "MEDICATION_METADATA"
        return "MEDICATION_OTHER"
    if kind == "NURSING":
        if re.search(r"\b(fl[üu]ssigkeitsbilanz|trinkmenge|nahrungsaufnahme|pflegeziel|schmerzangabe|mobilit[äa]t|mobilisation|sturzrisiko|unterstützung bei der)\b", low):
            return "NURSING_STRUCTURED"
        return "NURSING_NARRATIVE"
    if kind == "MEDICAL_NARRATIVE":
        return "MEDICAL_NARRATIVE"
    if kind == "PATIENT_DATA":
        return "PATIENT_STRUCTURED"
    if kind == "SHORT_FIELD":
        return "SHORT_STRUCTURED"
    return "UNKNOWN"

def family_audit(fid: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    texts = [str(x["text"]).strip() for x in items]
    kind = family_kind(fid)
    role = infer_role(kind, texts)
    norm = [normalize(t) for t in texts]
    skels = [skeleton(t, kind) for t in texts]
    sc = Counter(skels)
    vocab = set().union(*(lexical_words(t) for t in texts)) if texts else set()
    signatures = {" ".join(sorted(lexical_words(t))) for t in texts}
    numbers = {n for t in texts for n in NUMBER_RE.findall(t)}
    result = {
        "template_family_id": fid, "base_type": kind, "inferred_role": role,
        "sample_count": len(texts), "exact_unique": len(set(texts)),
        "normalized_unique": len(set(norm)),
        "normalized_uniqueness_ratio": round(len(set(norm))/len(texts), 4) if texts else 0,
        "unique_skeletons": len(sc),
        "skeleton_diversity_ratio": round(len(sc)/len(texts), 4) if texts else 0,
        "dominant_skeleton_share": round(sc.most_common(1)[0][1]/len(texts), 4) if texts else 0,
        "vocabulary_size": len(vocab), "lexical_signature_count": len(signatures),
        "distinct_numeric_strings": len(numbers),
        "avg_tokens": round(statistics.mean(len(TOKEN_RE.findall(t)) for t in texts), 2) if texts else 0,
        "avg_characters": round(statistics.mean(map(len, texts)), 2) if texts else 0,
        "example_texts": texts[:5],
        "top_skeletons": [{"count": n, "share": round(n/len(texts),4), "skeleton": s}
                          for s,n in sc.most_common(5)] if texts else [],
    }
    if kind == "LABORATORY":
        result.update(extract_lab(texts))
    if kind == "MEDICATION":
        result.update(extract_medication(texts))
    return result

def classify(row: dict[str, Any]) -> tuple[str, str]:
    """Return status and explanation; structured roles are not judged by sentence variety."""
    n = row["sample_count"]
    if n < 20:
        return "INSUFFICIENT_DATA", "Weniger als 20 Beispiele in dieser Familie."
    role = row["inferred_role"]
    uniq = row["normalized_uniqueness_ratio"]
    vocab = row["vocabulary_size"]
    sig = row["lexical_signature_count"]
    if role in {"PATIENT_STRUCTURED","SHORT_STRUCTURED","LAB_METADATA","MEDICATION_METADATA","NURSING_STRUCTURED"}:
        if uniq < 0.50:
            return "CHECK_VALUE_VARIATION", "Structured field: Check for value variation; slight record variation is not an error."
        return "STRUCTURED_OK", "Structured field or metadata: Repetition of record templates is to be expected."
    if role == "LAB_RESULT":
        if row.get("distinct_lab_measurements", 0) < 3:
            return "CHECK_LAB_EXTRACTION", "Lab values detected, but fewer than three distinct measurement signatures."
        return "STRUCTURED_OK", "Measurement data template: different analytes/values are present; a recurring pattern is expected."
    if role == "MEDICATION_ORDER":
        if row.get("medication_mentions", 0) == 0 and row.get("dosage_scheme_types", 0) == 0 and row.get("strength_types", 0) == 0:
            return "MANUAL_ROLE_CHECK", "Medication family with no identified active ingredient, dosage, or strength information; check the metadata role."
        if uniq < 0.50:
            return "CHECK_VALUE_VARIATION", "Structured medication information with little variation in the specific values."
        return "STRUCTURED_OK", "Structured medication information; a limited vocabulary is to be expected."
    if role in {"NURSING_NARRATIVE","MEDICAL_NARRATIVE"}:
        if uniq < 0.50 or (sig < max(8, round(n*0.15)) and vocab < 18):
            return "REVIEW_LANGUAGE_VARIATION", "A natural-language template with minimal lexical variation."
        return "LANGUAGE_OK", "Natural language variation lies above the heuristic threshold."
    return "MANUAL_ROLE_CHECK", "The role could not be reliably identified; please check the examples."

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ungültiges JSON in Zeile {line_no}: {exc}") from exc
            if "text" not in item or "template_family_id" not in item:
                raise ValueError(f"Zeile {line_no}: text oder template_family_id fehlt.")
            rows.append(item)
    return rows

def main() -> None:
    parser = argparse.ArgumentParser(description="Nursery OCR V4 – role-aware template audit")
    script_path = Path(__file__).resolve()
    project_root = next((parent for parent in script_path.parents
                         if (parent / "ml/ocr/dataset/v3_2/generated/texts.jsonl").exists()),
                        script_path.parent)
    parser.add_argument("--input", type=Path, default=project_root / "ml/ocr/dataset/v3_2/generated/texts.jsonl")
    parser.add_argument("--output-dir", type=Path, default=project_root / "ml/ocr/dataset/v3_2/reports")
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Datensatz nicht gefunden: {args.input}")
    items = load_jsonl(args.input)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[str(item["template_family_id"])].append(item)
    results = []
    for fid, family_items in sorted(grouped.items()):
        row = family_audit(fid, family_items)
        row["status"], row["reason"] = classify(row)
        results.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "audit_version": "4.0",
        "input_file": str(args.input),
        "total_samples": len(items),
        "family_count": len(results),
        "role_counts": dict(Counter(r["inferred_role"] for r in results)),
        "status_counts": dict(Counter(r["status"] for r in results)),
        "families": results,
        "method_notes": [
            "Rollen werden aus Familienpräfixen und tatsächlichen Textmustern abgeleitet.",
            "Strukturierte Felder und Metadaten werden nicht anhand natürlicher Satzvielfalt bewertet.",
            "Laborwerte werden sowohl im Label-Wert-Format als auch in Formulierungen wie 'Analyte wurde ... mit Wert Einheit dokumentiert' extrahiert.",
            "Medikamentenextraktion verwendet die im Audit definierte Wirkstoffliste; unbekannte Wirkstoffe werden nicht automatisch erkannt.",
            "Statuswerte sind heuristische Hinweise und keine medizinische, grammatikalische oder semantische Validierung.",
            "Das Skript verändert weder Texte noch Generator-Dateien."
        ]
    }
    json_path = args.output_dir / "template_audit_v4.json"
    csv_path = args.output_dir / "template_audit_v4.csv"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = ["template_family_id","base_type","inferred_role","sample_count","normalized_unique",
               "normalized_uniqueness_ratio","unique_skeletons","skeleton_diversity_ratio",
               "dominant_skeleton_share","vocabulary_size","lexical_signature_count",
               "distinct_numeric_strings","analyte_types","analyte_mentions","distinct_lab_measurements",
               "medication_name_types","medication_mentions","strength_types","dosage_form_types",
               "dosage_scheme_types","avg_tokens","avg_characters","status","reason"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print("=== Nursery OCR V4 – Role-aware Template Audit ===")
    print(f"Samples: {len(items)} | Families: {len(results)}")
    print(f"Roles: {dict(Counter(r['inferred_role'] for r in results))}")
    print(f"Statuses: {dict(Counter(r['status'] for r in results))}")
    print("\nFamilies requiring review:")
    for r in results:
        if r["status"] not in {"STRUCTURED_OK","LANGUAGE_OK"}:
            print(f"  {r['template_family_id']:<18} {r['inferred_role']:<22} "
                  f"unique={r['normalized_unique']:>3}/{r['sample_count']:<3} "
                  f"skeletons={r['unique_skeletons']:>3} vocab={r['vocabulary_size']:>3} "
                  f"[{r['status']}] {r['reason']}")
    print(f"\nJSON: {json_path}\nCSV:  {csv_path}")

if __name__ == "__main__":
    main()
