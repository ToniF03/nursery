"""
Nursery OCR – Language Quality Audit V3.3
===================================

Rule-based quality audit for synthetic OCR text datasets (JSONL).

Usage:
    python -m ml.ocr.scripts.v3.language_quality_audit
    python -m ml.ocr.scripts.v3.language_quality_audit --input ml/ocr/dataset/v3_3/generated/texts.jsonl
    python -m ml.ocr.scripts.v3.language_quality_audit --input ... --output-dir ...

The audit deliberately separates deterministic findings from heuristic warnings.
It does NOT replace clinical review or a German grammar checker.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


DATE_RE = r"(?P<date>\d{2}\.\d{2}\.\d{4})"
TIME_RE = r"(?P<time>\d{2}:\d{2})"

# Findings are attached to a sample and then aggregated by family.
SEVERITY_ORDER = {"CRITICAL": 0, "ERROR": 1, "WARNING": 2, "INFO": 3}


def parse_date(value: str) -> datetime | None:
    try:
        return datetime.strptime(value, "%d.%m.%Y")
    except ValueError:
        return None


def add_finding(
    findings: list[dict[str, Any]],
    row: dict[str, Any],
    rule_id: str,
    severity: str,
    category: str,
    message: str,
    suggestion: str = "",
) -> None:
    findings.append({
        "sample_id": row.get("sample_id", ""),
        "template_family_id": row.get("template_family_id", ""),
        "template_id": row.get("template_id", ""),
        "text_type": row.get("text_type", ""),
        "severity": severity,
        "category": category,
        "rule_id": rule_id,
        "message": message,
        "suggestion": suggestion,
        "text": row.get("text", ""),
    })


def audit_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    text = str(row.get("text", "")).strip()
    family = str(row.get("template_family_id", ""))

    # Syntactic patterns that are unambiguously malformed in this dataset.
    if re.search(r"\bwurde\s+(?:Mobilisation|Schmerzangabe|Sturzrisiko)\s+(?:unterstützen|erfragen|einschätzen)\b", text, re.I):
        add_finding(findings, row, "GER_NURSING_INFINITIVE_AFTER_WURDE", "ERROR", "grammar",
                    "Infinitiv statt Partizip-/Passivkonstruktion nach 'wurde'.",
                    "Beispiel: 'Die Mobilisation wurde unterstützt.'")
    if re.search(r"\bwurde\s+(?:Orientierung|Flüssigkeitsaufnahme|Lagerung)\s+(?:fördern|dokumentieren|durchführen)\b", text, re.I):
        add_finding(findings, row, "GER_NURSING_INFINITIVE_AFTER_WURDE", "ERROR", "grammar",
                    "Infinitiv statt grammatikalisch passender Passivkonstruktion.",
                    "Beispiel: 'Die Orientierung wurde gefördert.'")
    if re.search(r"\ erfolgte\s+(?:Orientierung fördern|Flüssigkeitsaufnahme dokumentieren|Lagerung durchführen)\b", text, re.I):
        add_finding(findings, row, "GER_NURSING_NOMINALIZATION", "ERROR", "grammar",
                    "Nach 'erfolgte' steht eine nicht nominalisierte Infinitivgruppe.",
                    "Beispiel: 'Die Orientierung wurde gefördert.'")
    if re.search(r"\bWährend des Frühdienst\b|\bWährend des Spätdienst\b|\bWährend des Nachtdienst\b", text):
        add_finding(findings, row, "GER_CASE_DURING_SHIFT", "ERROR", "grammar",
                    "Nach 'während' ist hier der Genitiv falsch gebildet.",
                    "Beispiel: 'Während des Frühdienstes ...' oder 'Im Frühdienst ...'.")
    if re.search(r"\bseit\s+1\s+Tagen\b", text):
        add_finding(findings, row, "GER_SINGULAR_DAY", "ERROR", "grammar",
                    "Singular '1' passt nicht zu 'Tagen'.", "Korrektur: 'seit 1 Tag'.")
    if re.search(r"\\bvon\\s+chronischer\\s+Schmerzen\\b", text, re.I):
        add_finding(findings, row, "GER_GENITIVE_CHRONIC_PAIN", "ERROR", "grammar",
                    "Nach 'von' ist hier der Dativ Plural erforderlich.",
                    "Korrektur: 'Behandlung von chronischen Schmerzen'.")
    patient_label = re.search(r"\b(Patientin|Patient)\s+([A-ZÄÖÜ][a-zäöüß]+)", text)
    if patient_label:
        label, first_name = patient_label.group(1), patient_label.group(2)
        male_names = {"Paul", "Peter", "Max", "Tim", "Felix", "Leon", "Ben", "Jonas", "Michael", "Thomas", "Daniel"}
        female_names = {"Anna", "Emma", "Nina", "Eva", "Laura", "Clara", "Sophie", "Lena", "Amira", "Lisa", "Sarah", "Julia", "Klara", "Monika"}
        mismatch = (label == "Patientin" and first_name in male_names) or (label == "Patient" and first_name in female_names)
        if mismatch:
            add_finding(findings, row, "GER_GENDERED_PATIENT_LABEL", "WARNING", "grammar",
                        f"Personenbezeichnung {label!r} passt möglicherweise nicht zum Vornamen {first_name!r}.",
                        "Name und Personenbezeichnung aus derselben Anredeklasse ziehen.")

    # Punctuation / formatting.
    if re.search(r"\b(?:Frühdienst|Spätdienst|Nachtdienst)\s+am\s+\d{2}\.\d{2}\.\d{4}\s+um\s+\d{2}:\d{2}:", text):
        add_finding(findings, row, "FORMAT_MISSING_UHR", "WARNING", "orthography",
                    "Uhrzeit steht ohne 'Uhr' unmittelbar vor dem Doppelpunkt.",
                    "Beispiel: '... um 17:15 Uhr: ...'")

    # Temporal consistency: explicit validity interval.
    match = re.search(r"gültig ab\s+(\d{2}\.\d{2}\.\d{4})\s+bis\s+(\d{2}\.\d{2}\.\d{4})", text, re.I)
    if match:
        start, end = parse_date(match.group(1)), parse_date(match.group(2))
        if start is None or end is None:
            add_finding(findings, row, "DATE_INVALID_CALENDAR", "ERROR", "temporal",
                        "Mindestens ein Datum ist kalendarisch ungültig.")
        elif end < start:
            add_finding(findings, row, "DATE_RANGE_REVERSED", "ERROR", "temporal",
                        "Enddatum liegt vor dem Startdatum.",
                        "Enddatum abhängig vom Startdatum generieren (Enddatum >= Startdatum).")

    # Soft plausibility checks for shift/time alignment.
    shift_match = re.search(r"\b(Frühdienst|Spätdienst|Nachtdienst)\b.*?\b(\d{2}):(\d{2})\b", text, re.I)
    if shift_match:
        shift = shift_match.group(1).lower()
        hour, minute = int(shift_match.group(2)), int(shift_match.group(3))
        minutes = hour * 60 + minute
        # Broad windows intentionally produce warnings, not errors.
        # Standardized synthetic shift windows used by the V3.3 generator.
        windows = {
            "frühdienst": (5 * 60 + 45, 14 * 60),
            "spätdienst": (13 * 60 + 45, 22 * 60),
            "nachtdienst": (21 * 60 + 45, 24 * 60),
        }
        lo, hi = windows[shift]
        valid = lo <= minutes < hi
        if shift == "nachtdienst":
            valid = valid or minutes < 6 * 60
        if not valid:
            add_finding(findings, row, "TIME_SHIFT_MISMATCH", "WARNING", "temporal",
                        f"Uhrzeit {hour:02d}:{minute:02d} passt möglicherweise nicht zum {shift}.",
                        "Schichtzeitfenster an die tatsächlichen Dienstzeiten der Einrichtung anpassen.")

    # Medical-domain classification checks. These are deterministic label checks,
    # not assertions about an individual's clinical state.
    vital_terms = ("Blutdruck", "Puls", "Sauerstoffsättigung", "Temperatur")
    lab_context = family.startswith("laboratory_") or "Laborbefund" in text
    if lab_context:
        found = [term for term in vital_terms if re.search(rf"\b{re.escape(term)}\b", text, re.I)]
        if found:
            add_finding(findings, row, "MED_VITAL_SIGN_IN_LAB_TEMPLATE", "WARNING", "medical_semantics",
                        "Vitalparameter in einer als Laborbefund/Laborfamilie klassifizierten Vorlage: " + ", ".join(found) + ".",
                        "Vitalparameter und Laborparameter in getrennten Template-Familien führen.")

    # Medication order semantics: flag for review, not a medical verdict.
    if family == "medication_11" and re.search(r"\bBei Bedarf\b", text, re.I):
        if re.search(r"\b(?:Simvastatin|Metformin|Ramipril|Candesartan|Amlodipin)\b", text, re.I):
            add_finding(findings, row, "MED_PRN_MAINTENANCE_DRUG", "WARNING", "medical_semantics",
                        "Dauertherapie-Wirkstoff erscheint als Bedarfsmedikation; fachlich prüfen.",
                        "Bedarfsmedikation und Dauermedikation im Generator getrennt modellieren.")
    if family == "medication_17":
        # Conservative review list: only combinations that are conspicuously mismatched
        # in the synthetic vocabulary are flagged. Not a clinical contraindication check.
        pair = re.search(r"Indikation:\s*([^,]+),\s*Medikament\s+([^,]+)", text, re.I)
        if pair:
            indication, drug = pair.group(1).strip().lower(), pair.group(2).strip().lower()
            suspicious = {
                ("pneumonie", "simvastatin"),
                ("pneumonie", "furosemid"),
                ("exsikkose", "furosemid"),
                ("herzinsuffizienz", "ibuprofen"),
            }
            if (indication, drug) in suspicious:
                add_finding(findings, row, "MED_INDICATION_DRUG_REVIEW", "WARNING", "medical_semantics",
                            f"Indikation/Medikament-Kombination fachlich prüfen: {indication} / {drug}.",
                            "Indikationen und Medikamente über kuratierte, fachlich geprüfte Paare generieren.")

    # Daytime appointment times at night: only a soft flag.
    if family in {"narrative_08", "narrative_09", "narrative_14"}:
        times = re.findall(r"\b(\d{2}):(\d{2})\s*Uhr\b", text)
        for hh, mm in times:
            minute_of_day = int(hh) * 60 + int(mm)
            if minute_of_day < 6 * 60 or minute_of_day >= 22 * 60:
                add_finding(findings, row, "TIME_APPOINTMENT_UNUSUAL", "INFO", "temporal",
                            f"Kontroll-/Folgetermin liegt zu einer ungewöhnlichen Uhrzeit ({hh}:{mm}).",
                            "Für reguläre Termine bevorzugt ein plausibles Tageszeitfenster verwenden.")
                break

    return findings


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    structural: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                structural.append({
                    "sample_id": "", "template_family_id": "", "template_id": "",
                    "text_type": "", "severity": "ERROR", "category": "structure",
                    "rule_id": "JSONL_INVALID_LINE", "message": f"Ungültiges JSON in Zeile {line_no}: {exc}",
                    "suggestion": "JSONL-Zeile korrigieren.", "text": line.strip(),
                })
                continue
            row["_line_no"] = line_no
            rows.append(row)
    return rows, structural


def structural_checks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    seen_texts: dict[str, int] = {}
    required = {"sample_id", "group_id", "template_family_id", "template_id", "text_type", "text"}
    for row in rows:
        missing = required - row.keys()
        if missing:
            add_finding(findings, row, "STRUCT_MISSING_FIELDS", "ERROR", "structure",
                        "Fehlende Pflichtfelder: " + ", ".join(sorted(missing)))
        sid = str(row.get("sample_id", ""))
        if sid:
            if sid in seen_ids:
                add_finding(findings, row, "STRUCT_DUPLICATE_SAMPLE_ID", "ERROR", "structure",
                            f"sample_id kommt mehrfach vor (erste Zeile {seen_ids[sid]}).")
            else:
                seen_ids[sid] = row.get("_line_no", 0)
        txt = str(row.get("text", "")).strip()
        if txt:
            if txt in seen_texts:
                add_finding(findings, row, "STRUCT_DUPLICATE_TEXT", "WARNING", "structure",
                            f"Textduplikat (erste Zeile {seen_texts[txt]}).")
            else:
                seen_texts[txt] = row.get("_line_no", 0)
        else:
            add_finding(findings, row, "STRUCT_EMPTY_TEXT", "ERROR", "structure", "Textfeld ist leer.")
    return findings


def build_reports(rows: list[dict[str, Any]], findings: list[dict[str, Any]], output_dir: Path, source: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # CSV: one row per finding.
    csv_path = output_dir / "language_quality_findings.csv"
    fields = ["sample_id", "template_family_id", "template_id", "text_type",
              "severity", "category", "rule_id", "message", "suggestion", "text"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(findings)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for finding in findings:
        by_family[finding["template_family_id"]].append(finding)

    family_counts = Counter(str(r.get("template_family_id", "")) for r in rows)
    severity_counts = Counter(f["severity"] for f in findings)
    category_counts = Counter(f["category"] for f in findings)
    rule_counts = Counter(f["rule_id"] for f in findings)

    family_report = []
    for family, sample_count in sorted(family_counts.items()):
        family_findings = by_family.get(family, [])
        family_report.append({
            "template_family_id": family,
            "samples": sample_count,
            "findings": len(family_findings),
            "affected_samples": len({f["sample_id"] for f in family_findings}),
            "severity_counts": dict(Counter(f["severity"] for f in family_findings)),
            "rule_counts": dict(Counter(f["rule_id"] for f in family_findings)),
        })

    report = {
        "audit_name": "Nursery OCR Language Quality Audit",
        "audit_version": "1.0.0",
        "source_file": str(source),
        "total_samples": len(rows),
        "total_families": len(family_counts),
        "unique_texts": len({str(r.get("text", "")).strip() for r in rows}),
        "findings_total": len(findings),
        "affected_samples": len({f["sample_id"] for f in findings}),
        "severity_counts": dict(severity_counts),
        "category_counts": dict(category_counts),
        "rule_counts": dict(rule_counts),
        "family_distribution": dict(sorted(family_counts.items())),
        "families": family_report,
        "findings": findings,
        "limitations": [
            "Regelbasierte Prüfung; keine vollständige deutsche Grammatikprüfung.",
            "Medizinische Auffälligkeiten sind Prüfhinweise und keine klinischen Diagnosen oder Therapieempfehlungen.",
            "Zeitfenster für Früh-/Spät-/Nachtdienst sind grobe Heuristiken und müssen an lokale Dienstmodelle angepasst werden.",
            "Sprachliche Natürlichkeit und Variation benötigen zusätzlich eine menschliche Stichprobenprüfung.",
        ],
    }
    json_path = output_dir / "language_quality_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = output_dir / "language_quality_summary.md"
    lines = [
        "# Nursery OCR – Language Quality Audit V3.3",
        "",
        f"- **Samples:** {len(rows):,}",
        f"- **Template families:** {len(family_counts)}",
        f"- **Unique texts:** {report['unique_texts']:,}",
        f"- **Findings:** {len(findings):,}",
        f"- **Affected samples:** {report['affected_samples']:,}",
        "",
        "## Findings by severity",
    ]
    for severity in ("CRITICAL", "ERROR", "WARNING", "INFO"):
        lines.append(f"- **{severity}:** {severity_counts.get(severity, 0)}")
    lines += ["", "## Findings by category"]
    for category, count in category_counts.most_common():
        lines.append(f"- **{category}:** {count}")
    lines += ["", "## Families with most findings"]
    for item in sorted(family_report, key=lambda x: (-x["findings"], x["template_family_id"]))[:20]:
        if item["findings"]:
            lines.append(f"- **{item['template_family_id']}**: {item['findings']} findings across {item['affected_samples']}/{item['samples']} samples")
    lines += ["", "## Rule counts"]
    for rule, count in rule_counts.most_common():
        lines.append(f"- `{rule}`: {count}")
    lines += ["", "## Limitations", *[f"- {item}" for item in report["limitations"]], ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("=" * 68)
    print("NURSERY OCR – LANGUAGE QUALITY AUDIT")
    print("=" * 68)
    print(f"Samples:          {len(rows):,}")
    print(f"Template families:{len(family_counts):>5}")
    print(f"Unique texts:     {report['unique_texts']:,}")
    print(f"Findings:         {len(findings):,}")
    print(f"Affected samples: {report['affected_samples']:,}")
    print("\nBy severity:")
    for severity in ("CRITICAL", "ERROR", "WARNING", "INFO"):
        print(f"  {severity:<10} {severity_counts.get(severity, 0):>6}")
    print("\nTop findings:")
    for rule, count in rule_counts.most_common(12):
        print(f"  {rule:<38} {count:>5}")
    print("\nTop families:")
    for item in sorted(family_report, key=lambda x: (-x["findings"], x["template_family_id"]))[:12]:
        if item["findings"]:
            print(f"  {item['template_family_id']:<20} {item['findings']:>5} findings")
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"MD:   {md_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit language and semantic quality of Nursery OCR JSONL datasets.")
    parser.add_argument("--input", type=Path, default=Path("ml/ocr/dataset/v3_3/generated/texts.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    source = args.input
    if not source.exists():
        print(f"ERROR: Input file not found: {source}", file=sys.stderr)
        return 2
    output_dir = args.output_dir or source.parent.parent / "reports"

    rows, parse_findings = load_jsonl(source)
    findings = parse_findings + structural_checks(rows)
    for row in rows:
        findings.extend(audit_row(row))

    findings.sort(key=lambda f: (
        SEVERITY_ORDER.get(f["severity"], 99),
        f["template_family_id"],
        f["rule_id"],
        f["sample_id"],
    ))
    build_reports(rows, findings, output_dir, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
