from __future__ import annotations

import hashlib
import json
import random
from datetime import date, timedelta
from collections import Counter
from pathlib import Path
from typing import Callable

from ml.ocr.config.charset import encode_text, normalize_ocr_text


# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

SEED = 42
TARGET_SAMPLES = 10_000
MAX_ATTEMPTS_PER_SAMPLE = 500

ROOT_DIR = Path(__file__).resolve().parents[4]
OUTPUT_DIR = ROOT_DIR / "ml" / "ocr" / "dataset" / "v3_3_2" / "generated"
OUTPUT_FILE = OUTPUT_DIR / "texts.jsonl"

# All generated records are fictional synthetic test data.
# They are not medical advice and must not be used for patient care.


# ---------------------------------------------------------------------------
# Content pools
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Anna", "Max", "Maria", "Thomas", "Peter", "Laura", "Michael",
    "Julia", "Andreas", "Sarah", "Stefan", "Lisa", "Martin", "Sophie",
    "Daniel", "Monika", "Paul", "Nina", "Markus", "Emma", "Lena",
    "Jonas", "Miriam", "David", "Klara", "Felix", "Eva", "Leon",
    "Amira", "Ben", "Clara", "Tim", "Mila", "Noah", "Elisa",
]
LAST_NAMES = [
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer",
    "Wagner", "Becker", "Hoffmann", "Schulz", "Koch", "Richter",
    "Klein", "Wolf", "Neumann", "Schwarz", "Zimmermann", "Braun",
    "Krüger", "Hartmann", "Lange", "Werner", "Krause", "Lehmann",
    "Frank", "Berger", "Böhm", "Jung", "Kaiser", "Vogel",
]
INSTITUTIONS = [
    "Klinikum Musterstadt", "Stadtklinik Nord", "Praxis am Markt",
    "Medizinisches Zentrum West", "Hausarztpraxis Dr. Weber",
    "Klinik am Stadtpark", "Gesundheitszentrum Mitte",
    "Gemeinschaftspraxis Lindenweg", "Klinikum am Rhein",
    "Medizinisches Zentrum Süd",
]
DEPARTMENTS = [
    "Innere Medizin", "Kardiologie", "Neurologie", "Geriatrie",
    "Allgemeinmedizin", "Chirurgie", "Notaufnahme", "Radiologie",
    "Pflegebereich", "Ambulanz", "Orthopädie", "Onkologie",
]
MEDICATIONS = [
    {
        "name": "Metformin", "strengths": ["500 mg", "850 mg", "1000 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Ibuprofen", "strengths": ["200 mg", "400 mg", "600 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Paracetamol", "strengths": ["500 mg", "1000 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Ramipril", "strengths": ["2,5 mg", "5 mg", "10 mg"],
        "forms": ["Tablette"],
    },
    {
        "name": "Amlodipin", "strengths": ["5 mg", "10 mg"],
        "forms": ["Tablette"],
    },
    {
        "name": "Pantoprazol", "strengths": ["20 mg", "40 mg"],
        "forms": ["Tablette", "magensaftresistente Tablette"],
    },
    {
        "name": "Bisoprolol", "strengths": ["2,5 mg", "5 mg", "10 mg"],
        "forms": ["Tablette"],
    },
    {
        "name": "Simvastatin", "strengths": ["10 mg", "20 mg", "40 mg"],
        "forms": ["Filmtablette"],
    },
    {
        "name": "Novaminsulfon", "strengths": ["500 mg"],
        "forms": ["Tablette", "Tropfen"],
    },
    {
        "name": "Omeprazol", "strengths": ["20 mg", "40 mg"],
        "forms": ["Kapsel"],
    },
    {
        "name": "Amoxicillin", "strengths": ["500 mg", "1000 mg"],
        "forms": ["Tablette", "Hartkapsel"],
    },
    {
        "name": "Candesartan", "strengths": ["4 mg", "8 mg", "16 mg", "32 mg"],
        "forms": ["Tablette"],
    },
    {
        "name": "Atorvastatin", "strengths": ["10 mg", "20 mg", "40 mg"],
        "forms": ["Filmtablette"],
    },
    {
        "name": "Cetirizin", "strengths": ["10 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Furosemid", "strengths": ["20 mg", "40 mg"],
        "forms": ["Tablette"],
    },
]
DOSAGES = [
    "1-0-0", "1-0-1", "1-1-1", "0-0-1", "0-1-0",
    "1-0-0-1", "2-0-0", "0-0-2", "1/2-0-1/2",
]
DOSAGE_WORDS = [
    "morgens", "mittags", "abends", "zur Nacht",
    "bei Bedarf", "vor dem Essen", "nach dem Essen",
]
DIAGNOSES = [
    "Hypertonie", "Diabetes mellitus Typ 2", "chronische Schmerzen",
    "Vorhofflimmern", "Herzinsuffizienz", "Arthrose",
    "Pneumonie", "Exsikkose", "Demenz", "COPD",
    "Niereninsuffizienz", "Wundheilungsstörung",
]
SYMPTOMS = [
    "Schwindel", "Übelkeit", "Atemnot", "Husten", "Fieber",
    "Kopfschmerzen", "Müdigkeit", "Appetitlosigkeit",
    "Unruhe", "Schlafstörungen", "Rückenschmerzen",
]
CARE_ACTIONS = [
    "Mobilisation unterstützen", "Flüssigkeitsaufnahme dokumentieren",
    "Hautzustand kontrollieren", "Vitalzeichen erfassen",
    "Lagerung durchführen", "Nahrungsaufnahme beobachten",
    "Sturzrisiko einschätzen", "Wundversorgung durchführen",
    "Orientierung fördern", "Ausscheidung dokumentieren",
    "Schmerzangabe erfragen", "Hilfsmittel bereitstellen",
]
OBSERVATIONS = [
    "Patient ist wach und ansprechbar",
    "Allgemeinzustand unverändert",
    "Keine akuten Beschwerden angegeben",
    "Mobilität mit Unterstützung möglich",
    "Nahrungsaufnahme teilweise erfolgt",
    "Haut ohne sichtbare Auffälligkeiten",
    "Patient berichtet über besseren Schlaf",
    "Weitere Beobachtung erforderlich",
    "Atmung ruhig und regelmäßig",
    "Trinkmenge wird selbstständig aufgenommen",
]
CONNECTORS = [
    "außerdem", "anschließend", "derzeit", "weiterhin",
    "im Verlauf", "nach Angaben des Patienten",
    "bei der Kontrolle", "während der Frühschicht",
]
ADJECTIVES = [
    "unauffällig", "stabil", "reduziert", "regelmäßig",
    "leicht eingeschränkt", "deutlich verbessert",
    "unverändert", "auffällig",
]
SHIFTS = ["Frühdienst", "Spätdienst", "Nachtdienst"]
MOBILITY = [
    "selbstständig", "mit Unterstützung", "mit Rollator",
    "mit Gehstock", "nur unter Begleitung",
]
MEALS = ["vollständig", "teilweise", "kaum", "nicht"]
FLUIDS = ["Wasser", "Tee", "Saft", "Mineralwasser"]
SKIN_AREAS = ["an den Unterschenkeln", "am Rücken", "an den Armen", "im Sakralbereich"]
CARE_GOALS = [
    "Mobilität erhalten", "Stürze vermeiden",
    "Selbstständigkeit fördern", "Haut schützen",
    "ausreichende Flüssigkeitsaufnahme sichern",
]
FOLLOW_UPS = [
    "erneute Kontrolle", "ärztliche Rücksprache",
    "weitere Beobachtung", "Verlaufskontrolle",
]
FOLLOW_UP_AFTER = [
    "erneuten Kontrolle", "ärztlichen Rücksprache",
    "weiteren Beobachtung", "Verlaufskontrolle",
]

# Narrative-specific vocabularies: do not mix descriptors with incompatible nouns.
GENERAL_STATUS = [
    "unauffällig", "stabil", "leicht eingeschränkt",
    "deutlich eingeschränkt", "reduziert", "verbessert", "unverändert",
]
SYMPTOM_COURSES = [
    "haben sich gebessert", "haben sich verschlechtert",
    "sind unverändert geblieben", "sind rückläufig", "haben zugenommen",
]
SYMPTOM_INTENSITIES = ["leicht", "mäßig", "stark", "zunehmend", "rückläufig"]

DEPARTMENT_PHRASES = {
    "Innere Medizin": "in der Inneren Medizin",
    "Kardiologie": "in der Kardiologie",
    "Neurologie": "in der Neurologie",
    "Geriatrie": "in der Geriatrie",
    "Allgemeinmedizin": "in der Allgemeinmedizin",
    "Chirurgie": "in der Chirurgie",
    "Notaufnahme": "in der Notaufnahme",
    "Radiologie": "in der Radiologie",
    "Pflegebereich": "im Pflegebereich",
    "Ambulanz": "in der Ambulanz",
    "Orthopädie": "in der Orthopädie",
    "Onkologie": "in der Onkologie",
}

DIAGNOSIS_GENITIVE = {
    "Hypertonie": "Hypertonie",
    "Diabetes mellitus Typ 2": "Diabetes mellitus Typ 2",
    "chronische Schmerzen": "chronischer Schmerzen",
    "Vorhofflimmern": "Vorhofflimmerns",
    "Herzinsuffizienz": "Herzinsuffizienz",
    "Arthrose": "Arthrose",
    "Pneumonie": "Pneumonie",
    "Exsikkose": "Exsikkose",
    "Demenz": "Demenz",
    "COPD": "COPD",
    "Niereninsuffizienz": "Niereninsuffizienz",
    "Wundheilungsstörung": "Wundheilungsstörung",
}

DIAGNOSIS_DATIVE = {
    "Hypertonie": "Hypertonie",
    "Diabetes mellitus Typ 2": "Diabetes mellitus Typ 2",
    "chronische Schmerzen": "chronischen Schmerzen",
    "Vorhofflimmern": "Vorhofflimmern",
    "Herzinsuffizienz": "Herzinsuffizienz",
    "Arthrose": "Arthrose",
    "Pneumonie": "Pneumonie",
    "Exsikkose": "Exsikkose",
    "Demenz": "Demenz",
    "COPD": "COPD",
    "Niereninsuffizienz": "Niereninsuffizienz",
    "Wundheilungsstörung": "Wundheilungsstörung",
}

SHIFT_GENITIVE = {
    "Frühdienst": "Frühdienstes",
    "Spätdienst": "Spätdienstes",
    "Nachtdienst": "Nachtdienstes",
}

CARE_ACTION_PASSIVE = [
    "die Mobilisation unterstützt",
    "die Flüssigkeitsaufnahme dokumentiert",
    "der Hautzustand kontrolliert",
    "die Erfassung der Vitalzeichen durchgeführt",
    "eine Lagerung durchgeführt",
    "die Nahrungsaufnahme beobachtet",
    "das Sturzrisiko eingeschätzt",
    "die Wundversorgung durchgeführt",
    "die Orientierung gefördert",
    "die Ausscheidung dokumentiert",
    "die Schmerzangabe erfragt",
    "das Hilfsmittel bereitgestellt",
]

CARE_ACTION_NOMINAL = [
    "die Unterstützung bei der Mobilisation",
    "die Dokumentation der Flüssigkeitsaufnahme",
    "die Kontrolle des Hautzustands",
    "die Erfassung der Vitalzeichen",
    "die Durchführung einer Lagerung",
    "die Beobachtung der Nahrungsaufnahme",
    "die Einschätzung des Sturzrisikos",
    "die Wundversorgung",
    "die Förderung der Orientierung",
    "die Dokumentation der Ausscheidung",
    "das Erfragen der Schmerzangabe",
    "die Bereitstellung eines Hilfsmittels",
]


def department_location() -> str:
    department = random.choice(DEPARTMENTS)
    return DEPARTMENT_PHRASES[department]


def diagnosis_genitive() -> str:
    return DIAGNOSIS_GENITIVE[random.choice(DIAGNOSES)]


def diagnosis_dative() -> str:
    return DIAGNOSIS_DATIVE[random.choice(DIAGNOSES)]


def shift_genitive() -> str:
    return SHIFT_GENITIVE[random.choice(SHIFTS)]


STATUSES = ["offen", "erledigt", "geprüft", "ausstehend"]
PRIORITIES = ["niedrig", "mittel", "hoch"]


# ---------------------------------------------------------------------------
# Randomized value helpers
# ---------------------------------------------------------------------------

def decimal(minimum: float, maximum: float, digits: int = 1) -> str:
    return f"{random.uniform(minimum, maximum):.{digits}f}".replace(".", ",")


def random_date() -> str:
    return (
        f"{random.randint(1, 28):02d}."
        f"{random.randint(1, 12):02d}."
        f"{random.randint(2020, 2026)}"
    )


def random_time() -> str:
    return f"{random.randint(0, 23):02d}:{random.choice([0, 15, 30, 45]):02d}"


def random_shift_time(shift: str) -> str:
    """Return a time that belongs to the selected nursing shift.

    Synthetic shift windows:
    Frühdienst: 06:00–13:45
    Spätdienst: 14:00–21:45
    Nachtdienst: 22:00–05:45
    """
    if shift == "Frühdienst":
        hour = random.choice(list(range(6, 14)))
    elif shift == "Spätdienst":
        hour = random.choice(list(range(14, 22)))
    elif shift == "Nachtdienst":
        hour = random.choice([22, 23, 0, 1, 2, 3, 4, 5])
    else:
        raise ValueError(f"Unknown shift: {shift}")
    return f"{hour:02d}:{random.choice([0, 15, 30, 45]):02d}"


def random_handover_time(shift: str) -> str:
    """Return a handover time close to the start of the selected shift."""
    windows = {
        "Frühdienst": ["05:45", "06:00", "06:15", "06:30"],
        "Spätdienst": ["13:45", "14:00", "14:15", "14:30"],
        "Nachtdienst": ["21:45", "22:00", "22:15", "22:30"],
    }
    return random.choice(windows[shift])


def random_daytime_time() -> str:
    """Return a plausible daytime appointment time between 07:00 and 20:45."""
    hour = random.choice(list(range(7, 21)))
    return f"{hour:02d}:{random.choice([0, 15, 30, 45]):02d}"


def random_date_range() -> tuple[str, str]:
    """Return an ordered fictional validity period."""
    start = date(
        random.randint(2020, 2026),
        random.randint(1, 12),
        1,
    ) + timedelta(days=random.randint(0, 27))
    end = start + timedelta(days=random.randint(1, 365))
    return start.strftime("%d.%m.%Y"), end.strftime("%d.%m.%Y")


FEMALE_FIRST_NAMES = {
    "Anna", "Maria", "Laura", "Sarah", "Lisa", "Sophie", "Monika",
    "Nina", "Emma", "Lena", "Miriam", "Klara", "Eva", "Amira",
    "Clara", "Mila", "Elisa", "Julia",
}


def patient_identity() -> tuple[str, str]:
    first_name = random.choice(FIRST_NAMES)
    last_name = random.choice(LAST_NAMES)
    label = "Patientin" if first_name in FEMALE_FIRST_NAMES else "Patient"
    return label, f"{first_name} {last_name}"


def patient_name() -> str:
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def patient_reference() -> str:
    return f"PAT-{random.randint(10000, 99999)}"


def medication_record() -> dict:
    """Return a coherent fictional medication, strength and dosage form."""
    item = random.choice(MEDICATIONS)
    return {
        "name": item["name"],
        "strength": random.choice(item["strengths"]),
        "form": random.choice(item["forms"]),
    }


def lab_record() -> tuple[str, str, str]:
    """
    Return analyte, value and unit using analyte-specific plausible ranges.
    Ranges are synthetic data-generation bounds, not clinical reference ranges.
    """
    analyte = random.choice([
        "Hämoglobin", "Leukozyten", "Thrombozyten", "CRP", "Glukose",
        "Natrium", "Kalium", "Kreatinin",
    ])

    if analyte == "Hämoglobin":
        value, unit = decimal(8.0, 18.0), "g/dl"
    elif analyte == "Leukozyten":
        value, unit = str(random.randint(3000, 18000)), "/µl"
    elif analyte == "Thrombozyten":
        value, unit = str(random.randint(100, 450)), " /nl"
    elif analyte == "CRP":
        value, unit = decimal(0.1, 150.0), "mg/l"
    elif analyte == "Glukose":
        value, unit = str(random.randint(60, 250)), "mg/dl"
    elif analyte == "Natrium":
        value, unit = decimal(135.0, 145.0), "mmol/l"
    elif analyte == "Kalium":
        value, unit = decimal(3.5, 5.1), "mmol/l"
    elif analyte == "Kreatinin":
        value, unit = decimal(0.4, 3.0), "mg/dl"
    else:
        raise ValueError(f"Unsupported laboratory analyte: {analyte}")

    return analyte, value, unit


def lab_value() -> str:
    analyte, value, unit = lab_record()
    return f"{analyte}: {value} {unit}".replace("  ", " ")


def meal_documentation() -> str:
    """Return a coherent, natural synthetic meal-intake documentation fragment."""
    status, support = random.choice([
        ("vollständig aufgenommen", "keine Unterstützung erforderlich"),
        ("teilweise aufgenommen", "Unterstützung teilweise erforderlich"),
        ("nur eine geringe Menge aufgenommen", "Unterstützung angeboten"),
        ("nicht erfolgt", "Unterstützung angeboten"),
    ])
    return (
        f"Nahrungsaufnahme: {status}; {support}, "
        f"erfasst am {random_date()} um {random_time()} Uhr"
    )


def blood_pressure() -> str:
    systolic = random.randint(90, 180)
    diastolic = random.randint(50, min(110, systolic - 10))
    return f"{systolic}/{diastolic}"


def vital_sign() -> tuple[str, str]:
    kind = random.choice(["Blutdruck", "Puls", "Temperatur", "Sauerstoffsättigung"])
    if kind == "Blutdruck":
        return "RR", f"{blood_pressure()} mmHg"
    if kind == "Puls":
        return "Puls", f"{random.randint(45, 130)} /min"
    if kind == "Temperatur":
        return "Temperatur", f"{decimal(35.0, 41.0)} °C"
    return "SpO2", f"{random.randint(85, 100)} %"


def medication_description() -> str:
    item = medication_record()
    return f"{item['name']} {item['strength']} {item['form']}"


# Candidates used only to create synthetic PRN wording. This is a text-generation
# vocabulary, not a clinically validated prescribing list. A qualified clinical
# reviewer must approve the substances, strengths and formulations before any
# real-world use of this dataset. Keep this pool separate from maintenance drugs.
PRN_MEDICATION_CANDIDATES = [
    {
        "name": "Ibuprofen", "strengths": ["200 mg", "400 mg", "600 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Paracetamol", "strengths": ["500 mg", "1000 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
    {
        "name": "Novaminsulfon", "strengths": ["500 mg"],
        "forms": ["Tablette", "Tropfen"],
    },
    {
        "name": "Cetirizin", "strengths": ["10 mg"],
        "forms": ["Tablette", "Filmtablette"],
    },
]


def prn_medication_description() -> str:
    """Return a synthetic PRN candidate; not a dosing or prescribing instruction."""
    item = random.choice(PRN_MEDICATION_CANDIDATES)
    return (
        f"{item['name']} {random.choice(item['strengths'])} "
        f"{random.choice(item['forms'])}"
    )


# ---------------------------------------------------------------------------
# 120 template families: 20 per category
# ---------------------------------------------------------------------------

def build_families() -> list[dict]:
    families: list[dict] = []

    def add(category: str, family_id: str, generator: Callable[[], str]) -> None:
        families.append({
            "text_type": category,
            "template_family_id": family_id,
            "template_id": family_id,
            "generator": generator,
        })

    # Patient data
    patient_patterns = [
        lambda: f"Patient: {patient_name()}",
        lambda: f"Name der Patientin oder des Patienten: {patient_name()}",
        lambda: f"Die Dokumentation betrifft {patient_name()}.",
        lambda: (lambda person: f"{person[0]} {person[1]} wurde am {random_date()} aufgenommen.")(patient_identity()),
        lambda: f"Aufgenommen wurde {patient_name()} um {random_time()} Uhr.",
        lambda: f"Geburtsdatum: {random_date()}, Patientenname: {patient_name()}",
        lambda: f"Geboren am {random_date()}, Name: {patient_name()}",
        lambda: f"{patient_name()}, Geburtsdatum {random_date()}",
        lambda: f"Patientenkennung: {patient_reference()}",
        lambda: f"Fallnummer {random.randint(100000, 999999)} für {patient_name()}",
        lambda: f"Aufnahmedatum ist der {random_date()}, zuständig: {random.choice(DEPARTMENTS)}",
        lambda: f"Entlassung geplant für den {random_date()}, Ansprechpartner: {patient_name()}",
        lambda: f"Kontakt: {random.choice(INSTITUTIONS)}, Durchwahl {random.randint(100, 999)}",
        lambda: f"Behandelnde Einrichtung: {random.choice(INSTITUTIONS)}, Bereich {random.choice(DEPARTMENTS)}",
        lambda: f"Zuständiger Bereich: {random.choice(DEPARTMENTS)}, Station {random.randint(1, 20)}",
        lambda: f"Station {random.randint(1, 20)}, Zimmer {random.randint(1, 40)}, Bett {random.randint(1, 4)}",
        lambda: f"Fall angelegt am {random_date()} um {random_time()} Uhr",
        lambda: f"Die Aufnahme von {patient_name()} erfolgte am {random_date()} um {random_time()} Uhr.",
        lambda: f"Versichertenstatus: {random.choice(['gesetzlich versichert', 'privat versichert', 'Selbstzahler'])}, Fall {random.randint(100000, 999999)}",
        lambda: f"Ansprechpartner ist {patient_name()}, erreichbar über {random.choice(INSTITUTIONS)}",
    ]
    for i, fn in enumerate(patient_patterns, 1):
        add("patient_data", f"patient_{i:02d}", fn)

    # Laboratory
    laboratory_patterns = [
        lambda: lab_value(),
        lambda: (lambda x: f"Messwert {x[0]}: {x[1]} {x[2]}")(lab_record()),
        lambda: (lambda x: f"Der Laborwert {x[0]} wurde am {random_date()} mit {x[1]} {x[2]} dokumentiert.")(lab_record()),
        lambda: f"Laborbefund vom {random_date()}: {lab_value()}",
        lambda: f"Kontrollwert um {random_time()} Uhr: {lab_value()}",
        lambda: f"Bei der Kontrolle wurde folgender Wert ermittelt: {lab_value()}",
        lambda: f"{lab_value()} (Kontrolle um {random_time()} Uhr)",
        lambda: f"Im Labor zeigte sich folgender Befund: {lab_value()}",
        lambda: f"Dokumentierter Laborwert: {lab_value()}, Probe {random.randint(1000, 9999)}",
        lambda: f"Der Laborstatus vom {random_date()} lautet: {lab_value()}",
        lambda: f"Blutentnahme am {random_date()} um {random_time()} Uhr, Auftrag {random.randint(10000, 99999)}",
        lambda: f"Probe {random.randint(1000, 9999)}: {lab_value()}",
        lambda: f"Ergebnis der Verlaufskontrolle vom {random_date()}: {lab_value()}",
        lambda: f"Labor: {lab_value()}, {random.choice(FOLLOW_UPS)} vorgesehen",
        lambda: f"{lab_value()}; Beurteilung: {random.choice(ADJECTIVES)}",
        lambda: f"Messung um {random_time()} Uhr ergab {lab_value()}",
        lambda: f"Der Befund vom {random_date()} liegt vor: {lab_value()}",
        lambda: f"Zusätzlich wurde {lab_value()} bestimmt.",
        lambda: f"Vorheriger Wert: {decimal(60, 180)} mg/dl; aktueller Glukosewert: {random.randint(60, 250)} mg/dl",
        lambda: f"Laboranforderung {random.randint(10000, 99999)} für {random.choice(['Blutbild', 'Elektrolyte', 'Nierenwerte', 'Entzündungswerte'])}",
    ]
    for i, fn in enumerate(laboratory_patterns, 1):
        add("laboratory", f"laboratory_{i:02d}", fn)

    # Medication: medication name and strength are always selected together.
    medication_patterns = [
        lambda: f"Medikament: {medication_description()}, dokumentiert am {random_date()} um {random_time()} Uhr",
        lambda: f"Verordnet wurde {medication_description()}, Beginn am {random_date()}.",
        lambda: f"Präparat laut Medikationsplan: {medication_description()}, geprüft am {random_date()}",
        lambda: f"Wirkstoff und Stärke: {medication_description()}, erfasst am {random_date()} um {random_time()} Uhr",
        lambda: (lambda m: f"Einnahme: {m['name']} {m['strength']}, Dosierung {random.choice(DOSAGES)}")(medication_record()),
        lambda: f"Dosierung laut Plan: {random.choice(DOSAGES)}, Einnahme {random.choice(DOSAGE_WORDS)}, Präparat {medication_description()}",
        lambda: (lambda m: f"{m['name']} {m['strength']} - {random.choice(DOSAGES)}")(medication_record()),
        lambda: f"Einnahmezeit: {random.choice(DOSAGE_WORDS)}, Kontrolle am {random_date()}",
        lambda: (lambda m: f"Darreichungsform: {m['form']} für {m['name']}, dokumentiert am {random_date()}")(medication_record()),
        lambda: f"Die Einnahme erfolgt {random.choice(DOSAGE_WORDS)}; Dosierung {random.choice(DOSAGES)}, geprüft am {random_date()}.",
        lambda: (
            lambda medication, wording: wording.format(
                medication=medication, date=random_date(), time=random_time(),
                institution=random.choice(INSTITUTIONS),
            )
        )(
            prn_medication_description(),
            random.choice([
                "Bedarfsmedikation dokumentiert: {medication}; geprüft am {date}.",
                "Im Medikationsplan als Bedarfseintrag erfasst: {medication} (Stand {date}).",
                "Bedarfsmedikation: {medication}; Eintrag vom {date} um {time} Uhr.",
                "Als Bedarfsmedikation aufgeführt: {medication}; Dokumentation vom {date}.",
                "Bedarfseintrag im Medikationsplan: {medication}; Kontrolle am {date} um {time} Uhr.",
                "Medikationsübersicht, {date}: {medication} ist als Bedarfsmedikation vermerkt.",
                "Eintrag der Einrichtung {institution}: {medication}; als Bedarf dokumentiert am {date}.",
                "Für Rückfragen zum Bedarfseintrag siehe Medikationsplan vom {date}: {medication}.",
            ])
        ),
        lambda: f"Hinweis zur Einnahme: {random.choice(DOSAGE_WORDS)}, Präparat {medication_description()}",
        lambda: f"Medikationsstatus: {random.choice(['neu angesetzt', 'fortgeführt', 'pausiert', 'abgesetzt'])}, geprüft am {random_date()}",
        lambda: f"Beginn der Verordnung: {random_date()}, Präparat {medication_description()}",
        lambda: (lambda dates: f"Verordnung gültig ab {dates[0]} bis {dates[1]}, Fall {random.randint(100000, 999999)}")(random_date_range()),
        lambda: f"Verordnende Stelle: {random.choice(INSTITUTIONS)}, Rückfrage {random.randint(100, 999)}",
        lambda: f"Indikation: {random.choice(DIAGNOSES)}, Medikament {medication_description()}",
        lambda: f"Packungsgröße: {random.choice([20, 30, 50, 60, 90, 100])} Stück, {medication_description()}",
        lambda: f"Die Medikation {medication_description()} wurde am {random_date()} überprüft.",
        lambda: f"Planänderung um {random_time()} Uhr: {medication_description()}, Dosierung {random.choice(DOSAGES)}",
    ]
    for i, fn in enumerate(medication_patterns, 1):
        add("medication", f"medication_{i:02d}", fn)

    # Medical narratives: grammatically constrained, semantically compatible variants.
    narrative_patterns = [
        # 01-02: gender-consistent symptom reports with varied syntax.
        lambda: (lambda days: f"Der Patient berichtet seit {('einem Tag' if days == 1 else f'{days} Tagen')} über {random.choice(SYMPTOMS)}.")(random.randint(1, 30)),
        lambda: (lambda days: f"Die Patientin berichtet über {random.choice(SYMPTOMS)}; die Beschwerden bestehen seit {('einem Tag' if days == 1 else f'{days} Tagen')}.")(random.randint(1, 30)),
        # 03-04: status descriptors are restricted to meaningful clinical states.
        lambda: f"Bei der Untersuchung am {random_date()} zeigte sich der Allgemeinzustand {random.choice(GENERAL_STATUS)}.",
        lambda: f"Der Allgemeinzustand wurde am {random_date()} als {random.choice(GENERAL_STATUS)} beschrieben.",
        # 05-06: diagnoses and follow-up are expressed without implying an unconfirmed diagnosis.
        lambda: f"Es liegen Hinweise auf {random.choice(DIAGNOSES)} vor; dokumentiert am {random_date()} um {random_time()} Uhr.",
        lambda: f"Die Diagnose {random.choice(DIAGNOSES)} wurde am {random_date()} dokumentiert.",
        # 07-08: symptom duration and course use distinct, compatible constructions.
        lambda: (lambda days: f"Die Beschwerden bestehen seit {('einem Tag' if days == 1 else f'{days} Tagen')} und betreffen {random.choice(SYMPTOMS)}.")(random.randint(1, 14)),
        lambda: f"Die Beschwerden {random.choice(SYMPTOM_COURSES)}. Eine Kontrolle ist am {random_date()} um {random_daytime_time()} Uhr vorgesehen.",
        # 09: appointment family now has several natural surface forms.
        lambda: random.choice([
            f"Eine Verlaufskontrolle ist für den {random_date()} um {random_daytime_time()} Uhr geplant.",
            f"Der nächste Kontrolltermin ist am {random_date()} um {random_daytime_time()} Uhr vorgesehen.",
            f"Wiedervorstellung am {random_date()} um {random_daytime_time()} Uhr.",
            f"Kontrolle: {random_date()}, {random_daytime_time()} Uhr.",
        ]),
        # 10: correct case for every department.
        lambda: f"Die weitere Behandlung erfolgt {department_location()}; der nächste Termin ist am {random_date()}.",
        # 11-12: consultation and patient-reported symptoms.
        lambda: f"Der Befund wurde am {random_date()} mit dem Patienten besprochen.",
        lambda: f"Nach Angaben des Patienten bestehen {random.choice(['keine weiteren Beschwerden', 'weiterhin leichte Beschwerden', 'zunehmende Beschwerden'])}; dokumentiert am {random_date()} um {random_time()} Uhr.",
        # 13-14: additional symptoms and follow-up actions.
        lambda: (lambda days: f"Zusätzlich berichtet der Patient über {random.choice(SYMPTOMS)} seit {('einem Tag' if days == 1 else f'{days} Tagen')}.")(random.randint(1, 10)),
        lambda: f"Im Vordergrund steht die Behandlung von {diagnosis_dative()}; eine {random.choice(FOLLOW_UPS)} ist für den {random_date()} um {random_daytime_time()} Uhr geplant.",
        # 15: separate impression and complaint clauses.
        lambda: f"Der klinische Eindruck ist insgesamt {random.choice(GENERAL_STATUS)}; zusätzlich berichtet der Patient über {random.choice(SYMPTOMS)}. Dokumentiert am {random_date()}.",
        # 16: grammatically correct department phrase.
        lambda: f"Die Untersuchung fand am {random_date()} um {random_time()} Uhr {department_location()} statt.",
        # 17: avoid repeating 'weitere Vorgehen' in a tautological construction.
        lambda: f"Nach der {random.choice(FOLLOW_UP_AFTER)} wird am {random_date()} über die weitere Behandlung entschieden.",
        # 18: counselling content has more than three possible formulations.
        lambda: f"Der Patient wurde über {random.choice(['die Diagnose und mögliche Behandlungsschritte', 'die verordnete Medikation und deren Einnahme', 'den geplanten Kontrolltermin', 'den bisherigen Verlauf und das weitere Vorgehen', 'mögliche Warnzeichen und Ansprechpartner', 'die Ergebnisse der Untersuchung'])} informiert. Gespräch am {random_date()} um {random_time()} Uhr.",
        # 19: diagnosis is correctly inflected after 'Behandlung ... wegen'.
        lambda: f"Die Behandlung wird wegen {diagnosis_genitive()} zunächst {random.choice(['unverändert', 'unter regelmäßiger Kontrolle', 'mit angepasstem Behandlungsplan'])} fortgesetzt; überprüft am {random_date()}.",
        # 20: complete sentence with compatible clinical descriptors.
        lambda: f"Der Allgemeinzustand zeigte sich im Verlauf {random.choice(GENERAL_STATUS)}; zusätzlich wurde über {random.choice(SYMPTOMS)} berichtet. Dokumentiert am {random_date()} um {random_time()} Uhr.",
    ]
    for i, fn in enumerate(narrative_patterns, 1):
        add("medical_narrative", f"narrative_{i:02d}", fn)

    # Nursing documentation
    nursing_patterns = [
        lambda: (lambda shift: f"Pflegebericht {shift} am {random_date()} um {random_shift_time(shift)} Uhr: {random.choice(OBSERVATIONS)}.")(random.choice(SHIFTS)),
        lambda: (lambda shift: f"Im {shift} am {random_date()} um {random_shift_time(shift)} Uhr wurde {random.choice(CARE_ACTION_PASSIVE)}.")(random.choice(SHIFTS)),
        lambda: (lambda shift: f"Während des {SHIFT_GENITIVE[shift]} am {random_date()} um {random_shift_time(shift)} Uhr erfolgte {random.choice(CARE_ACTION_NOMINAL)}.")(random.choice(SHIFTS)),
        lambda: f"Maßnahme um {random_time()} Uhr: {random.choice(CARE_ACTIONS)}.",
        lambda: f"Die Pflegekraft dokumentiert am {random_date()} um {random_time()} Uhr: {random.choice(OBSERVATIONS)}.",
        lambda: f"Patient benötigt Unterstützung bei {random.choice(['der Körperpflege', 'der Mobilisation', 'der Nahrungsaufnahme', 'der Orientierung'])}; Mobilität {random.choice(MOBILITY)}, erfasst am {random_date()} um {random_time()} Uhr.",
        lambda: f"Mobilität: {random.choice(MOBILITY)}, Einschätzung vom {random_date()}",
        lambda: f"Schmerzangabe: {random.randint(0, 10)} von 10, erfasst um {random_time()} Uhr",
        lambda: f"Trinkmenge im Verlauf: {random.randint(100, 2500)} ml, Getränk {random.choice(FLUIDS)}",
        lambda: meal_documentation(),
        lambda: f"Hautzustand {random.choice(SKIN_AREAS)}: {random.choice(ADJECTIVES)}, Kontrolle um {random_time()} Uhr",
        lambda: f"Sturzrisiko wurde am {random_date()} im {random.choice(SHIFTS)} eingeschätzt.",
        lambda: f"Die Maßnahme {random.choice(CARE_ACTIONS)} wurde um {random_time()} Uhr durchgeführt.",
        lambda: (lambda shift: f"Rückmeldung im {shift} am {random_date()} um {random_shift_time(shift)} Uhr: {random.choice(OBSERVATIONS)}.")(random.choice(SHIFTS)),
        lambda: f"Beobachtung während der Nacht: {random.choice(OBSERVATIONS)}, erneute Kontrolle um {random_time()} Uhr.",
        lambda: f"Unterstützung bei {random.choice(['der Körperpflege', 'der Mobilisation', 'der Nahrungsaufnahme'])} wurde {random.choice(['angeboten', 'durchgeführt', 'abgelehnt'])}, dokumentiert am {random_date()} um {random_time()} Uhr.",
        lambda: f"Die Mobilisation erfolgte mit {random.choice(['Rollator', 'Gehstock', 'Unterstützung einer Pflegekraft'])} um {random_time()} Uhr.",
        lambda: f"Flüssigkeitsbilanz für den {random_date()}: {random.randint(500, 3000)} ml, dokumentiert im {random.choice(SHIFTS)}.",
        lambda: f"Pflegeziel: {random.choice(CARE_GOALS)}; Überprüfung am {random_date()}.",
        lambda: (lambda shift: f"Übergabe an den {shift} am {random_date()} um {random_handover_time(shift)} Uhr: {random.choice(OBSERVATIONS)}.")(random.choice(SHIFTS)),
    ]
    for i, fn in enumerate(nursing_patterns, 1):
        add("nursing", f"nursing_{i:02d}", fn)

    # Short fields and compact chart entries
    fragment_patterns = [
        lambda: f"RR {blood_pressure()} mmHg",
        lambda: f"Puls {random.randint(45, 130)} /min, {random_time()} Uhr",
        lambda: f"Temperatur {decimal(35, 41)} °C, Messung {random_date()}",
        lambda: f"SpO2 {random.randint(85, 100)} %, Raumluft, Messung am {random_date()} um {random_time()} Uhr",
        lambda: f"BZ {random.randint(60, 250)} mg/dl, {random_time()} Uhr",
        lambda: f"Gewicht {decimal(45, 150)} kg, Größe {random.randint(145, 205)} cm",
        lambda: f"Größe {random.randint(145, 205)} cm, dokumentiert am {random_date()}",
        lambda: f"Zimmer {random.randint(1, 40)} / Bett {random.randint(1, 4)}, Station {random.randint(1, 20)}",
        lambda: f"Mo {random.choice(['1', '0', '1/2'])} - Mi {random.choice(['1', '0', '1/2'])}, Woche {random.randint(1, 52)}",
        lambda: f"Datum / Uhrzeit: {random_date()} {random_time()}, Eintrag {random.randint(1000, 9999)}",
        lambda: f"Status: {random.choice(STATUSES)}, geprüft um {random_time()} Uhr",
        lambda: f"Priorität: {random.choice(PRIORITIES)}, Bereich {random.choice(DEPARTMENTS)}, erfasst am {random_date()} um {random_time()}",
        lambda: f"Code {random.choice(['A', 'B', 'C', 'D'])}-{random.randint(100, 999)}, Fall {random.randint(10000, 99999)}",
        lambda: f"Auftrag Nr. {random.randint(10000, 99999)}, erstellt am {random_date()}",
        lambda: f"Kontrolle in {random.choice(['1 Stunde', '2 Stunden', '24 Stunden', '7 Tagen'])}, Termin {random_date()}",
        lambda: f"Eintrag vom {random_date()} um {random_time()} Uhr, Kürzel {random.choice(FIRST_NAMES)}",
        lambda: f"Abzeichnung: {random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}, {random_date()}",
        lambda: f"Bedarf: {random.choice(CARE_ACTIONS)}, dokumentiert um {random_time()} Uhr",
        lambda: f"Dokumentationsstatus: {random.choice(STATUSES)}, Fallnummer {random.randint(100000, 999999)}",
        lambda: f"Rückmeldung: {random.choice(OBSERVATIONS)}, erfasst am {random_date()}",
    ]
    for i, fn in enumerate(fragment_patterns, 1):
        add("short_fields", f"fragment_{i:02d}", fn)

    if len(families) != 120:
        raise RuntimeError(f"Expected 120 families, got {len(families)}.")

    family_ids = [item["template_family_id"] for item in families]
    if len(set(family_ids)) != len(family_ids):
        raise RuntimeError("Template family IDs are not unique.")

    category_counts = Counter(item["text_type"] for item in families)
    if len(category_counts) != 6 or any(count != 20 for count in category_counts.values()):
        raise RuntimeError(f"Expected six categories with 20 families each: {category_counts}")

    return families


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def create_group_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def family_quotas(families: list[dict], target: int) -> dict[str, int]:
    """Balance the target across categories first, then across their families."""
    categories = list(dict.fromkeys(family["text_type"] for family in families))
    category_base, category_remainder = divmod(target, len(categories))
    quotas: dict[str, int] = {}

    for category_index, category in enumerate(categories):
        category_target = category_base + (category_index < category_remainder)
        category_families = [
            family for family in families if family["text_type"] == category
        ]
        family_base, family_remainder = divmod(
            category_target, len(category_families)
        )

        for family_index, family in enumerate(category_families):
            quotas[family["template_family_id"]] = (
                family_base + (family_index < family_remainder)
            )

    if sum(quotas.values()) != target:
        raise RuntimeError("Family quotas do not add up to the target sample count.")

    return quotas


def generate_family_samples(
    family: dict,
    quota: int,
    globally_used_texts: set[str],
) -> list[dict]:
    family_id = family["template_family_id"]
    family_samples: list[dict] = []
    family_texts: set[str] = set()
    attempts = 0
    max_attempts = max(quota * MAX_ATTEMPTS_PER_SAMPLE, 10_000)

    while len(family_samples) < quota and attempts < max_attempts:
        attempts += 1
        raw_text = family["generator"]()
        text = normalize_ocr_text(raw_text).strip()

        if not text or "\n" in text or "\r" in text:
            continue
        if text in family_texts or text in globally_used_texts:
            continue

        try:
            encode_text(text)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported text in {family_id}: {text!r}"
            ) from exc

        family_texts.add(text)
        globally_used_texts.add(text)
        family_samples.append({
            "group_id": create_group_id(text),
            "template_family_id": family_id,
            "template_id": family["template_id"],
            "text_type": family["text_type"],
            "text": text,
        })

    if len(family_samples) != quota:
        raise RuntimeError(
            f"Could not generate the required quota for {family_id}: "
            f"{len(family_samples)}/{quota} unique texts after {attempts:,} attempts. "
            "Increase the variation space of this family before generating the dataset."
        )

    return family_samples


def generate_dataset() -> None:
    random.seed(SEED)

    families = build_families()
    quotas = family_quotas(families, TARGET_SAMPLES)

    print(f"Template families: {len(families)}")
    print(f"Target samples:    {TARGET_SAMPLES:,}")
    print("Samples per family: "
          f"{min(quotas.values())}-{max(quotas.values())}")
    print("\nGenerating balanced template families...")

    globally_used_texts: set[str] = set()
    samples: list[dict] = []
    family_counts: Counter = Counter()
    category_counts: Counter = Counter()

    for index, family in enumerate(families, 1):
        family_id = family["template_family_id"]
        family_samples = generate_family_samples(
            family,
            quotas[family_id],
            globally_used_texts,
        )

        for sample in family_samples:
            sample["sample_id"] = f"v3_3_2_{len(samples):06d}"
            samples.append(sample)

        family_counts[family_id] = len(family_samples)
        category_counts[family["text_type"]] += len(family_samples)

        if index % 10 == 0 or index == len(families):
            print(f"Processed {index:3d}/{len(families)} families")

    random.shuffle(samples)

    # Reassign IDs after shuffling so IDs follow output order.
    for index, sample in enumerate(samples):
        sample["sample_id"] = f"v3_3_2_{index:06d}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as file:
        for sample in samples:
            file.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print("\n" + "=" * 64)
    print("OCR DATASET V3.3.2 - LANGUAGE QUALITY PATCH REPORT")
    print("=" * 64)
    print(f"Unique texts:          {len(samples):,}")
    print(f"Template families:     {len(families)}")
    print(f"Global duplicate texts: 0")
    print(f"Output file:           {OUTPUT_FILE}")

    print("\nSamples per category:")
    for category, count in sorted(category_counts.items()):
        print(f"  {category:<20} {count:>6,}")

    print("\nSamples per template family:")
    for family_id in sorted(family_counts):
        print(f"  {family_id:<24} {family_counts[family_id]:>5,}")

    print("\nExample texts:")
    for sample in random.sample(samples, min(20, len(samples))):
        print(f"[{sample['template_family_id']}] {sample['text']}")


def main() -> None:
    generate_dataset()


if __name__ == "__main__":
    main()
