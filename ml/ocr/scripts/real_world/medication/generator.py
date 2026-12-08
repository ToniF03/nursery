
import random
from datetime import date, timedelta
from uuid import uuid4


FIRST_NAMES = [
    "Anna", "Max", "Maria", "Thomas",
    "Peter", "Laura", "Michael", "Julia",
    "Sarah", "Stefan", "Lisa", "Martin",
]

LAST_NAMES = [
    "Müller", "Schmidt", "Schneider",
    "Fischer", "Weber", "Meyer",
    "Wagner", "Becker", "Hoffmann",
]

MEDICATIONS = [
    {
        "name": "Metformin",
        "brand_names": ["Metformin-ratiopharm", "Metformin HEXAL", "Glucophage"],
        "units": ["Tbl."],
        "strengths": ["500 mg", "850 mg", "1000 mg"],
        "forms": ["Filmtablette"],
        "indications": ["Diabetes mellitus Typ 2"],
    },
    {
        "name": "Ramipril",
        "brand_names": ["Ramipril 1A Pharma", "Delix", "Ramipril-ratiopharm"],
        "units": ["Tbl."],
        "strengths": ["2,5 mg", "5 mg", "10 mg"],
        "forms": ["Tablette"],
        "indications": ["Hypertonie"],
    },
    {
        "name": "Pantoprazol",
        "brand_names": ["Pantoprazol Basics", "Pantozol", "Pantoprazol HEXAL"],
        "units": ["Tbl."],
        "strengths": ["20 mg", "40 mg"],
        "forms": ["Tablette"],
        "indications": ["Magenschutz"],
    },
    {
        "name": "Bisoprolol",
        "brand_names": ["Bisoprolol AL", "Concor", "Bisoprolol-ratiopharm"],
        "units": ["Tbl."],
        "strengths": ["2,5 mg", "5 mg", "10 mg"],
        "forms": ["Tablette"],
        "indications": ["Herzinsuffizienz"],
    },
    {
        "name": "Ibuprofen",
        "brand_names": ["Ibu-ratiopharm", "Ibuflam", "Ibuprofen AL"],
        "units": ["Tbl."],
        "strengths": ["400 mg", "600 mg"],
        "forms": ["Filmtablette"],
        "indications": ["Schmerzen"],
    },
    {
        "name": "Amlodipin",
        "brand_names": ["Amlodipin 1A Pharma", "Norvasc", "Amlodipin HEXAL"],
        "units": ["Tbl."],
        "strengths": ["5 mg", "10 mg"],
        "forms": ["Tablette"],
        "indications": ["Hypertonie"],
    },
    {
        "name": "Paracetamol",
        "brand_names": ["Paracetamol-ratiopharm", "ben-u-ron", "Paracetamol HEXAL"],
        "units": ["Tbl."],
        "strengths": ["500 mg", "1000 mg"],
        "forms": ["Tablette"],
        "indications": ["Schmerzen"],
    },
    {
        "name": "Amoxicillin",
        "brand_names": ["Amoxi 1A Pharma", "Amoxicillin-ratiopharm", "Infectomox"],
        "units": ["Tbl."],
        "strengths": ["500 mg", "1000 mg"],
        "forms": ["Filmtablette"],
        "indications": ["Antibiotikatherapie"],
    },
]

DOSAGES = [
    (1, 0, 0, 0),
    (1, 0, 1, 0),
    (1, 1, 1, 0),
    (0, 0, 1, 0),
    (1, 0, 0, 1),
    (0, 1, 0, 0),
    (0.5, 0, 1, 0),
    (1, 0.5, 0, 0),
]

TIMES = [
    "08:00",
    "12:00",
    "18:00",
    "22:00",
]


def random_date():
    start = date(2024, 1, 1)
    end = date(2026, 12, 31)

    days = (end - start).days

    return (
        start + timedelta(days=random.randint(0, days))
    ).strftime("%d.%m.%Y")


def generate_patient(reference_date):
    birth_date = reference_date - timedelta(
        days=random.randint(18 * 365, 95 * 365)
    )

    return {
        "name": (
            f"{random.choice(FIRST_NAMES)} "
            f"{random.choice(LAST_NAMES)}"
        ),
        "birth_date": birth_date.strftime("%d.%m.%Y"),
        "patient_id": f"PAT-{random.randint(10000, 99999)}",
    }


def generate_medication():
    medication = random.choice(MEDICATIONS)

    dosage = random.choice(DOSAGES)

    is_prn = random.random() < 0.15

    return {
        "name": medication["name"],
        "brand_name": random.choice(medication["brand_names"]),
        "strength": random.choice(medication["strengths"]),
        "form": random.choice(medication["forms"]),
        "unit": random.choice(medication["units"]),
        "indication": random.choice(medication["indications"]),
        "dosage": list(dosage),
        "dosage_display": [
            random.choice(["1/2", "0,5"]) if amount == 0.5
            else str(int(amount)) if float(amount).is_integer()
            else str(amount).replace(".", ",")
            for amount in dosage
        ],
        "times": TIMES.copy(),
        "is_prn": is_prn,
        "prn_max": (
            random.choice([2, 3, 4])
            if is_prn
            else None
        ),
        "instructions": random.choice([
            "Vor dem Essen",
            "Nach dem Essen",
            "Mit ausreichend Flüssigkeit",
            "Unzerkaut einnehmen",
            "Morgens direkt nach dem Aufstehen",
            "Bei Bedarf nach ärztlicher Anordnung",
            "Zu einer Mahlzeit einnehmen",
            "Keine besonderen Hinweise",
        ]),
    }


def generate_document():
    medication_count = random.randint(4, 7)

    medications = []

    used_names = set()

    while len(medications) < medication_count:
        medication = generate_medication()

        if medication["name"] in used_names:
            continue

        used_names.add(medication["name"])
        medications.append(medication)

    regular = [
        item for item in medications
        if not item["is_prn"]
    ]

    prn = [
        item for item in medications
        if item["is_prn"]
    ]
    
    created_date = date.today() - timedelta(
        days=random.randint(0, 730)
    )

    return {
        "document_id": uuid4().hex,
        "patient": generate_patient(created_date),
        "created_at": created_date.strftime("%d.%m.%Y"),
        "valid_from": created_date.strftime("%d.%m.%Y"),
        "prescriber": random.choice([
            "Praxis Dr. Müller",
            "Medizinisches Versorgungszentrum",
            "Klinikum Musterstadt",
            "Hausarztpraxis am Markt",
        ]),
        "medications": medications,
        "regular_medications": regular,
        "prn_medications": prn,
        "layout": random.choice([
            "classic",
            "administration",
            "overview",
        ]),
    }
