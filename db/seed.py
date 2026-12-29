"""Rebuild db/clinic.db:  python db/seed.py   (all doctors are fictional)"""

import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent

# specialty -> (base fee in TND, conditions it treats)
SPECIALTIES = {
    "Hematology": (70, ["Anemia", "Leukemia", "Hemophilia"]),
    "Cardiology": (80, ["High blood pressure", "Heart failure", "Arrhythmia"]),
    "Endocrinology": (70, ["Diabetes", "Hypothyroidism", "Cushing's syndrome"]),
    "Neurology": (80, ["Migraine", "Epilepsy", "Parkinson's disease"]),
    "Pulmonology": (65, ["Asthma", "Chronic bronchitis", "Pneumonia"]),
    "Gastroenterology": (70, ["Gastritis", "Celiac disease", "Crohn's disease"]),
    "Dermatology": (60, ["Eczema", "Psoriasis", "Acne"]),
    "Psychiatry": (75, ["Depression", "Anxiety disorders"]),
}
CITIES = ["Tunis", "Sousse", "Sfax", "Monastir", "Nabeul"]
FIRST = ["Amine", "Salma", "Karim", "Ines", "Youssef", "Nour", "Walid", "Meriem"]
LAST = ["Demo-A", "Demo-B", "Demo-C", "Demo-D", "Demo-E"]      # visibly fictional
LANGUAGES = ["Arabic, French", "Arabic, French, English", "Arabic, English"]
DAYS = ["Monday, Wednesday, Friday", "Tuesday, Thursday", "Monday, Tuesday, Saturday"]


def build(path=HERE / "clinic.db"):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript((HERE / "schema.sql").read_text(encoding="utf-8"))
    n = 0
    for s, (specialty, (fee, conditions)) in enumerate(SPECIALTIES.items(), 1):
        connection.execute("INSERT INTO specialties VALUES (?, ?)", (s, specialty))
        connection.executemany("INSERT INTO conditions (name, specialty_id) VALUES (?, ?)",
                               [(condition, s) for condition in conditions])
        for c, city in enumerate(CITIES):           # one doctor per specialty and city = 40
            connection.execute(
                "INSERT INTO doctors (name, specialty_id, city, fee_tnd, languages, available_days) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (f"Dr {FIRST[(s + c) % 8]} {LAST[c]}", s, city, fee + 5 * ((s + c) % 4),
                 LANGUAGES[n % 3], DAYS[(n + s) % 3]))
            n += 1
    connection.commit()
    for table in ("specialties", "conditions", "doctors"):
        print(table, connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    connection.close()


if __name__ == "__main__":
    build()
