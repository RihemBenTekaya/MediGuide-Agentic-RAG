DROP TABLE IF EXISTS doctors;
DROP TABLE IF EXISTS conditions;
DROP TABLE IF EXISTS specialties;

CREATE TABLE specialties (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE conditions (
    id           INTEGER PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    specialty_id INTEGER NOT NULL REFERENCES specialties(id)
);

CREATE TABLE doctors (
    id             INTEGER PRIMARY KEY,
    name           TEXT NOT NULL,
    specialty_id   INTEGER NOT NULL REFERENCES specialties(id),
    city           TEXT NOT NULL,
    fee_tnd        REAL NOT NULL CHECK (fee_tnd > 0),
    languages      TEXT NOT NULL,
    available_days TEXT NOT NULL
);
