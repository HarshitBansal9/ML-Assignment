"""
Data loading and patient-level dataset construction from the Synthea EHR dump.

The modeling target for this assignment is FREQUENT_ED_USER — whether a
patient has 3 or more emergency-class encounters on record. Each row in the
returned dataframe represents one patient, with counts/aggregates pulled from
the raw per-event tables (conditions, allergies, medications, procedures,
immunizations) and demographic attributes from patients.csv.
"""
import os
import numpy as np
import pandas as pd


EMERGENCY_CLASS = "emergency"
HIGH_RISK_THRESHOLD = 3


def load_csv(csv_dir="csv"):
    """Load all CSV files from the csv directory into a name -> DataFrame dict."""
    tables = {}
    for fname in sorted(os.listdir(csv_dir)):
        if not fname.endswith(".csv"):
            continue
        name = fname.replace(".csv", "")
        tables[name] = pd.read_csv(
            os.path.join(csv_dir, fname),
            on_bad_lines="skip",
            low_memory=False,
        )
        tables[name] = tables[name].loc[:, ~tables[name].columns.str.startswith("Unnamed")]
    return tables


def _count_per_patient(df, new_col):
    if df is None or df.empty or "PATIENT" not in df.columns:
        return pd.DataFrame(columns=["PATIENT", new_col])
    return df.groupby("PATIENT").size().reset_index(name=new_col)


def _first_encounter_per_patient(encounters):
    enc = encounters[["PATIENT", "START"]].copy()
    enc["START"] = pd.to_datetime(enc["START"], errors="coerce", utc=True)
    enc = enc.dropna(subset=["START"])
    return enc.groupby("PATIENT")["START"].min().reset_index(name="FIRST_ENCOUNTER")


def _emergency_counts(encounters):
    mask = encounters["ENCOUNTERCLASS"].astype(str).str.lower() == EMERGENCY_CLASS
    er = encounters.loc[mask, ["PATIENT"]]
    return _count_per_patient(er, "EMERGENCY_ENCOUNTERS")


def _procedure_aggregates(procedures):
    """Total + mean BASE_COST per patient. Mean is our differentiator."""
    proc = procedures[["PATIENT", "BASE_COST"]].copy()
    proc["BASE_COST"] = pd.to_numeric(proc["BASE_COST"], errors="coerce").fillna(0)
    agg = proc.groupby("PATIENT")["BASE_COST"].agg(
        PROCEDURE_COST_TOTAL="sum",
        PROCEDURE_COST_MEAN="mean",
    ).reset_index()
    return agg


def _unique_condition_codes(conditions):
    """nunique(CODE) per patient — captures condition *breadth*, not just volume."""
    if "CODE" not in conditions.columns:
        return pd.DataFrame(columns=["PATIENT", "UNIQUE_CONDITIONS"])
    return (conditions.groupby("PATIENT")["CODE"].nunique()
            .reset_index(name="UNIQUE_CONDITIONS"))


def _patient_demographics(patients):
    """Demographics + derived AGE. Keeps GENDER as a binary 0/1 column."""
    p = patients[["Id", "BIRTHDATE", "DEATHDATE", "GENDER",
                  "INCOME", "HEALTHCARE_COVERAGE"]].copy()
    p = p.rename(columns={"Id": "PATIENT"})

    p["BIRTHDATE"] = pd.to_datetime(p["BIRTHDATE"], errors="coerce", utc=True)
    p["DEATHDATE"] = pd.to_datetime(p["DEATHDATE"], errors="coerce", utc=True)
    today = pd.Timestamp.utcnow()
    end_date = p["DEATHDATE"].where(p["DEATHDATE"].notna(), today)
    p["AGE"] = ((end_date - p["BIRTHDATE"]).dt.days // 365).astype("Int64")

    p["GENDER_M"] = (p["GENDER"].astype(str).str.upper() == "M").astype(int)

    p["INCOME"] = pd.to_numeric(p["INCOME"], errors="coerce").fillna(0)
    p["HEALTHCARE_COVERAGE"] = pd.to_numeric(p["HEALTHCARE_COVERAGE"], errors="coerce").fillna(0)

    return p[["PATIENT", "AGE", "GENDER_M", "INCOME", "HEALTHCARE_COVERAGE"]]


def build_patient_level_dataset(tables):
    """
    Assemble one row per patient with per-event aggregates and demographics.
    Adds EMERGENCY_ENCOUNTERS and the binary FREQUENT_ED_USER target.

    Columns returned:
        PATIENT, FIRST_ENCOUNTER,
        EMERGENCY_ENCOUNTERS, FREQUENT_ED_USER,
        AGE, GENDER_M, INCOME, HEALTHCARE_COVERAGE,
        NUM_CONDITIONS, UNIQUE_CONDITIONS,
        NUM_ALLERGIES, NUM_MEDICATIONS, NUM_IMMUNIZATIONS,
        PROCEDURE_COST_TOTAL, PROCEDURE_COST_MEAN
    """
    encounters = tables["encounters"]
    conditions = tables.get("conditions", pd.DataFrame(columns=["PATIENT", "CODE"]))
    allergies = tables.get("allergies", pd.DataFrame(columns=["PATIENT"]))
    medications = tables.get("medications", pd.DataFrame(columns=["PATIENT"]))
    immunizations = tables.get("immunizations", pd.DataFrame(columns=["PATIENT"]))
    procedures = tables.get("procedures", pd.DataFrame(columns=["PATIENT", "BASE_COST"]))
    patients = tables["patients"]

    base = _first_encounter_per_patient(encounters)

    pieces = [
        _emergency_counts(encounters),
        _count_per_patient(conditions, "NUM_CONDITIONS"),
        _unique_condition_codes(conditions),
        _count_per_patient(allergies, "NUM_ALLERGIES"),
        _count_per_patient(medications, "NUM_MEDICATIONS"),
        _count_per_patient(immunizations, "NUM_IMMUNIZATIONS"),
        _procedure_aggregates(procedures),
        _patient_demographics(patients),
    ]

    df = base
    for piece in pieces:
        df = df.merge(piece, on="PATIENT", how="left")

    count_cols = [
        "EMERGENCY_ENCOUNTERS", "NUM_CONDITIONS", "UNIQUE_CONDITIONS",
        "NUM_ALLERGIES", "NUM_MEDICATIONS", "NUM_IMMUNIZATIONS",
        "PROCEDURE_COST_TOTAL", "PROCEDURE_COST_MEAN",
    ]
    df[count_cols] = df[count_cols].fillna(0)
    df["AGE"] = df["AGE"].fillna(df["AGE"].median()).astype(int)
    df["GENDER_M"] = df["GENDER_M"].fillna(0).astype(int)

    df["FREQUENT_ED_USER"] = (df["EMERGENCY_ENCOUNTERS"] >= HIGH_RISK_THRESHOLD).astype(int)

    return df
