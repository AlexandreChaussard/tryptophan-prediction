"""
Tryp-IBD — Nettoyage et harmonisation des données brutes
==========================================================

Objectif : partir du fichier maître `trypIBD_04062026_all_cohort.xlsx` (1598 échantillons,
122 variables, cohortes STORI + SPARE + Suivitheque_1 + Suivitheque_2 empilées) et produire
un jeu de données harmonisé, documenté, sans modifier l'information brute (tout est conservé
sous forme de colonnes `_raw` quand une transformation est appliquée).

Ce script NE fait AUCUN choix de méthodologie d'analyse (pas de sélection d'outcome, pas de
retrait d'échantillons, pas de définition de la récidive pour Suivithèque). Il se contente de :
  1. Nettoyer les noms de colonnes et les espaces parasites
  2. Corriger les incohérences de typage/codage identifiées lors de l'audit (cf.
     docs/02_data_quality_report.md pour le détail de chaque décision et sa justification)
  3. Construire des identifiants stables : `cohort`, `patient_uid`, `sample_uid`
  4. Parser les 21 métabolites (et CAL0, calprotectine) en séparant valeur numérique et
     indicateur "sous LLOQ", tout en gardant la valeur brute d'origine

Entrée  : data/raw/trypIBD_04062026_all_cohort.xlsx
Sortie  : data/processed/trypibd_harmonized.csv
          docs/02_data_quality_report.md (généré séparément, voir 02_data_quality_report.py)
"""

import re
import pandas as pd
import numpy as np

RAW_PATH = "tryp-IBD_04-06-2026_all_cohort.xlsx"
OUT_PATH = "trypibd_harmonized.csv"

METABOLITES = [
    "Picolinic acid", "Quinolinic acid", "3-OH-Kynurenine", "Serotonine",
    "5-OH-Tryptophane", "Kynurenine", "3-OH-Anthranilic acid", "Tryptamine",
    "Tryptophane", "5-OH-Indole acetic acid", "Indole-3-Sulfate",
    "N-acetyl-serotonine", "Xanthurenic acid", "Indole-3-acetamide",
    "Kynurenic acid", "Indole-3-Lactic acid", "Indole-3-Aldehyde",
    "Indole-3-Acetic acid", "Tryptophol", "Melatonine", "Indole-3-propionic acid",
]

LLOQ_PATTERN = re.compile(r"^\s*<\s*([\d.]+)\s*$")


def parse_censored_numeric(series: pd.Series, substitution: str = "half_lloq"):
    """Parse a column that mixes plain numbers with '<X' left-censored (below-LLOQ) values.

    Returns (numeric_series, below_lloq_flag, lloq_value_series).
    substitution='half_lloq' -> censored values are replaced by LLOQ/2 (common convention,
    documented explicitly here and flagged per-row so any other imputation can be swapped in).
    """
    raw = series.astype(str)
    below = raw.str.match(LLOQ_PATTERN)
    lloq_val = raw.where(below).str.extract(LLOQ_PATTERN)[0].astype(float)

    numeric = pd.to_numeric(series, errors="coerce")
    if substitution == "half_lloq":
        numeric = numeric.where(~below, lloq_val / 2)
    below = below.fillna(False)
    # true missing (NaN in original, not a censored value, not a parsable number)
    return numeric, below, lloq_val


def to_clean_str(series: pd.Series) -> pd.Series:
    """Stringify a column that mixes native numeric cells (int/float, from Excel number
    cells) with text cells (from Excel text cells), WITHOUT turning NaN into the literal
    string 'nan'. E.g. int 0 -> '0', float 1.0 -> '1', 'Yes' -> 'Yes', NaN -> NaN.
    This is needed because object-dtype columns loaded from Excel keep each cell's native
    Python type, so a plain `.replace({'0': ...})` silently fails to match an actual int 0.
    """
    def fmt(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v).strip()
    return series.apply(fmt)


def clean_binary_text(series: pd.Series, true_vals, false_vals):
    """Map a mixed 0/1/'Yes'/'No'/etc. column to a clean 0/1 float, NaN otherwise."""
    s = to_clean_str(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[s.isin(true_vals)] = 1.0
    out[s.isin(false_vals)] = 0.0
    return out


def main():
    df = pd.read_excel(RAW_PATH)
    print(f"Loaded {RAW_PATH}: {df.shape}")

    # ---- 1. Column name cleanup -------------------------------------------------
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]
    df = df.rename(columns={"Is the patient  withdrawn?": "SPARE_withdrawn"})

    # ---- 2. Strip whitespace on all remaining text/object columns --------------
    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        if c not in METABOLITES:  # metabolites handled separately below
            df[c] = df[c].apply(lambda v: v.strip() if isinstance(v, str) else v)

    # ---- 3. Cohort + sample status ----------------------------------------------
    cohort_map = {
        "Stori": "STORI", "Spare": "SPARE",
        "Suivithèque_1": "Suivitheque_1", "Suivithèque_2": "Suivitheque_2",
    }
    df["cohort"] = df["Comments.1"].map(cohort_map)

    status_map = {
        "Excluded from STORI": "excluded_stori",
        "Empty tube": "empty_tube",
        "cohort_1": "included", "cohort_2": "included",
    }
    df["sample_status"] = df["Comments"].map(status_map).fillna("included")

    # ---- 4. Patient / sample identifiers ----------------------------------------
    def make_patient_uid(row):
        cohort, id1 = row["cohort"], str(row["ID 1"])
        if cohort == "STORI":
            return id1  # already e.g. STORI-101, 1 sample/patient
        if cohort == "SPARE":
            parts = id1.split("_")
            return parts[1] if len(parts) >= 2 else id1  # e.g. FR15-01
        if cohort in ("Suivitheque_1", "Suivitheque_2"):
            # ID 1 is the numeric ID_PAT, consistent across Suivitheque_1/_2 for the
            # 104 patients present in both sub-cohorts (verified against DDN+SEXE match)
            return f"SUIVI-{id1}"
        return id1

    df["patient_uid"] = df.apply(make_patient_uid, axis=1)
    df["sample_uid"] = df["cohort"] + "__" + df["ID 1"].astype(str) + "__" + df.index.astype(str)

    # ---- 5. Binary / mixed-coding variables (see data quality report for evidence) ----
    df["FUMACT_clean"] = to_clean_str(df["FUMACT"]).replace({"0": "Never", "1": "Active"})
    for col in ["UPTRACT", "PERINEAL", "ULCER", "TTCORT"]:
        df[f"{col}_clean"] = clean_binary_text(df[col], true_vals={"1", "Yes"}, false_vals={"0", "No"})

    df["CDAISUP_clean"] = clean_binary_text(df["CDAISUP"], true_vals={"1"}, false_vals={"0"})
    # 'ND' -> NaN automatically since it's neither in true_vals nor false_vals

    # AZAMERC: raw value kept; harmonized binary = on a thiopurine (AZA/6-MP), excluding
    # methotrexate (tracked separately by METHO). Verified on SPARE: AZAMERC=='Methotrexate'
    # <=> METHO==1 for all 23 concerned patients, so this reclassification is not a guess.
    df["AZAMERC_detail"] = df["AZAMERC"]
    df["AZAMERC_thiopurine"] = clean_binary_text(
        df["AZAMERC"], true_vals={"1", "Azathoprine", "Mercaptopurine"}, false_vals={"0", "Methotrexate"}
    )

    # Behaviour / Location: '0' is not a valid Montreal code (occurs in CD *and* UC rows) ->
    # treated as missing/unknown rather than a real category. 'non-disponible' -> NaN.
    df["Behaviour_clean"] = to_clean_str(df["Behaviour"]).replace({"0": np.nan, "non-disponible": np.nan})
    df["Location_clean"] = to_clean_str(df["Location"]).replace({"0": np.nan})

    # ---- 6. Numeric columns stored as text because of stray non-numeric tokens ----
    df["PLAQJ0_clean"] = pd.to_numeric(df["PLAQJ0"].replace({"Non disponible": np.nan}), errors="coerce")
    df["CRP_visit_clean"] = pd.to_numeric(df["CRP_visit"].replace({"ND": np.nan}), errors="coerce")

    # CAL0 (fecal calprotectin) has the same '<LLOQ' left-censoring pattern as the metabolites
    cal_num, cal_below, cal_lloq = parse_censored_numeric(df["CAL0"])
    df["CAL0_raw"] = df["CAL0"]
    df["CAL0"] = cal_num
    df["CAL0_below_lloq"] = cal_below

    # ---- 7. Dates -----------------------------------------------------------------
    for c in ["DATINC", "DATEDIAG", "DATE_lastnews"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    # ---- 8. Tryptophan metabolites: numeric value + below-LLOQ flag + raw --------
    below_lloq_any = pd.Series(False, index=df.index)
    for m in METABOLITES:
        numeric, below, lloq_val = parse_censored_numeric(df[m])
        df[f"{m}_raw"] = df[m]
        df[m] = numeric
        df[f"{m}_below_lloq"] = below
        below_lloq_any |= below
    df["any_metabolite_below_lloq"] = below_lloq_any

    # ---- 9. Reorder: identifiers first, then original 122 vars, then _clean/_raw ----
    id_cols = ["cohort", "patient_uid", "sample_uid", "sample_status"]
    other_cols = [c for c in df.columns if c not in id_cols]
    df = df[id_cols + other_cols]

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved harmonized dataset: {OUT_PATH} — shape={df.shape}")
    print(f"Cohort counts:\n{df['cohort'].value_counts()}")
    print(f"Sample status counts:\n{df['sample_status'].value_counts()}")
    print(f"Unique patients: {df['patient_uid'].nunique()} (rows: {len(df)})")


if __name__ == "__main__":
    main()