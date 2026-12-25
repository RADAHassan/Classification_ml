"""Utilitaires communs : chargement des données et séparation train/test."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "diabetes.csv"
FIG, MODELS, RES = ROOT / "figures", ROOT / "models", ROOT / "results"
SEED = 42
# Colonnes où la valeur 0 est physiologiquement impossible => valeur manquante
ZERO_AS_NAN = ["plas", "pres", "skin", "test", "mass"]


def load_raw():
    return pd.read_csv(DATA)


def load_clean():
    """Remplace les 0 impossibles par NaN (l'imputation se fait dans les pipelines)."""
    df = load_raw()
    df[ZERO_AS_NAN] = df[ZERO_AS_NAN].replace(0, np.nan)
    return df


def split():
    df = load_clean()
    X, y = df.drop(columns="class"), df["class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
