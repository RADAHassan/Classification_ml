"""Charge les modèles sauvegardés et prédit le jeu de test."""
import joblib
from sklearn.metrics import accuracy_score
from common import *
_, Xte, _, yte = split()
for f in sorted(MODELS.glob("*.joblib")):
    print(f"{f.stem:28s} accuracy test = {accuracy_score(yte, joblib.load(f).predict(Xte)):.4f}")
