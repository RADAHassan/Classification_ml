# Atelier 2 — Classification (Pima Indians Diabetes)

- `data/diabetes.csv` : jeu de données (768 × 9)
- `src/part1.py` : exploration, statistiques, scatter matrix, sélection de variables (χ², PCA, RFE, importance), normalisation
- `src/part2.py` : 8 algorithmes (KNN, arbre, ANN, Naive Bayes, SVM linéaire/poly/RBF, régression logistique), sauvegarde, métriques, spot-checking, bagging/stacking/boosting
- `src/predict_saved.py` : recharge les modèles `models/*.joblib` et prédit le test
- `src/build_report.py` : génère `report/Rapport_Atelier2_Classification.pdf`
- `figures/`, `results/` : sorties

```
pip install -r requirements.txt
cd src && python part1.py && python part2.py && python predict_saved.py && python build_report.py
```

Résultat clé (CV 10 plis) : régression logistique ≈ 79 %, SVM linéaire ≈ 78,7 %; Gradient Boosting a la meilleure AUC (0,83). Voir le rapport PDF.
