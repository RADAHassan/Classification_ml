"""Partie 2 : entraînement, sauvegarde, évaluation, spot-checking, ensembles."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, log_loss,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from common import *

Xtr, Xte, ytr, yte = split()
print("train", Xtr.shape, "test", Xte.shape, ytr.mean().round(3), yte.mean().round(3))


def pipe(clf):  # imputation (médiane) + normalisation apprises sur le train uniquement
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


base = {
    "KNN": KNeighborsClassifier(n_neighbors=15),
    "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
    "ANN": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=SEED),
    "NaiveBayes": GaussianNB(),
    "SVM_linear": SVC(kernel="linear", probability=True, random_state=SEED),
    "SVM_poly": SVC(kernel="poly", degree=3, probability=True, random_state=SEED),
    "SVM_rbf": SVC(kernel="rbf", probability=True, random_state=SEED),
    "LogisticRegression": LogisticRegression(max_iter=1000),
}
models = {k: pipe(v) for k, v in base.items()}

# 1-2. Entraînement + sauvegarde
for k, m in models.items():
    m.fit(Xtr, ytr)
    joblib.dump(m, MODELS / f"{k}.joblib")

# 3. Évaluation
def evaluate(m, name, store):
    p, pr = m.predict(Xte), m.predict_proba(Xte)[:, 1]
    r = dict(model=name, accuracy=accuracy_score(yte, p), log_loss=log_loss(yte, pr), auc=roc_auc_score(yte, pr))
    rep = classification_report(yte, p, output_dict=True)
    r.update(precision_1=rep["1"]["precision"], recall_1=rep["1"]["recall"], f1_1=rep["1"]["f1-score"])
    store[name] = dict(cm=confusion_matrix(yte, p).tolist(),
                       report=classification_report(yte, p, target_names=["sain", "diabétique"]), proba=pr)
    return r

store, rows = {}, []
for k, m in models.items():
    rows.append(evaluate(m, k, store))
ev = pd.DataFrame(rows).set_index("model").round(4)
print(ev)

# 4. Spot-checking (10-fold stratifié sur le train)
kf = StratifiedKFold(10, shuffle=True, random_state=SEED)
def spot(ms):
    return {k: cross_val_score(m, Xtr, ytr, cv=kf, scoring="accuracy") for k, m in ms.items()}
cv = spot(models)

# 5. Recharger les modèles sauvegardés et prédire le jeu de test
loaded = {k: joblib.load(MODELS / f"{k}.joblib") for k in models}
reload_acc = {k: accuracy_score(yte, m.predict(Xte)) for k, m in loaded.items()}
assert all(abs(reload_acc[k] - ev.loc[k, "accuracy"]) < 1e-4 for k in models)

# 6. Ensemble learning
tree = DecisionTreeClassifier(max_depth=4, random_state=SEED)
ens = {
    "Bagging": pipe(BaggingClassifier(DecisionTreeClassifier(random_state=SEED), n_estimators=200, random_state=SEED)),
    "Stacking": pipe(StackingClassifier(
        estimators=[("knn", KNeighborsClassifier(15)), ("dt", tree), ("nb", GaussianNB()),
                    ("svm", SVC(kernel="rbf", probability=True, random_state=SEED))],
        final_estimator=LogisticRegression(max_iter=1000), cv=5)),
    "AdaBoost": pipe(AdaBoostClassifier(n_estimators=200, learning_rate=.5, random_state=SEED)),
    "GradientBoosting": pipe(GradientBoostingClassifier(n_estimators=150, learning_rate=.05, max_depth=3, random_state=SEED)),
}
erows = []
for k, m in ens.items():
    m.fit(Xtr, ytr); joblib.dump(m, MODELS / f"ensemble_{k}.joblib")
    erows.append(evaluate(m, k, store))
eev = pd.DataFrame(erows).set_index("model").round(4)
cv.update(spot(ens))
print(eev)

# 7. Comparaison finale
allev = pd.concat([ev.assign(type="simple"), eev.assign(type="ensemble")])
allev["cv_mean"] = [cv[k].mean() for k in allev.index]
allev["cv_std"] = [cv[k].std() for k in allev.index]
allev = allev.round(4).sort_values("accuracy", ascending=False)
allev.to_csv(RES / "comparison.csv")
print(allev)

# Figures
plt.figure(figsize=(10, 5))
order = list(cv)
plt.boxplot([cv[k] for k in order], tick_labels=order); plt.xticks(rotation=40, ha="right")
plt.ylabel("Accuracy (10-fold CV)"); plt.title("Spot-checking : 8 algorithmes + 4 ensembles")
plt.axvline(8.5, color="gray", ls="--"); plt.tight_layout(); plt.savefig(FIG / "spot_checking.png", dpi=110); plt.close()
fig, axs = plt.subplots(3, 4, figsize=(14, 10))
for ax, k in zip(axs.ravel(), order):
    ConfusionMatrixDisplay(np.array(store[k]["cm"]), display_labels=["sain", "diab."]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(k)
plt.tight_layout(); plt.savefig(FIG / "confusion_matrices.png", dpi=100); plt.close()
plt.figure(figsize=(7, 6))
for k in order:
    f, t, _ = roc_curve(yte, store[k]["proba"]); plt.plot(f, t, label=f"{k} ({ev.loc[k,'auc'] if k in ev.index else eev.loc[k,'auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=7); plt.title("Courbes ROC (test)")
plt.tight_layout(); plt.savefig(FIG / "roc.png", dpi=110); plt.close()
plt.figure(figsize=(9, 4.5)); a = allev.sort_values("accuracy")
plt.barh(a.index, a.accuracy, color=["tab:orange" if t == "ensemble" else "tab:blue" for t in a.type])
plt.xlim(.6, .85); plt.xlabel("Accuracy (test)"); plt.title("Simples (bleu) vs ensembles (orange)")
plt.tight_layout(); plt.savefig(FIG / "final_comparison.png", dpi=110); plt.close()

json.dump({"train_size": len(Xtr), "test_size": len(Xte), "reload_acc": reload_acc,
           "reports": {k: v["report"] for k, v in store.items()}, "cms": {k: v["cm"] for k, v in store.items()}},
          open(RES / "part2.json", "w"), indent=1, ensure_ascii=False, default=float)
