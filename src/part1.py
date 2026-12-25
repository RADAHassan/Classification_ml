"""Partie 1 : visualisation, sélection de variables, normalisation."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import scatter_matrix
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from common import *

out = {}
raw = load_raw()
# 1. Exploration
out["shape"] = list(raw.shape)
out["dtypes"] = raw.dtypes.astype(str).to_dict()
out["head"] = raw.head().to_dict("records")
out["class_counts"] = raw["class"].value_counts().to_dict()
out["zeros"] = {c: int((raw[c] == 0).sum()) for c in raw.columns if c not in ("preg", "class")}
out["missing_values"] = int(raw.isna().sum().sum())
out["duplicates"] = int(raw.duplicated().sum())
# 2. Résumé statistique
desc = raw.describe().T
desc["skew"] = raw.skew()
desc.round(3).to_csv(RES / "describe.csv")
out["describe"] = desc.round(3).to_dict("index")
out["corr_with_class"] = raw.corr()["class"].drop("class").round(3).to_dict()
print(desc.round(2)); print(out["zeros"]); print(out["corr_with_class"])

# 3. Nuages de points
colors = raw["class"].map({0: "tab:blue", 1: "tab:red"})
scatter_matrix(raw.drop(columns="class"), c=colors, figsize=(13, 13), alpha=.6, diagonal="hist")
plt.suptitle("Scatter matrix (bleu = non diabétique, rouge = diabétique)", y=.91)
plt.savefig(FIG / "scatter_matrix.png", dpi=110, bbox_inches="tight"); plt.close()
raw.drop(columns="class").hist(figsize=(12, 8), bins=25); plt.tight_layout()
plt.savefig(FIG / "histograms.png", dpi=110); plt.close()
plt.figure(figsize=(7, 5)); plt.imshow(raw.corr(), cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(9), raw.columns, rotation=45); plt.yticks(range(9), raw.columns)
for i in range(9):
    for j in range(9):
        plt.text(j, i, f"{raw.corr().iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.title("Matrice de corrélation"); plt.tight_layout(); plt.savefig(FIG / "correlation.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(raw.plas, raw.mass, c=colors, alpha=.6); ax[0].set_xlabel("plas (glucose)"); ax[0].set_ylabel("mass (BMI)")
ax[1].scatter(raw.age, raw.plas, c=colors, alpha=.6); ax[1].set_xlabel("age"); ax[1].set_ylabel("plas")
plt.tight_layout(); plt.savefig(FIG / "scatter_pairs.png", dpi=110); plt.close()

# 4. Sélection de variables (données nettoyées : 0 -> NaN -> médiane)
df = load_clean()
X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df.drop(columns="class")), columns=df.columns[:-1])
y = df["class"]
names = list(X.columns)
fs = {}
# a) Univariate selection (chi2 sur données positives)
sk = SelectKBest(chi2, k=4).fit(X, y)
fs["univariate_chi2"] = dict(zip(names, sk.scores_.round(2)))
fs["univariate_top4"] = [n for n, m in zip(names, sk.get_support()) if m]
# b) PCA
Xs = StandardScaler().fit_transform(X)
pca = PCA().fit(Xs)
fs["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.round(3).tolist()
fs["pca_cumulative"] = np.cumsum(pca.explained_variance_ratio_).round(3).tolist()
fs["pca_pc1_loadings"] = dict(zip(names, pca.components_[0].round(3)))
plt.figure(figsize=(6, 4)); plt.bar(range(1, 9), pca.explained_variance_ratio_, label="par composante")
plt.plot(range(1, 9), np.cumsum(pca.explained_variance_ratio_), "ro-", label="cumulée")
plt.xlabel("Composante"); plt.ylabel("Variance expliquée"); plt.legend(); plt.title("PCA")
plt.tight_layout(); plt.savefig(FIG / "pca.png", dpi=110); plt.close()
# c) RFE
rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=4).fit(Xs, y)
fs["rfe_ranking"] = dict(zip(names, rfe.ranking_.tolist()))
fs["rfe_top4"] = [n for n, m in zip(names, rfe.support_) if m]
# d) Feature importance
et = ExtraTreesClassifier(n_estimators=300, random_state=SEED).fit(X, y)
fs["extratrees_importance"] = dict(zip(names, et.feature_importances_.round(3)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].barh(names, list(fs["univariate_chi2"].values())); ax[0].set_title("Univariate (chi2)")
ax[1].barh(names, et.feature_importances_); ax[1].set_title("Feature importance (ExtraTrees)")
plt.tight_layout(); plt.savefig(FIG / "feature_selection.png", dpi=110); plt.close()
out["feature_selection"] = fs
print(json.dumps(fs, indent=1, default=float))

# 5. Normalisation
Xn = pd.DataFrame(StandardScaler().fit_transform(X), columns=names)
Xm = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=names)
out["std_after"] = {"mean": Xn.mean().round(3).to_dict(), "std": Xn.std().round(3).to_dict()}
out["minmax_after"] = {"min": Xm.min().to_dict(), "max": Xm.max().to_dict()}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
X.boxplot(ax=ax[0]); ax[0].set_title("Avant normalisation"); Xn.boxplot(ax=ax[1]); ax[1].set_title("Après StandardScaler")
plt.tight_layout(); plt.savefig(FIG / "normalization.png", dpi=110); plt.close()
pd.concat([Xn, y], axis=1).to_csv(RES / "diabetes_standardized.csv", index=False)
json.dump(out, open(RES / "part1.json", "w"), indent=1, default=float)
