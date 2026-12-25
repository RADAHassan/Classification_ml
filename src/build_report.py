"""Génère report/Rapport_Atelier2_Classification.pdf (rapport imprimable)."""
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, Preformatted)
from common import *

p1 = json.load(open(RES / "part1.json")); p2 = json.load(open(RES / "part2.json"))
desc = pd.read_csv(RES / "describe.csv", index_col=0).round(2)
comp = pd.read_csv(RES / "comparison.csv", index_col=0)
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, alignment=4)
H1, H2, T = ss["Heading1"], ss["Heading2"], ss["Title"]
S = []
def P(t): S.append(Paragraph(t, B)); S.append(Spacer(1, 6))
def IMG(f, w=15.5):
    from PIL import Image as PI
    iw, ih = PI.open(FIG / f).size; S.append(Image(str(FIG / f), w * cm, w * cm * ih / iw)); S.append(Spacer(1, 8))
def TAB(df, idx=True, fs=8):
    d = df.reset_index() if idx else df
    t = Table([list(d.columns)] + d.astype(str).values.tolist(), repeatRows=1)
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), fs), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("GRID", (0, 0), (-1, -1), .3, colors.grey)]))
    S.append(t); S.append(Spacer(1, 8))

S += [Spacer(1, 3 * cm), Paragraph("Université Abdelmalek Essaadi<br/>Faculté des Sciences et Techniques de Tanger<br/>Département Génie Informatique — Cycle Ingénieur LSI S4", T),
      Spacer(1, 1 * cm), Paragraph("Machine Learning — Atelier 2 « Classification »", T),
      Paragraph("Pima Indians Diabetes — 2023/2024<br/>Encadrant : Pr. EL AACHAK Lotfi", ss["Heading3"]), PageBreak()]

S.append(Paragraph("1. Introduction", H1))
P("L'objectif est de pratiquer la classification supervisée sur le jeu de données <b>Pima Indians Diabetes</b> : explorer et préparer les données, "
  "sélectionner les variables, entraîner et comparer plusieurs algorithmes puis des méthodes d'ensemble. Outils : Python, pandas, scikit-learn, matplotlib. "
  "Tout le code est reproductible (graine aléatoire = 42) dans le dossier <font face='Courier'>src/</font>.")

S.append(Paragraph("Partie 1 — Visualisation, sélection de variables, normalisation", H1))
S.append(Paragraph("1.1 Exploration", H2))
P(f"Le jeu contient <b>{p1['shape'][0]} patientes</b> et <b>{p1['shape'][1]-1} variables</b> numériques (preg = grossesses, plas = glucose, pres = pression artérielle, "
  f"skin = pli cutané, test = insuline, mass = IMC, pedi = fonction de pedigree diabétique, age) plus la cible <i>class</i> (1 = diabétique). "
  f"Aucune valeur manquante formelle ({p1['missing_values']}) et aucun doublon ({p1['duplicates']}). "
  f"Les classes sont déséquilibrées : {p1['class_counts']['0']} non diabétiques (65,1 %) contre {p1['class_counts']['1']} diabétiques (34,9 %) ; "
  "un classifieur trivial prédisant toujours « sain » obtiendrait donc 65,1 % d'accuracy, ce qui est la référence à battre.")
P("<b>Valeurs aberrantes cachées :</b> plusieurs variables contiennent des 0 physiologiquement impossibles, qui codent en réalité des valeurs manquantes : "
  + ", ".join(f"{k} = {v}" for k, v in p1["zeros"].items() if v) + " zéros. Nous les remplaçons par NaN puis par la <b>médiane</b> (apprise sur le jeu d'entraînement dans les pipelines, pour éviter toute fuite de données).")
S.append(Paragraph("1.2 Résumé statistique et interprétation", H2))
TAB(desc)
P("<b>Interprétation.</b> (i) Les minima à 0 de plas, pres, skin, test et mass confirment les valeurs manquantes codées en 0 ; "
  "(ii) <i>test</i> (insuline) est très asymétrique (skew 2,27, max 846, écart-type 115 pour une moyenne de 80) et <i>pedi</i> aussi (skew 1,92) : de longues queues à droite ; "
  "(iii) <i>pres</i> a un skew négatif (-1,84) dû aux zéros ; (iv) les échelles diffèrent fortement (age ≈ 33, test ≈ 80, pedi ≈ 0,47), d'où la nécessité de normaliser pour KNN, SVM et ANN ; "
  "(v) corrélations avec la cible : plas 0,47 (la plus forte), mass 0,29, age 0,24, preg 0,22, pedi 0,17, test 0,13, skin 0,08, pres 0,07.")
S.append(Paragraph("1.3 Nuages de points", H2))
IMG("scatter_matrix.png", 14); IMG("histograms.png", 14); IMG("correlation.png", 11); IMG("scatter_pairs.png", 14)
P("La scatter matrix montre que les deux classes se chevauchent largement : aucune paire de variables ne les sépare linéairement. Le glucose (plas) est la variable la plus discriminante "
  "(les points rouges se concentrent à glucose élevé), suivie de l'IMC et de l'âge. On s'attend donc à une accuracy plafonnant autour de 75-80 %.")
S.append(Paragraph("1.4 Sélection de variables", H2))
fs = p1["feature_selection"]
tab = pd.DataFrame({"chi2": fs["univariate_chi2"], "RFE rang": fs["rfe_ranking"], "ExtraTrees": fs["extratrees_importance"], "PCA |PC1|": {k: abs(v) for k, v in fs["pca_pc1_loadings"].items()}})
TAB(tab.round(3))
IMG("feature_selection.png", 14); IMG("pca.png", 9)
P(f"<b>Univariate (χ²)</b> retient {fs['univariate_top4']} ; <b>RFE</b> (régression logistique) retient {fs['rfe_top4']} ; <b>ExtraTrees</b> classe plas (0,237) très loin devant mass (0,142), age (0,135), pedi (0,112), preg (0,106). "
  f"<b>PCA</b> : 4 composantes expliquent {fs['pca_cumulative'][3]*100:.0f} % de la variance, 6 en expliquent {fs['pca_cumulative'][5]*100:.0f} % — les données sont peu redondantes (PC1 ne capte que {fs['pca_explained_variance_ratio'][0]*100:.1f} %), la réduction apporte peu. "
  "<b>Synthèse :</b> <i>plas</i> est sélectionnée par les quatre méthodes ; <i>mass</i> et <i>age</i>/<i>preg</i> suivent. Le χ² favorise à tort <i>test</i> car cette variable a une grande échelle (le χ² n'est pas invariant à l'échelle). "
  "Comme le jeu ne compte que 8 variables et que les gains sont faibles, nous avons conservé les 8 variables pour l'entraînement.")
S.append(Paragraph("1.5 Normalisation", H2))
IMG("normalization.png", 14)
P("Toutes les variables sont mises à l'échelle avec <b>StandardScaler</b> (moyenne 0, écart-type 1), indispensable pour les algorithmes à distance ou à gradient (KNN, SVM, ANN, régression logistique). "
  "Les arbres et le Bayésien naïf n'en ont pas besoin mais elle ne les pénalise pas. La normalisation est intégrée dans chaque pipeline (apprise uniquement sur le train). "
  "Le fichier normalisé complet est fourni dans <font face='Courier'>results/diabetes_standardized.csv</font>.")

S.append(PageBreak()); S.append(Paragraph("Partie 2 — Classification et choix de l'algorithme", H1))
S.append(Paragraph("2.1 Protocole", H2))
P(f"Séparation stratifiée 80/20 : <b>{p2['train_size']} échantillons d'entraînement</b> et <b>{p2['test_size']} de test</b> (même proportion de diabétiques, ≈ 35 %). "
  "Algorithmes : KNN (k=15), arbre de décision (profondeur 4), ANN (MLP 16-8), Naive Bayes gaussien, SVM à noyaux <b>linéaire, polynomial (degré 3) et gaussien (RBF)</b>, "
  "soit 7 algorithmes ; le 8ᵉ est la <b>régression logistique</b> (référence classique du spot-checking, ajoutée car l'énoncé parle de 8 algorithmes). "
  "Chaque modèle est un pipeline (imputation médiane → normalisation → classifieur) sauvegardé avec joblib dans <font face='Courier'>models/</font> (8 fichiers + 4 ensembles) puis rechargé : les prédictions rechargées sont identiques (vérifié par assertion).")
S.append(Paragraph("2.2 Évaluation sur le jeu de test", H2))
ev = comp[comp.type == "simple"][["accuracy", "log_loss", "auc", "precision_1", "recall_1", "f1_1"]]
TAB(ev)
IMG("confusion_matrices.png", 16); IMG("roc.png", 11)
S.append(Paragraph("Rapports de classification détaillés", H2))
for k in ["KNN", "DecisionTree", "ANN", "NaiveBayes", "SVM_linear", "SVM_poly", "SVM_rbf", "LogisticRegression"]:
    S.append(Paragraph(f"{k} — matrice de confusion [[TN, FP],[FN, TP]] = {p2['cms'][k]}", B))
    S.append(Preformatted(p2["reports"][k], ss["Code"], maxLineLength=90))
P("<b>Interprétation.</b> Les accuracies vont de 70 % à 79 % (référence triviale : 65 %). L'arbre de décision a la meilleure accuracy test (78,6 %) mais la <b>pire log-loss (0,77)</b> : "
  "ses probabilités (feuilles pures) sont très sur-confiantes. Naive Bayes a aussi une mauvaise log-loss (0,94) car l'indépendance supposée entre variables corrélées produit des probabilités extrêmes. "
  "En qualité de classement, la meilleure <b>AUC</b> est celle de l'ANN (0,819), puis SVM linéaire, régression logistique et KNN (≈ 0,81) ; l'arbre (0,79) et Naive Bayes (0,76) sont derniers. "
  "La meilleure log-loss revient à KNN (0,498). Le <b>rappel de la classe diabétique</b> est le point faible : le SVM polynomial ne détecte que 37 % des diabétiques (précision 67 %), le SVM linéaire 48 %, "
  "alors que l'arbre en détecte 69 %. Dans un contexte médical, où manquer un malade (faux négatif) coûte plus cher qu'une fausse alerte, le rappel et le F1 sont plus pertinents que l'accuracy seule, "
  "et un seuil de décision plus bas serait à envisager. Attention : avec 154 patientes de test, un écart de 1 patiente vaut 0,65 point d'accuracy ; les différences de 1-3 points entre modèles ne sont pas significatives, d'où le spot-checking par validation croisée.")

S.append(Paragraph("2.3 Spot-checking (validation croisée stratifiée 10 plis)", H2))
IMG("spot_checking.png", 15)
TAB(comp[["cv_mean", "cv_std", "accuracy", "type"]].sort_values("cv_mean", ascending=False))
P("La validation croisée, bien plus stable que le split unique, change le classement : <b>la régression logistique (79,0 %), le SVM linéaire (78,7 %) et le SVM RBF (77,7 %)</b> sont les meilleurs, KNN suit (77,4 %). "
  "À l'inverse, l'arbre de décision, premier sur le test (78,6 %), n'a que 74,4 % en CV : son bon score test était en partie dû à la chance du découpage. L'ANN est le moins bon (71,8 %) et le plus variable (σ = 5,2 %) ; "
  "avec si peu de données (614 exemples), le réseau sur-apprend. Les frontières de décision sont donc plutôt proches de linéaires, ce qui est cohérent avec la nature du problème (glucose, IMC, âge agissent de façon quasi additive). "
  "Les écarts-types de 3-5 points montrent que les cinq premiers modèles sont statistiquement indiscernables.")

S.append(Paragraph("2.4 Rechargement des modèles et prédiction", H2))
P("Les modèles sont rechargés depuis le disque avec <font face='Courier'>joblib.load</font> et prédisent le jeu de test. Les accuracies obtenues sont strictement identiques à celles de la section 2.2 "
  "(" + ", ".join(f"{k} {v*100:.1f} %" for k, v in p2["reload_acc"].items()) + "). Le script <font face='Courier'>src/predict_saved.py</font> refait cette étape de façon autonome.")

S.append(Paragraph("2.5 Apprentissage d'ensemble : bagging, stacking, boosting", H2))
P("<b>Bagging</b> : 200 arbres non élagués entraînés sur des échantillons bootstrap, vote majoritaire (réduit la variance). "
  "<b>Stacking</b> : KNN, arbre, Naive Bayes et SVM-RBF comme apprenants de base, méta-modèle régression logistique entraîné sur leurs prédictions croisées (5 plis). "
  "<b>Boosting</b> : AdaBoost (200 souches) et Gradient Boosting (150 arbres de profondeur 3, taux 0,05) qui corrigent séquentiellement les erreurs.")
ee = comp[comp.type == "ensemble"][["accuracy", "log_loss", "auc", "recall_1", "f1_1", "cv_mean", "cv_std"]]
TAB(ee)
IMG("final_comparison.png", 13)
S.append(Paragraph("2.6 Comparaison ensembles / algorithmes simples", H2))
P("<b>Test :</b> le stacking (75,3 %), le Gradient Boosting (74,7 %) et le bagging/AdaBoost (73,4 %) dépassent la moyenne des 8 algorithmes simples (≈ 72,6 %) mais pas l'arbre seul (78,6 %). "
  "Les ensembles sont en revanche <b>les meilleurs en qualité probabiliste</b> : Gradient Boosting a la meilleure AUC (0,830) et la meilleure log-loss (0,488) de tous les modèles, et bagging résout le problème de sur-confiance de l'arbre (log-loss 0,51 contre 0,77). "
  "<b>Validation croisée :</b> stacking 76,4 % et AdaBoost 76,6 % sont au niveau des bons modèles simples, mais <b>aucun ensemble ne bat la régression logistique (79,0 %)</b> ; bagging et gradient boosting (≈ 75 %) font moins bien. "
  "<b>Conclusion :</b> sur ce petit jeu bruité (≈ 770 lignes, classes très chevauchantes), les ensembles stabilisent les prédictions (écart-type plus faible pour bagging 3,3 % et AdaBoost 3,1 %) et améliorent la calibration/AUC, "
  "mais ne dépassent pas un simple modèle linéaire en accuracy : le plafond est dû au bruit des données plutôt qu'à la capacité des modèles.")

S.append(Paragraph("3. Conclusion", H1))
P("Le pré-traitement (correction des zéros, normalisation) est l'étape la plus importante de ce jeu. Le glucose est de loin la variable la plus informative. "
  "En validation croisée, la <b>régression logistique et le SVM linéaire (≈ 79 %)</b> sont les modèles les plus performants et les plus simples ; pour une bonne estimation de probabilité (AUC, log-loss), le <b>Gradient Boosting</b> est préférable. "
  "Limites : un seul découpage test de 154 exemples, hyperparamètres fixés manuellement (pas de recherche par grille) ; ces points seraient à améliorer. "
  "Source des données : copie publique du jeu Pima Indians Diabetes (UCI/NIDDK, 768 lignes) identique à celle de Kaggle, qui nécessite une connexion.")

(ROOT / "report").mkdir(exist_ok=True)
SimpleDocTemplate(str(ROOT / "report" / "Rapport_Atelier2_Classification.pdf"), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                  topMargin=2*cm, bottomMargin=2*cm, title="Atelier 2 Classification").build(S)
print("ok")
