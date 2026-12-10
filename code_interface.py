import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import logging
import argparse
import sys
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve, auc, 
                             precision_recall_curve, average_precision_score)
import streamlit as st
import plotly.express as px
import joblib

# --- CONFIGURATION LOGS ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 0. ARGUMENTS CONFIGURABLES ---
parser = argparse.ArgumentParser(description="Pipeline ML + Fuzzy + Hybride")
parser.add_argument("--dataset", type=str, default="E-Commerce-Return.csv", help="Chemin du dataset CSV")
parser.add_argument("--seuil", type=float, default=0.1, help="Seuil d'ambiguïté pour le modèle hybride")
parser.add_argument("--ml_model", type=str, default="xgb", choices=["rf","lr","xgb","svm"], help="Modèle ML à utiliser")

# ✅ Fix pour Jupyter : ignorer les arguments parasites (-f ...)
args, unknown = parser.parse_known_args()

# ✅ Normalisation du nom du modèle
ml_model_name = args.ml_model.strip().upper()

# --- 1. CHARGEMENT DES DONNEES ---
try:
    df = pd.read_csv(args.dataset, na_values=['', ' ', 'NaN', 'None', 'NULL'])
    logging.info(f"Dataset chargé avec succès : {df.shape[0]} lignes et {df.shape[1]} colonnes")
except Exception as e:
    logging.error("Erreur lors du chargement du dataset : " + str(e))
    raise

# --- 2. NETTOYAGE ET PREPROCESSING ---
colonnes_attendues = ['Product_Price', 'User_Age','User_Location','Shipping_Method',
                      'Time_Spent_on_Site','Number_of_Product_Views','Customer_Review_Score',
                      'Product_Color','Is_Returned']

for col in colonnes_attendues:
    if col not in df.columns:
        logging.error(f"Colonne manquante dans le dataset : {col}")
        raise ValueError(f"Colonne manquante : {col}")

df_RBF = df[colonnes_attendues].copy()

# Colonnes numériques et catégorielles
num_cols = ['Product_Price', 'User_Age', 'Time_Spent_on_Site', 
            'Number_of_Product_Views', 'Customer_Review_Score']
cat_cols = ['User_Location','Shipping_Method','Product_Color']

# Encodage catégoriel
for col in cat_cols:
    df_RBF[col] = df_RBF[col].astype('category').cat.codes

# Normalisation
scaler = MinMaxScaler()
df_RBF[num_cols] = scaler.fit_transform(df_RBF[num_cols])

# --- 3. DIVISION EN TRAIN / TEST ---
colonnes = list(df_RBF.columns)
try:
    df_train = pd.read_csv('FISPROdataset.xls.lrn.sample.0', sep=',', header=None, names=colonnes)
    df_test = pd.read_csv('FISPROdataset.xls.tst.sample.0', sep=',', header=None, names=colonnes)
except Exception as e:
    logging.error("Erreur lors du chargement des fichiers FISPro : " + str(e))
    raise

X_train, Y_train = df_train.iloc[:, :-1], df_train.iloc[:, -1]
X_test, Y_test = df_test.iloc[:, :-1], df_test.iloc[:, -1]

# --- 4. ENTRAÎNEMENT DES MODELES ML ---
models = {
    "rf": RandomForestClassifier(n_estimators=100, random_state=42),
    "lr": LogisticRegression(max_iter=1000),
    "xgb": XGBClassifier(random_state=42),
    "svm": SVC(kernel='rbf', C=1, gamma='scale', probability=True)
}

if args.ml_model not in models:
    logging.error(f"Modèle {args.ml_model} non reconnu")
    raise ValueError("Choisir parmi: rf, lr, xgb, svm")

clf = models[args.ml_model]
clf.fit(X_train, Y_train)
Y_test_pred_ml = clf.predict(X_test)
Y_proba_ml = clf.predict_proba(X_test)[:,1]

logging.info(f"Modèle ML utilisé : {ml_model_name}")
# --- 5. LECTURE DES RESULTATS DU MODELE FLOU (FISPro) ---
try:
    fuzzytest = pd.read_csv("result", sep=r'\s+', engine='python', header=0)
    if 'OBS' not in fuzzytest.columns:
        expected_cols = ['OBS','INF','Al','MF1','MF2','Err','Bl','CErr2']
        fuzzytest = pd.read_csv("result", sep=r'\s+', engine='python', header=None, names=expected_cols)
    for c in fuzzytest.columns:
        fuzzytest[c] = pd.to_numeric(fuzzytest[c], errors='coerce')
    fuzzy_test_pred = np.array(fuzzytest['INF'])
    fuzzy_test_proba = np.array(fuzzytest['MF2'])
    logging.info("Résultats Fuzzy chargés avec succès")
except Exception as e:
    logging.error("Erreur lecture FISPro : " + str(e))
    raise

# --- 6. MODELE HYBRIDE ---
hybrid_pred, hybrid_proba = [], []

for i in range(len(Y_test)):
    if args.seuil < Y_proba_ml[i] < 1 - args.seuil:
        hybrid_pred.append(int(fuzzy_test_pred[i]))
        hybrid_proba.append(fuzzy_test_proba[i])
    else:
        hybrid_pred.append(int(Y_proba_ml[i] >= 0.5))
        hybrid_proba.append(Y_proba_ml[i])

hybrid_pred, hybrid_proba = np.array(hybrid_pred), np.array(hybrid_proba)

# --- 7. EVALUATION & METRICS ---
def eval_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_proba)
    }

metrics_ml = eval_metrics(Y_test, Y_test_pred_ml, Y_proba_ml)
metrics_fuzzy = eval_metrics(Y_test, fuzzy_test_pred, fuzzy_test_proba)
metrics_hybrid = eval_metrics(Y_test, hybrid_pred, hybrid_proba)

df_metrics = pd.DataFrame([metrics_ml, metrics_fuzzy, metrics_hybrid],
                          index=[ml_model_name,"Fuzzy","Hybrid"])
logging.info("\n" + df_metrics.to_string())

# --- 8. SORTIE JSON ---
results = []
for i in range(len(Y_test)):
    if args.seuil < Y_proba_ml[i] < 1 - args.seuil:
        model_used = "Fuzzy"
        explanation = "Fuzzy model used for ambiguous cases"
    else:
        model_used = ml_model_name
        explanation = f"{ml_model_name} used for clear predictions"

    results.append({
        "Index": i,
        "True": int(Y_test.iloc[i]),
        "Prediction": int(hybrid_pred[i]),
        "Confidence": float(hybrid_proba[i]),
        "Model_Used": model_used,
        "Explanation": explanation
    })

with open("predictions_hybrid.json", "w") as f:
    json.dump(results, f, indent=4)
logging.info("Fichier JSON de sortie créé : predictions_hybrid.json")

# --- 9. COURBES ROC & PRECISION-RECALL HYBRIDE ---
fpr, tpr, _ = roc_curve(Y_test, hybrid_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color="blue", lw=2, label=f"Hybrid Model (AUC={roc_auc:.6f})")
plt.plot([0,1],[0,1], 'k--')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC - Modèle Hybride")
plt.legend()
plt.savefig("roc_curve.png")
plt.close()

precision, recall, _ = precision_recall_curve(Y_test, hybrid_proba)
ap = average_precision_score(Y_test, hybrid_proba)
plt.figure(figsize=(6,5))
plt.plot(recall, precision, label=f"AP={ap:.6f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall - Modèle Hybride")
plt.legend()
plt.grid(True)
plt.savefig("pr_curve.png")
plt.close()




import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.svm import SVC
import logging
import plotly.express as px
import io

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ------------------------ Pipeline Hybride ------------------------
class HybridPipeline:
    def __init__(self, ml_model="xgb", seuil=0.1):
        self.ml_model_name = ml_model.upper() if ml_model is not None else None
        self.seuil = seuil
        self.scaler = MinMaxScaler()
        self.models = {
            "RF": RandomForestClassifier(n_estimators=100, random_state=42),
            "LR": LogisticRegression(max_iter=1000),
            "XGB": XGBClassifier(random_state=42),
            "SVM": SVC(kernel='rbf', C=1, gamma='scale', probability=True)
        }
        self.clf = self.models[self.ml_model_name] if self.ml_model_name in self.models else None

    def fit(self, X_train, Y_train):
        if self.clf is not None:
            logging.info(f"Entraînement du modèle {self.ml_model_name}")
            self.clf.fit(X_train, Y_train)

    def predict(self, X, fuzzy_pred=None, fuzzy_proba=None):
        if self.clf is None:
            if fuzzy_pred is not None and fuzzy_proba is not None:
                return np.array(fuzzy_pred), np.array(fuzzy_proba)
            else:
                return np.zeros(len(X), dtype=int), np.zeros(len(X), dtype=float)

        Y_proba_ml = self.clf.predict_proba(X)[:, 1]
        Y_pred_ml = (Y_proba_ml >= 0.5).astype(int)

        if fuzzy_pred is not None and fuzzy_proba is not None:
            hybrid_pred, hybrid_proba = [], []
            for i in range(len(X)):
                if self.seuil < Y_proba_ml[i] < 1 - self.seuil:
                    hybrid_pred.append(int(fuzzy_pred[i]))
                    hybrid_proba.append(fuzzy_proba[i])
                else:
                    hybrid_pred.append(int(Y_pred_ml[i]))
                    hybrid_proba.append(Y_proba_ml[i])
            return np.array(hybrid_pred), np.array(hybrid_proba), Y_pred_ml, Y_proba_ml

        return Y_pred_ml, Y_proba_ml

# ------------------------ Fonction Décision Hybride ------------------------
def hybrid_decision(ml_prob, fuzzy_pred, fuzzy_proba, seuil=0.1):
    if seuil <= ml_prob <= 1 - seuil:
        return int(fuzzy_pred), float(fuzzy_proba), "Fuzzy"
    else:
        return int(ml_prob >= 0.5), float(ml_prob), "ML"

# ------------------------ Fonction Masque Fuzzy sécurisé ------------------------
def safe_fuzzy_mask(fuzzy_full, case_dict, tol=1e-6, decimals=6):
    mask = pd.Series(True, index=fuzzy_full.index)
    for col in ["Product_Price", "User_Age", "User_Location", "Shipping_Method",
                "Time_Spent_on_Site", "Number_of_Product_Views", "Customer_Review_Score", "Product_Color"]:
        if col in fuzzy_full.columns:
            val = case_dict.get(col, None)
            if pd.api.types.is_numeric_dtype(fuzzy_full[col]):
                try:
                    col_vals = fuzzy_full[col].astype(float).round(decimals)
                    val_num = round(float(val), decimals)
                    mask &= (col_vals - val_num).abs() < tol
                except Exception as e:
                    print(f"[DEBUG MASK NUM] col={col} | val={val} | err={e}")
                    mask &= False
            else:
                mask &= fuzzy_full[col].astype(str).str.strip() == str(val).strip()
    return mask

# ------------------------ Interface Streamlit ------------------------
st.set_page_config(page_title="Prédiction des Retours Produits", layout="wide")
st.title("🔮 Moteur conversationnel intélligent de Prédiction des Retours Produits")

mode = st.selectbox("Choisir le mode de prédiction", ["ML", "Fuzzy", "Hybride"])
selected_model = "xgb" if mode == "Hybride" else st.selectbox(
    "Choisir le modèle de Machine Learning (ML)", ["rf", "lr", "xgb", "svm"]) if mode == "ML" else None

# --- Import CSV Fuzzy ---
try:
    fuzzy_result = pd.read_csv("result", sep=r'\s+', engine='python', header=0)
    fuzzy_result['INF'] = pd.to_numeric(fuzzy_result['INF'], errors='coerce')
    fuzzy_result['MF2'] = pd.to_numeric(fuzzy_result['MF2'], errors='coerce')
except:
    fuzzy_result = pd.DataFrame(columns=['INF', 'MF2'])

# --- Cas Manuel ---
if st.checkbox("📝 Saisir un cas manuellement"):
    st.subheader("Entrer un nouveau cas transformé")
    case_dict = {
        "Product_Price": st.number_input("Prix du produit (0-1)", 0.0, 1.0, 0.091, format="%.6f"),
        "User_Age": st.number_input("Âge de l’utilisateur (0-1)", 0.0, 1.0, 0.483, format="%.6f"),
        "User_Location": st.selectbox("Localisation (code)", list(range(10))),
        "Shipping_Method": st.selectbox("Méthode de livraison (code)", list(range(5))),
        "Time_Spent_on_Site": st.number_input("Temps sur le site (0-1)", 0.0, 1.0, 0.305, format="%.6f"),
        "Number_of_Product_Views": st.number_input("Nombre de vues produit (0-1)", 0.0, 1.0, 0.357, format="%.6f"),
        "Customer_Review_Score": st.number_input("Score client (0-1)", 0.0, 1.0, 0.500, format="%.6f"),
        "Product_Color": st.selectbox("Couleur du produit (code)", list(range(11)))
    }
    df_case = pd.DataFrame([case_dict])

    # ✅ Conversion en float
    df_case = df_case.apply(pd.to_numeric, errors="coerce").astype(float).fillna(0.0)

    if st.button("🔮 Prédire ce cas"):
        pipeline = HybridPipeline(ml_model=selected_model if mode != "Fuzzy" else None)
        if mode != "Fuzzy":
            pipeline.fit(X_train, Y_train)  # ⚠️ X_train et Y_train doivent exister
        ml_pred, ml_proba = pipeline.predict(df_case)
        ml_prob_val = ml_proba[0]

        fuzzy_full = pd.concat([
            X_test.reset_index(drop=True),
            Y_test.reset_index(drop=True),
            fuzzy_result.reset_index(drop=True)
        ], axis=1)

        mask = safe_fuzzy_mask(fuzzy_full, case_dict)
        fuzzy_match = fuzzy_full[mask]

        if not fuzzy_match.empty:
            fuzzy_pred_val = int(fuzzy_match["INF"].values[0])
            fuzzy_proba_val = float(fuzzy_match["MF2"].values[0])
        else:
            fuzzy_pred_val, fuzzy_proba_val = ml_pred[0], ml_prob_val

        if mode == "Hybride":
            pred, proba, model_used = hybrid_decision(ml_prob_val, fuzzy_pred_val, fuzzy_proba_val, seuil=0.1)
        elif mode == "ML":
            pred, proba, model_used = int(ml_prob_val >= 0.5), ml_prob_val, selected_model.upper()
        else:
            pred, proba, model_used = fuzzy_pred_val, fuzzy_proba_val, "Fuzzy"

        st.markdown(f"**Résultat final :** {pred} | Confiance : {proba:.2f} | Modèle : {model_used}")

# ------------------------ Import CSV pour prédiction ------------------------
if st.checkbox("📁 Importer un fichier CSV déjà transformé"):
    uploaded_file = st.file_uploader("Choisir un CSV", type="csv")
    if uploaded_file:
        content = uploaded_file.read().decode('utf-8')
        try:
            df_input = pd.read_csv(io.StringIO(content), sep=',', engine='python')
        except pd.errors.ParserError:
            df_input = pd.read_csv(io.StringIO(content), sep=',', engine='python')

        df_input.columns = df_input.columns.str.strip()
        if len(df_input.columns) == 1:
            df_input = df_input[df_input.columns[0]].str.split(',', expand=True)
            df_input.columns = [col.strip() for col in X_train.columns]

        st.write("Aperçu :", df_input.head())

        missing_cols = [c for c in X_train.columns if c not in df_input.columns]
        if missing_cols:
            st.error(f"⚠️ Colonnes manquantes dans le CSV : {missing_cols}")
        else:
            df_input_model = df_input[X_train.columns].copy()

            # ✅ Conversion en float
            df_input_model = df_input_model.apply(pd.to_numeric, errors="coerce").astype(float).fillna(0.0)

            if st.button("🔮 Prédire tout le CSV"):
                pipeline = HybridPipeline(ml_model=selected_model if mode != "Fuzzy" else None, seuil=0.1)
                if mode != "Fuzzy":
                    pipeline.fit(X_train, Y_train)
                    ml_preds, ml_probs = pipeline.predict(df_input_model)
                else:
                    ml_preds, ml_probs = np.zeros(len(df_input_model), dtype=int), np.zeros(len(df_input_model), dtype=float)

                results = []
                fuzzy_full = pd.concat([
                    X_test.reset_index(drop=True),
                    Y_test.reset_index(drop=True),
                    fuzzy_result.reset_index(drop=True)
                ], axis=1)

                tol = 1e-6
                for i, row in df_input_model.iterrows():
                    mask = safe_fuzzy_mask(fuzzy_full, row.to_dict(), tol=tol)
                    fuzzy_match = fuzzy_full[mask]

                    if not fuzzy_match.empty:
                        fuzzy_pred_val = int(fuzzy_match["INF"].values[0])
                        fuzzy_proba_val = float(fuzzy_match["MF2"].values[0])
                    else:
                        if mode in ["Fuzzy", "Hybride"]:
                            st.warning(f"⚠️ L'instance {i} absente de FISPro → fallback ML")
                        fuzzy_pred_val, fuzzy_proba_val = ml_preds[i], ml_probs[i]

                    ml_prob_val = ml_probs[i]
                    if mode == "Hybride":
                        pred, proba, model_used = hybrid_decision(ml_prob_val, fuzzy_pred_val, fuzzy_proba_val, seuil=0.1)
                    elif mode == "ML":
                        pred, proba, model_used = int(ml_prob_val >= 0.5), ml_prob_val, selected_model.upper()
                    else:
                        pred, proba, model_used = fuzzy_pred_val, fuzzy_proba_val, "Fuzzy"

                    results.append({
                        "Index": i,
                        "Prediction": pred,
                        "Confiance": proba,
                        "Modèle": model_used,
                        "ML_Prob": ml_prob_val,
                        "Fuzzy_Prob": fuzzy_proba_val
                    })

                df_results = pd.DataFrame(results)
                st.subheader("📊 Résultats globaux")
                st.dataframe(df_results)
st.write("---")
st.write("✅ Interface Streamlit prête à l’usage avec choix du modèle ML et logique hybride.")
