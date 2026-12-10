# Conception d’un moteur intelligent de prédiction des retours produits par modélisation probabiliste et apprentissage automatique

> Projet de fin d'année (PFA)

Moteur de prédiction des retours de produits en e-commerce qui combine
un modèle de Machine Learning (XGBoost, Random Forest, Régression logistique ou SVM)
et un système d'inférence floue (FISPro). Quand le modèle ML est « hésitant »
(probabilité proche de 0,5), la décision est confiée au modèle flou. Une interface
Streamlit permet de tester des cas.

## Structure du dépôt

```
.
├── code_interface.py                 # Pipeline ML + flou + hybride, interface Streamlit
├── E-Commerce-Return.csv             # Dataset principal
├── dataset_ecommerce_synthetic.csv   # Dataset synthétique
├── x_test.csv                        # Cas de test transformés
├── FISPROdataset.xls.lrn.sample.0    # Jeu d'apprentissage (FISPro)
├── FISPROdataset.xls.tst.sample.0    # Jeu de test (FISPro)
├── combineddistribution.fis          # Système d'inférence floue
├── result, resulttrain               # Sorties FISPro
├── notebooks/                        # Notebooks d'expérimentation
└── docs/                             # Rapport PDF et présentation
```

## Installation

```bash
git clone https://github.com/<votre-utilisateur>/moteur-intelligent-prediction-retours-produits.git
cd moteur-intelligent-prediction-retours-produits
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

Lancer l'interface Streamlit :

```bash
streamlit run code_interface.py
```

Options (à passer après `--`) :

| Option | Défaut | Description |
|---|---|---|
| `--dataset` | `E-Commerce-Return.csv` | Chemin du dataset CSV |
| `--ml_model` | `xgb` | Modèle ML : `rf`, `lr`, `xgb`, `svm` |
| `--seuil` | `0.1` | Seuil d'ambiguïté du modèle hybride |

Exemple : `streamlit run code_interface.py -- --ml_model rf --seuil 0.15`

> Les commandes doivent être lancées depuis la racine du dépôt (les fichiers FISPro sont lus avec des chemins relatifs).

## Documents

- Rapport : [`docs/Rapport_de_projet_fin_d_annee.pdf`](docs/Rapport_de_projet_fin_d_annee.pdf)
- Présentation : [`docs/final_presentation.pptx`](docs/final_presentation.pptx)
- Vidéo explicative : _lien à ajouter (YouTube / Release GitHub)_

## Auteur

_Votre nom — votre établissement — année universitaire_
