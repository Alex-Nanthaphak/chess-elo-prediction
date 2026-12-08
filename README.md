# <img src="assets/knight.png" width="32" style="vertical-align: -15px;" alt="Logo"/> Prédiction du classement Elo aux échecs

Ce projet vise à prédire le classement Elo des joueurs d'échecs à partir de leurs parties au format PGN, toutes cadences confondues (Bullet, Blitz, Rapide et Classique).

La solution combine l'analyse des coups par le moteur Stockfish et un modèle CatBoost afin d'estimer le niveau des joueurs à partir d'indicateurs tels que la précision des coups, la régularité du jeu et la gestion du temps, tout en expliquant chaque prédiction grâce à SHAP.

Le projet intègre un suivi des expérimentations avec MLflow lors de l'entraînement. L'application, conteneurisée avec Docker, expose ensuite le modèle via une API FastAPI couplée à une interface utilisateur interactive développée avec Streamlit.

## 1. Données et collecte

Les données d'entraînement sont issues des archives publiques de Lichess au format compressé `.pgn.zst`. Afin d'éviter le téléchargement et la décompression complète de fichiers volumineux sur disque, les archives sont traitées directement en streaming.

Seules les parties satisfaisant les critères suivants sont conservées :
- parties en variante standard comportant des évaluations Stockfish (`[%eval]`) ;
- durée d'au moins 10 coups complets (20 demi-coups) ;
- joueurs disposant d'un classement Elo établi (hors classements provisoires), compris entre 400 et 3 200.

La performance d'un joueur pouvant varier d'une partie à l'autre, les observations sont regroupées par couple `(joueur, cadence)` afin de constituer des profils statistiques plus représentatifs. Chaque profil regroupe exactement **15 parties** d'un même joueur pour une cadence donnée. Le jeu de données final comprend ainsi **8 000 profils** (soit **120 000 parties**), répartis comme suit :

| Cadence | Profils collectés | Parties agrégées par profil | Total de parties |
| :--- | :---: | :---: | :---: |
| Bullet | 2 500 | 15 | 37 500 |
| Blitz | 2 500 | 15 | 37 500 |
| Rapide | 2 500 | 15 | 37 500 |
| Classique | 500 | 15 | 7 500 |
| **Total** | **8 000** | **15** | **120 000** |

> **Note :** le nombre de profils en *Classique* est volontairement limité à 500. Les parties longues annotées étant nettement moins fréquentes sur Lichess que les cadences rapides, ce quota permet de conserver une représentation exploitable de cette cadence sans allonger excessivement le temps de collecte.

## 2. Feature engineering

À partir des parties annotées par Stockfish, des variables explicatives sont extraites pour chaque partie, puis agrégées à l'échelle de chaque profil `(joueur, cadence)` à l'aide de statistiques descriptives (moyenne, médiane, écart-type et taux). Cette agrégation permet de caractériser à la fois le niveau de jeu moyen et la régularité du joueur.

Les variables construites sont réparties en quatre familles :
- **Qualité de jeu :** précision moyenne (formule Lichess), perte moyenne en centipions (ACPL) calculée globalement et par phase de jeu (ouverture, milieu de jeu et finale), perte moyenne de chances de gain et fréquence des imprécisions (`50–99 cp`), erreurs (`100–199 cp`) et gaffes (`≥ 200 cp`).
- **Structure et dynamique du jeu :** volatilité des évaluations Stockfish, score moyen, longueur des parties, écart matériel final, fréquence et moment du roque, répartition des issues (*abandon, échec et mat, nulle et temps écoulé*).
- **Ouvertures :** code ECO de l'ouverture principale et diversité des ouvertures jouées.
- **Gestion du temps :** cadence, temps initial, incrément, temps moyen et variabilité de réflexion par coup, temps consacré à l'ouverture, temps restant en fin de partie et fréquence des situations de zeitnot (`< 10 s` ou `< 10 %` du temps initial).

Les variables catégorielles sont encodées directement dans le pipeline de prétraitement : *One-Hot Encoding* pour la cadence et *Target Encoding* pour le code ECO, afin de limiter la dimensionnalité.

Les valeurs manquantes, principalement liées à des situations de jeu non rencontrées (par exemple l'absence de roque ou une finale non atteinte sur une partie courte), sont conservées sans imputation afin d'être prises en charge nativement par CatBoost.

## Structure du projet

```text
chess-elo-prediction/
├── .streamlit/             # Configuration Streamlit
├── assets/                 # Ressources (CSS, logo, PGN d'exemple)
├── models/                 # Pipeline CatBoost entraîné (.joblib)
├── notebooks/              # Analyse exploratoire et graphiques
├── src/
│   ├── api.py              # API FastAPI et streaming NDJSON
│   ├── config.py           # Constantes et chemins du projet
│   ├── data_loader.py      # Collecte Lichess et APIs joueurs
│   ├── features.py         # Extraction et agrégation des variables
│   ├── predict.py          # Inférence PGN et annotation Stockfish
│   ├── train.py            # Benchmark CV, Optuna et suivi MLflow
│   └── ui.py               # Composants UI, SHAP et échiquier JS
├── .dockerignore           # Exclusions du build Docker
├── app.py                  # Application web Streamlit
├── docker-compose.yml      # Orchestration API + UI
├── Dockerfile              # Image Docker (Python + Stockfish)
├── packages.txt            # Dépendance système (Streamlit Cloud)
└── requirements.txt        # Dépendances Python
```
