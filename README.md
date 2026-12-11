# <img src="assets/knight.png" width="32" align="absmiddle" alt="Logo"/> Prédiction du classement Elo aux échecs

> **Démo en ligne :** [Tester l'application sur Streamlit](https://alex-chess-elo-prediction.streamlit.app/)

Ce projet vise à prédire le classement Elo des joueurs d'échecs à partir de leurs parties au format PGN, toutes cadences confondues (Bullet, Blitz, Rapide et Classique).

La solution combine un modèle **CatBoost** et l'analyse des coups par le moteur **Stockfish** afin d'estimer le niveau des joueurs à partir d'indicateurs tels que la qualité des coups, la régularité du jeu et la gestion du temps, tout en expliquant chaque prédiction grâce à **SHAP**.

Les expérimentations sont suivies avec **MLflow**, et l'application, conteneurisée avec **Docker**, déploie ensuite le modèle à travers une API **FastAPI** et une interface interactive **Streamlit**.

![](assets/streamlit.webp)

## 1. Données et collecte

Les données d'entraînement proviennent des archives publiques de Lichess (mois d'octobre 2026) au format compressé `.pgn.zst`. Afin d'éviter le téléchargement et la décompression de fichiers volumineux, les archives sont traitées directement en streaming.

Seules les parties satisfaisant les critères suivants sont conservées :
- variante standard intégrant les temps à la pendule (`[%clk]`) et les évaluations Stockfish (`[%eval]`) ;
- durée d'au moins 10 coups complets (20 demi-coups) ;
- joueurs au classement Elo compris entre 400 et 3200 (hors classements provisoires des nouveaux comptes).

La performance d'un joueur pouvant varier d'une partie à l'autre, les observations sont regroupées par couple (joueur, cadence) afin de constituer des profils plus représentatifs. Chaque profil regroupe exactement **15 parties** d'un même joueur pour une cadence donnée. Le jeu de données final comprend ainsi **8 000 profils** (soit **120 000 parties**), répartis comme suit :

| Cadence | Profils collectés | Parties par profil | Total de parties |
| :--- | :---: | :---: | :---: |
| Bullet | 2 500 | 15 | 37 500 |
| Blitz | 2 500 | 15 | 37 500 |
| Rapide | 2 500 | 15 | 37 500 |
| Classique | 500 | 15 | 7 500 |
| **Total** | **8 000** | **15** | **120 000** |

> **Note :** la cadence Classique est volontairement limitée à 500 profils. Les parties longues annotées étant nettement moins fréquentes que les autres cadences sur Lichess, ce quota préserve une représentation exploitable sans allonger excessivement le temps de collecte.

Contrairement à l'entraînement, la prédiction fonctionne dès une seule partie et accepte des fichiers PGN incomplets (au prix d'une baisse de précision) : les évaluations manquantes sont calculées par Stockfish, tandis que l'absence de cadence ou de temps à la pendule est gérée par le pipeline de prétraitement.

## 2. Feature engineering

À partir des parties annotées par Stockfish, des variables explicatives sont extraites pour chaque partie puis agrégées par profil (joueur, cadence) à l'aide de statistiques descriptives (moyenne, médiane, écart-type et taux). Cette agrégation permet de caractériser à la fois le niveau de jeu moyen et la régularité du joueur.

Les variables construites sont réparties en quatre familles :
- **Qualité de jeu :** précision ([formule Lichess](https://lichess.org/page/accuracy)), ACPL (perte moyenne par rapport au coup optimal, mesurée en centipions, 100 cp = 1 pion) global et par phase de jeu (ouverture, milieu de jeu et finale) ainsi que les taux d'imprécisions (50–99 cp), d'erreurs (100–199 cp) et de gaffes (≥ 200 cp).
- **Structure et dynamique du jeu :** score moyen, longueur des parties, écart matériel final, fréquence et moment du roque, répartition des issues (*abandon, échec et mat, nulle et temps écoulé*).
- **Ouvertures :** code ECO de l'ouverture principale et diversité des ouvertures jouées.
- **Gestion du temps :** cadence, temps initial, incrément, moyenne et variabilité du temps par coup, temps consacré à l'ouverture, temps restant en fin de partie et fréquence des coups en manque de temps (< 10 s ou < 10 % du temps initial).

Lichess appariant des joueurs de niveau proche, l'Elo de l'adversaire est exclu des variables explicatives.

Le pipeline intègre directement l'encodage catégoriel (*One-Hot Encoding* pour la cadence, *Target Encoding* pour le code ECO) ainsi que l'imputation des valeurs manquantes, dues à l'absence de roque ou de phase finale, par la médiane (numériques) ou le mode (catégorielles).

## 3. Méthodologie

L'entraînement et l'évaluation des modèles reposent sur un protocole visant à prévenir les fuites de données et assurer la reproductibilité des expérimentations.

- **Découpage et validation croisée par joueur :** un joueur pouvant cumuler plusieurs profils (un par cadence), les données sont divisées en ensembles d'entraînement (80 %) et de test (20 %) via *GroupShuffleSplit*. Les modèles sont ensuite évalués par validation croisée *GroupKFold* à 5 plis, garantissant qu'un même joueur n'apparaît jamais simultanément en entraînement, en validation ou en test.
- **Comparaison des modèles :** cinq algorithmes (baseline par la moyenne, régression Ridge, XGBoost, LightGBM et CatBoost) sont comparés sur des plis identiques au sein d'un pipeline *scikit-learn* unifié. Les performances sont mesurées principalement par la **MAE** (en points Elo), complétée par la RMSE et le R².
- **Optimisation des hyperparamètres :** à l'issue du benchmark, **CatBoost** est retenu pour une optimisation bayésienne avec **Optuna** (algorithme TPE). Ses principaux hyperparamètres sont ajustés par validation croisée, avant un ré-entraînement complet et une évaluation sur le jeu de test.
- **Suivi avec MLflow :** l'ensemble des expérimentations (modèles du benchmark, essais imbriqués Optuna, pipeline final et rapports d'erreur par cadence et tranche d'Elo) est centralisé pour faciliter la comparaison et le suivi des versions.
- **Explicabilité :** l'outil **SHAP** (*TreeExplainer*) quantifie l'impact de chaque variable sur l'Elo prédit, permettant d'interpréter les facteurs clés à l'échelle de chaque profil.

## 4. Résultats

### Comparaison des modèles (validation croisée à 5 plis)

| Modèle | MAE (Elo) | RMSE (Elo) | R² |
| :--- | :---: | :---: | :---: |
| **CatBoost** | **156.3** | **199.5** | **0.796** |
| LightGBM | 160.0 | 204.0 | 0.787 |
| XGBoost | 161.8 | 206.5 | 0.782 |
| Ridge | 211.8 | 269.7 | 0.628 |
| Baseline (moyenne) | 361.3 | 442.4 | -0.001 |

Les modèles de gradient boosting surpassent nettement la régression Ridge, ce qui suggère des relations non linéaires entre les caractéristiques du jeu et le classement Elo. **CatBoost** obtient les meilleurs résultats sur l'ensemble des métriques. L'optimisation bayésienne avec **Optuna** permet ensuite de réduire sa MAE en validation croisée à **155.4 Elo**.

---

### Performances sur le jeu de test

Le modèle optimisé est ré-entraîné sur l'ensemble des données d'entraînement puis évalué sur le jeu de test (1 605 profils) :

| Modèle | MAE (Elo) | RMSE (Elo) | R² |
| :--- | :---: | :---: | :---: |
| **CatBoost (optimisé)** | **151.6** | **190.3** | **0.814** |
| Baseline (moyenne) | 360.9 | 441.0 | 0.000 |

Le modèle réduit la MAE de **58 %** par rapport à la baseline et explique **81.4 %** de la variance du classement Elo. La proximité entre la MAE en validation croisée (155.4 Elo) et celle du jeu de test (151.6 Elo) témoigne d'une bonne capacité de généralisation.

---

### Analyse des erreurs par cadence et par tranche d'Elo

#### Par cadence (jeu de test)

| Cadence | Profils | MAE (Elo) |
| :--- | :---: | :---: |
| Bullet | 515 | 169.1 |
| Blitz | 491 | 149.5 |
| Rapide | 515 | 142.9 |
| Classique | 84 | 109.1 |

La MAE diminue à mesure que la cadence s'allonge, passant de 169.1 Elo en Bullet à 109.1 Elo en Classique. Dans les cadences courtes, la pression temporelle accroît la variabilité des décisions et des performances d'une partie à l'autre. À l'inverse, les cadences plus lentes permettent davantage de réflexion, ce qui stabilise la qualité des coups et reflète plus fidèlement le niveau du joueur.

#### Par tranche d'Elo (jeu de test)

| Tranche d'Elo | Profils | MAE (Elo) |
| :--- | :---: | :---: |
| < 1000 | 73 | 180.5 |
| 1000 – 1200 | 135 | 170.3 |
| 1200 – 1400 | 171 | 167.7 |
| 1400 – 1600 | 226 | 141.3 |
| 1600 – 1800 | 280 | 139.8 |
| 1800 – 2000 | 249 | 140.8 |
| 2000 – 2200 | 216 | 151.0 |
| 2200+ | 255 | 155.7 |

Les meilleures performances sont obtenues sur les tranches intermédiaires, entre 1400 et 2000 Elo, avec une MAE d'environ 140 Elo. Les erreurs sont plus importantes en dessous de 1400 Elo, particulièrement sous les 1000 Elo, en raison d'une forte irrégularité d'une partie à l'autre (gaffes fréquentes) et d'un effectif plus restreint. Au-delà de 2000 Elo, les écarts de niveau reposent sur de fines nuances positionnelles et stratégiques, plus difficiles à discriminer via des statistiques agrégées.

## 5. Architecture et application

### Architecture logicielle

L'application s'appuie sur deux services découplés, conteneurisés avec **Docker** et orchestrés via **Docker Compose** :

```text
┌───────────────────────────┐        Requêtes HTTP (JSON)        ┌───────────────────────────┐
│   Interface : Streamlit   │ ─────────────────────────────────► │       API : FastAPI       │
│   app.py + src/ui.py      │ ◄───────────────────────────────── │       src/api.py          │
└───────────────────────────┘        Résultats d'analyse         └───────────────────────────┘
                                                                             │   ▲
                                                                             │   │
                                                                             ▼   │
                                                                 ┌───────────────────────────┐
                                                                 │       Inférence :         │
                                                                 │       src/predict.py      │
                                                                 └───────────────────────────┘
```

- **Backend d'inférence (FastAPI) :** expose le modèle entraîné et l'analyse Stockfish via une API REST documentée automatiquement (Swagger UI).
- **Interface utilisateur (Streamlit) :** communique avec l'API lorsque la variable d'environnement `API_URL` est renseignée (en local ou via Docker Compose). En son absence, l'application bascule automatiquement en mode autonome pour un déploiement direct sur Streamlit Community Cloud.
- **Conteneurisation (Docker) :** embarque l'environnement Python, le moteur Stockfish, le code source et le modèle entraîné au sein d'une même image, permettant de démarrer l'ensemble des services en une seule commande.

#### Principaux endpoints de l'API

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Vérifie l'état du serveur, du modèle chargé et de Stockfish |
| `POST` | `/predict/pgn` | Analyse un texte PGN brut et retourne les classements Elo prédits avec leurs statistiques |
| `POST` | `/predict/player` | Récupère les dernières parties d'un joueur (Lichess ou Chess.com) et lance la prédiction |

---

### Fonctionnalités de l'interface

L'application propose plusieurs méthodes d'importation des parties : recherche par pseudo sur **Lichess** ou **Chess.com** (jusqu'aux 20 dernières parties), import de fichiers `.pgn` / `.txt`, collage de texte PGN brut ou test sur des exemples de parties intégrés. Le temps d'analyse par coup accordé à Stockfish est configurable depuis la barre latérale.

Les résultats sont organisés en quatre onglets :

- **Classement prédit :** synthèse par profil (Elo estimé, nombre de parties, précision et ACPL moyens) complétée d'un tableau détaillant les résultats partie par partie.
- **Profil du joueur :** carte d'évaluation composée de 6 scores sur 99 (*Ouverture, Milieu de jeu, Finale, Solidité, Régularité, Gestion du temps*), répartition des erreurs par coup et ACPL par phase de jeu.
- **Facteurs clés (SHAP) :** graphique *waterfall* (`TreeExplainer`) quantifiant la contribution positive ou négative de chaque variable à l'Elo prédit.
- **Analyse de partie :** échiquier interactif couplé à Stockfish avec une barre d'évaluation en direct, une classification des coups (*Meilleur coup, Bon coup, Imprécision, Erreur, Gaffe*) et des raccourcis pour naviguer entre les erreurs du joueur.

## 6. Structure du projet

```text
chess-elo-prediction/
├── .streamlit/             # Configuration Streamlit
├── assets/                 # CSS, logo et PGN d'exemple
├── models/                 # Pipeline CatBoost entraîné (.joblib)
├── notebooks/              # Analyse exploratoire et graphiques
├── src/
│   ├── api.py              # API REST d'inférence (FastAPI)
│   ├── config.py           # Constantes globales et chemins
│   ├── data_loader.py      # Collecte Lichess et APIs joueurs
│   ├── features.py         # Feature engineering et agrégation par profil
│   ├── predict.py          # Annotation Stockfish et prédiction
│   ├── train.py            # Benchmark, Optuna et MLflow
│   └── ui.py               # Composants UI, SHAP & échiquier JS
├── app.py                  # Point d'entrée Streamlit
├── docker-compose.yml      # Orchestration API + UI
├── Dockerfile              # Image Python + Stockfish
├── packages.txt            # Dépendance système (Streamlit Cloud)
└── requirements.txt        # Dépendances Python
```

## 7. Installation et utilisation

```bash
git clone https://github.com/Alex-Nanthaphak/chess-elo-prediction.git
cd chess-elo-prediction
```

### Avec Docker (recommandé – API FastAPI + Interface Streamlit)

**Prérequis :** [Docker Desktop](https://www.docker.com/products/docker-desktop/) actif.

```bash
docker compose up --build
```

- **Interface Streamlit :** `http://localhost:8501`
- **Documentation FastAPI (Swagger UI) :** `http://localhost:8000/docs`
- **État de l'API (healthcheck) :** `http://localhost:8000/health`

Arrêt des services : `docker compose down`.

### En local (mode Streamlit autonome)

**Prérequis :** Python 3.11+ et [Stockfish](https://stockfishchess.org/download/) (nécessaire pour les parties sans évaluations `[%eval]`, configurable via `STOCKFISH_PATH` ou depuis la barre latérale de Streamlit).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (PowerShell) : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Entraînement, suivi MLflow et prédiction

```bash
# Benchmark des modèles, optimisation Optuna et suivi MLflow
python -m src.train --n-trials 25

# Interface de suivi MLflow (http://127.0.0.1:5000)
mlflow ui --port 5000

# Prédiction depuis un fichier PGN
python -m src.predict assets/demo.pgn --time-limit 0.05
```

## 8. Limites et pistes d'amélioration

- **Écart d'échelle entre plateformes :** le modèle est entraîné sur les classements Lichess (système Glicko-2), qui présentent un décalage systématique avec les classements Chess.com ou FIDE. Une étape de calibration par plateforme permettrait d'affiner les estimations hors Lichess.
- **Volume de parties et données temporelles manquantes :** la précision diminue sur une partie isolée (comparée aux 15 parties agrégées à l'entraînement) ou lorsque la cadence et les pendules sont absentes (les parties sans cadence étant actuellement assimilées à du Classique).
- **Profondeur d'analyse Stockfish :** pour conserver un temps de réponse fluide dans l'application (0.05 s/coup par défaut), l'évaluation locale peut légèrement différer des annotations serveur de Lichess utilisées à l'entraînement.
- **Équilibrage et enrichissement :** augmenter le quota de parties en cadence Classique dans le jeu d'entraînement et explorer des représentations séquentielles des coups (plutôt que des statistiques agrégées) afin de mieux discriminer les niveaux au-delà de 2000 Elo.