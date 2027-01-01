# <img src="assets/knight.png" width="32" align="absmiddle" alt="Logo"/> Prédiction du classement Elo aux échecs

> **Démo en ligne :** [Tester l'application sur Streamlit](https://alex-chess-elo-prediction.streamlit.app/)

Ce projet vise à prédire le classement Elo des joueurs d'échecs à partir de leurs parties au format PGN, toutes cadences confondues (Bullet, Blitz, Rapide et Classique).

La solution combine un modèle d'ensemble (**XGBoost** + **LightGBM** + **CatBoost**) et l'analyse des coups par le moteur **Stockfish** afin d'estimer le niveau des joueurs à partir d'indicateurs tels que la qualité des coups, la régularité du jeu et la gestion du temps, tout en expliquant chaque prédiction grâce à **SHAP**.

Les expérimentations sont suivies avec **MLflow**, et l'application, conteneurisée avec **Docker**, déploie ensuite le modèle à travers une API **FastAPI** et une interface interactive **Streamlit**.

![](assets/streamlit.webp)

## 1. Collecte des données

Les données d'entraînement proviennent des archives publiques de Lichess (mois d'octobre 2026) au format compressé `.pgn.zst`. Afin d'éviter le téléchargement et la décompression de fichiers volumineux, les archives sont traitées directement en streaming.

Seules les parties satisfaisant les critères suivants sont conservées :
- variante standard intégrant les temps à la pendule (`[%clk]`) et les évaluations Stockfish (`[%eval]`) ;
- durée d'au moins 15 coups complets (30 demi-coups) ;
- joueurs au classement Elo défini (hors classements provisoires des nouveaux comptes), avec un écart maximal de 300 points entre eux ;
- exclusion des parties interrompues pour triche, des comptes suspendus et des BOTS.

La performance d'un joueur pouvant varier d'une partie à l'autre, les observations sont regroupées par profil (joueur, cadence) afin d'obtenir une meilleure représentation de son niveau. Chaque profil regroupe exactement **15 parties** d'un même joueur pour une cadence donnée. Le jeu de données final comprend ainsi **40 000 profils** (soit **600 000 parties**, collectés en **8 h 30**), répartis par cadence comme suit :

| Cadence | Profils collectés | Parties par profil | Total de parties |
| :--- | :---: | :---: | :---: |
| Bullet (< 3 min) | 13 000 | 15 | 195 000 |
| Blitz (3–8 min) | 13 000 | 15 | 195 000 |
| Rapide (8–25 min) | 13 000 | 15 | 195 000 |
| Classique (≥ 25 min) | 1 000 | 15 | 15 000 |
| **Total** | **40 000** | **15** | **600 000** |

> **Note :** la cadence Classique est volontairement limitée à 1 000 profils. Les parties longues annotées étant nettement moins fréquentes que les autres formats sur Lichess, ce quota préserve une représentation exploitable sans allonger excessivement le temps de collecte.

Pour éviter un biais lié à la forte concentration de joueurs entre 1400 et 2000 Elo sur Lichess, la collecte est stratifiée par tranche d'Elo : chacune des 8 tranches regroupe exactement **5 000 profils**, avec un léger rééquilibrage entre cadences sur les cellules les plus rares :

| Tranche d'Elo | Bullet | Blitz | Rapide | Classique | **Total de profils** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| < 1000 | 1 500 | 1 710 | 1 750 | 40 | **5 000** |
| 1000 – 1200 | 1 500 | 1 630 | 1 750 | 120 | **5 000** |
| 1200 – 1400 | 1 480 | 1 610 | 1 750 | 160 | **5 000** |
| 1400 – 1600 | 1 450 | 1 570 | 1 800 | 180 | **5 000** |
| 1600 – 1800 | 1 450 | 1 570 | 1 800 | 180 | **5 000** |
| 1800 – 2000 | 1 470 | 1 570 | 1 800 | 160 | **5 000** |
| 2000 – 2200 | 1 550 | 1 580 | 1 750 | 120 | **5 000** |
| 2200+ | 2 600 | 1 760 | 600 | 40 | **5 000** |
| **Total** | **13 000** | **13 000** | **13 000** | **1 000** | **40 000** |

> **Note :** lors de la prédiction, le modèle fonctionne dès une seule partie et accepte des fichiers PGN incomplets (avec une précision réduite) : les évaluations manquantes sont calculées par Stockfish, tandis que l'absence de cadence ou de temps à la pendule est gérée par le pipeline.

## 2. Variables explicatives

À partir des parties annotées par Stockfish, des variables explicatives sont extraites pour chaque partie puis agrégées par profil (joueur, cadence) à l'aide de statistiques descriptives (moyenne, médiane, écart-type et taux). Cette agrégation permet de caractériser à la fois le niveau de jeu moyen et la régularité du joueur.

Les variables construites sont réparties en quatre familles :
- **Qualité de jeu :** précision ([formule Lichess](https://lichess.org/page/accuracy)), ACPL (perte moyenne par rapport au coup optimal, mesurée en centipions, 100 cp = 1 pion) global et par phase de jeu (ouverture, milieu de jeu et finale) ainsi que les taux d'imprécisions (50–99 cp), d'erreurs (100–199 cp) et de gaffes (≥ 200 cp).
- **Structure et dynamique du jeu :** volatilité de la position, fréquence du roque, répartition des issues (abandon, temps écoulé, échec et mat, nulle).
- **Ouvertures :** code ECO de l'ouverture principale.
- **Gestion du temps :** cadence, temps initial, incrément, moyenne et variabilité du temps par coup, temps consacré à l'ouverture, vitesse de recapture d'une pièce, temps restant en fin de partie et fréquence des coups avec peu de temps restant (< 10 s ou < 10 % du temps initial).

> **Note :** Lichess appariant des joueurs de niveau proche, l'Elo de l'adversaire est exclu des variables explicatives afin d'éviter toute fuite d'information.

Le pipeline intègre directement l'encodage catégoriel (*One-Hot Encoding* pour la cadence, *Target Encoding* groupé par joueur pour le code ECO) ainsi que l'imputation des valeurs manquantes (dues notamment à l'absence de phase finale) par la médiane (numériques) ou le mode (catégorielles).

<details>
<summary><strong>Voir les graphiques : ACPL moyen et répartition des issues selon le classement Elo</strong></summary>

<br>

<img src="assets/acpl_by_elo.png" width="680" alt="ACPL moyen selon le classement Elo par cadence"/>

Dans les quatre cadences, l'Elo décroît nettement à mesure que l'ACPL augmente, mais la dispersion autour de la droite varie fortement selon le format. Elle est très large en Bullet (la pression liée au temps brouille la relation entre qualité des coups et classement) et se resserre progressivement en Blitz, en Rapide puis en Classique. 

Cela explique directement la hiérarchie des MAE par cadence confirmée en section 4.

<br>

<img src="assets/termination_by_elo.png" width="680" alt="Répartition des modes de fin de partie selon le classement Elo"/>

Plus le niveau augmente, plus la part d'échecs et mats diminue (de ~38 % sous 1000 Elo à ~20 % à partir de 2000 Elo) au profit des abandons (de ~28 % à ~50 %), les joueurs expérimentés reconnaissant plus tôt les positions perdantes. Les nulles progressent aussi légèrement (de ~2 % à ~5 %). La remontée des défaites au temps en 2200+ (~30 %) s'explique principalement par la surreprésentation du Bullet dans cette tranche.

</details>

## 3. Modélisation

- **Découpage et validation croisée par joueur :** un joueur pouvant cumuler plusieurs profils (un par cadence), les données sont divisées en ensembles d'entraînement (80 %) et de test (20 %) via `StratifiedGroupKFold` (stratifié par couple cadence x tranche d'Elo). Les modèles sont ensuite évalués par validation croisée `StratifiedGroupKFold` à 5 plis, garantissant qu'un même joueur n'apparaît jamais simultanément en entraînement, en validation ou en test.
- **Comparaison des modèles :** six approches sont comparées sur des plis identiques au sein d'un même pipeline scikit-learn : une baseline (moyenne), une régression linéaire (Ridge), trois modèles de gradient boosting (XGBoost, LightGBM et CatBoost) et un modèle d'ensemble (XGBoost + LightGBM + CatBoost). Les performances principales sont mesurées par la **MAE** (en points Elo), complétée par la RMSE et le R².
- **Optimisation des hyperparamètres et ensemble :** **CatBoost**, **XGBoost** et **LightGBM** sont chacun optimisés par recherche bayésienne avec **Optuna** (algorithme TPE, 100 essais par modèle). Les meilleurs hyperparamètres des trois modèles sont ensuite combinés au sein d'un `VotingRegressor` à poids égaux (1/3 chacun), évalué sur le jeu de test puis ré-entraîné sur l'ensemble des 40 000 profils pour la sauvegarde finale.
- **Suivi avec MLflow :** l'ensemble des expérimentations (modèles du benchmark, essais imbriqués Optuna, pipeline final et rapports d'erreur par cadence et tranche d'Elo) est centralisé pour faciliter la comparaison et le suivi des versions.
- **Explicabilité :** l'outil **SHAP** (`TreeExplainer`) quantifie l'impact de chaque variable sur l'Elo prédit, permettant d'interpréter les facteurs clés à l'échelle de chaque profil.

## 4. Résultats

### Comparaison des modèles (validation croisée à 5 plis)

| Modèle | MAE (Elo) | RMSE (Elo) | R² |
| :--- | :---: | :---: | :---: |
| **Ensemble** | **155.3** | **198.4** | **0.833** |
| CatBoost | 156.6 | 199.4 | 0.831 |
| LightGBM | 156.8 | 200.4 | 0.829 |
| XGBoost | 157.3 | 201.3 | 0.828 |
| Ridge | 228.8 | 290.8 | 0.640 |
| Baseline (moyenne) | 411.0 | 485.0 | 0.000 |

Les modèles de gradient boosting surpassent nettement la régression Ridge, ce qui suggère des relations non linéaires entre les caractéristiques du jeu et le classement Elo. Le modèle d'ensemble (XGBoost + LightGBM + CatBoost) obtient les meilleurs résultats sur l'ensemble des métriques. L'optimisation bayésienne avec **Optuna** affine ensuite chaque modèle (XGBoost à **154.5 Elo**, LightGBM à **154.0**, CatBoost à **153.8**) et porte l'ensemble optimisé à **153.1 Elo**.

---

### Performances sur le jeu de test

Les modèles optimisés sont entraînés sur les 80 % d'entraînement (32 000 profils) puis évalués sur le jeu de test (8 000 profils) :

| Modèle | MAE (Elo) | RMSE (Elo) | R² |
| :--- | :---: | :---: | :---: |
| **Ensemble (optimisé)** | **152.4** | **195.8** | **0.837** |
| LightGBM (optimisé) | 153.0 | 196.8 | 0.835 |
| CatBoost (optimisé) | 153.2 | 196.4 | 0.836 |
| XGBoost (optimisé) | 153.7 | 197.7 | 0.833 |
| Baseline (moyenne) | 410.4 | 484.4 | 0.000 |

Le modèle d'ensemble réduit la MAE de **62.9 %** par rapport à la baseline et explique **83.7 %** de la variance du classement Elo. La MAE obtenue sur le jeu de test (152.4 Elo) reste cohérente avec celle de la validation croisée (153.1 Elo), ce qui montre une bonne capacité de généralisation.

<img src="assets/pred_vs_real.png" width="520" alt="Elo prédit vs Elo réel"/>

Le nuage suit bien la droite diagonale de prédiction parfaite sur l'ensemble du spectre (400 à 3200 Elo). On observe seulement une légère compression aux extrêmes (tendance à surestimer légèrement sous 600 Elo et à sous-estimer au-delà de 2700 Elo) causée par le faible nombre d'observations.

---

### Analyse des erreurs par cadence et par tranche d'Elo

#### Par cadence (jeu de test)

| Cadence | Profils | MAE (Elo) |
| :--- | :---: | :---: |
| Bullet | 2 600 | 174.5 |
| Blitz | 2 600 | 149.0 |
| Rapide | 2 600 | 136.6 |
| Classique | 200 | 114.4 |

La MAE diminue à mesure que la cadence s'allonge, passant de 174.5 Elo en Bullet à 114.4 Elo en Classique. Dans les cadences courtes, la pression liée au temps accroît la variabilité des décisions et des performances d'une partie à l'autre. À l'inverse, les formats plus longs permettent davantage de réflexion, ce qui stabilise la qualité des coups et reflète plus fidèlement le niveau du joueur.

#### Par tranche d'Elo (jeu de test)

| Tranche d'Elo | Profils | MAE (Elo) |
| :--- | :---: | :---: |
| < 1000 | 1 000 | 139.8 |
| 1000 – 1200 | 1 000 | 145.0 |
| 1200 – 1400 | 1 000 | 156.7 |
| 1400 – 1600 | 1 000 | 158.8 |
| 1600 – 1800 | 1 000 | 154.9 |
| 1800 – 2000 | 1 000 | 155.0 |
| 2000 – 2200 | 1 000 | 148.7 |
| 2200+ | 1 000 | 160.2 |

Grâce à la stratification par tranche d'Elo, la MAE reste homogène sur l'ensemble des niveaux, entre 139.8 et 160.2 Elo. Les erreurs les plus élevées concernent la tranche supérieure à 2200 Elo, qui regroupe de forts joueurs dont les écarts reposent sur des nuances positionnelles et stratégiques plus difficiles à discriminer via des statistiques agrégées.

### Interprétabilité (SHAP)

<img src="assets/shap_summary.png" width="680" alt="Impact global SHAP"/>

L'Elo prédit est principalement tiré vers le haut par :

- des ouvertures rapides et précises (**Temps moyen en ouverture** et **ACPL en ouverture** faibles) ;
- un rythme global rapide (**Temps moyen par coup** faible), tout en variant son temps de réflexion sur les coups critiques (**Variabilité du temps par coup** élevée) ;
- une précision régulière (**Variabilité de la précision** faible) et le fait d'abandonner les positions perdues (**Fins par abandon** élevé, **Fins au temps** faible).

> L'analyse exploratoire complète, l'analyse détaillée des erreurs et l'explicabilité locale sont disponibles dans le [notebook dédié](notebooks/eda_evaluation_shap.ipynb).

## 5. Architecture et interface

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

### Fonctionnalités de l'interface Streamlit

L'interface propose plusieurs façons de fournir des parties : recherche par pseudo sur **Lichess** ou **Chess.com** (jusqu'aux 20 dernières parties), import de fichiers `.pgn` / `.txt`, collage de texte PGN brut, test sur des exemples intégrés, ou parties jouées en direct sur l'échiquier intégré (contre l'ordinateur sur 9 niveaux ou contre soi-même, avec cadence configurable). Le temps d'analyse par coup accordé à Stockfish est réglable depuis la barre latérale.

Les résultats sont organisés en quatre onglets :

- **Classement prédit :** synthèse par profil (Elo estimé, nombre de parties, précision et ACPL moyens) complétée d'un tableau détaillant les résultats partie par partie.
- **Profil du joueur :** carte d'évaluation composée de 6 scores sur 99 (Ouverture, Milieu de jeu, Finale, Solidité, Régularité, Gestion du temps), répartition des erreurs par coup et ACPL par phase de jeu.
- **Facteurs clés (SHAP) :** graphique *waterfall* quantifiant la contribution positive ou négative de chaque variable à l'Elo prédit.
- **Analyse de partie :** échiquier interactif avec une classification des coups (Meilleur coup, Bon coup, Imprécision, Erreur, Gaffe), des raccourcis pour naviguer entre les erreurs du joueur et la possibilité de déplacer librement les pièces pour explorer des variantes.

## 6. Structure du projet

```text
chess-elo-prediction/
├── .streamlit/             # Configuration Streamlit
├── assets/                 # CSS, logo, sons et PGN d'exemple
├── data/                   # Jeu de données (.parquet)
├── models/                 # Pipelines entraînés (.joblib) : XGBoost, LightGBM, CatBoost, Ensemble
├── notebooks/              # Analyse exploratoire, évaluation et explicabilité
├── src/
│   ├── chess_board/        # Composant échiquier interactif (jeu & analyse JS/CSS)
│   ├── api.py              # API REST d'inférence (FastAPI)
│   ├── config.py           # Constantes globales et chemins
│   ├── data_loader.py      # Collecte Lichess et APIs joueurs
│   ├── features.py         # Feature engineering et agrégation par profil
│   ├── predict.py          # Annotation Stockfish et prédiction
│   ├── train.py            # Benchmark, Optuna et MLflow
│   └── ui.py               # Composants UI et graphiques SHAP
├── static/                 # Binaire Stockfish WASM 
│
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

### Avec Docker (API FastAPI + Interface Streamlit)

**Prérequis :** [Docker Desktop](https://www.docker.com/products/docker-desktop/) actif.

```bash
docker compose up --build
```

- **Interface Streamlit :** `http://localhost:8501`
- **Documentation FastAPI (Swagger UI) :** `http://localhost:8000/docs`
- **État de l'API (healthcheck) :** `http://localhost:8000/health`

Arrêt des services : `docker compose down`.

### En local (mode Streamlit autonome)

**Prérequis :** Python 3.11+ et [Stockfish](https://stockfishchess.org/download/) (nécessaire pour les parties sans évaluations `[%eval]`, configurable via `STOCKFISH_PATH` ou depuis la barre latérale de l'interface Streamlit).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (PowerShell) : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Entraînement, suivi MLflow et prédiction

```bash
# 1. Collecte stratifiée des données et filtrage (~8 h 30)
python -m src.data_loader

# 2. Optimisation Optuna (~1h par modèle)
python -m src.train --model-type catboost --n-trials 100 --model models/catboost_600_000_model.joblib
python -m src.train --model-type xgboost --n-trials 100 --model models/xgboost_600_000_model.joblib
python -m src.train --model-type lightgbm --n-trials 100 --model models/lightgbm_600_000_model.joblib

# 3. Combinaison en modèle d'ensemble
python -m src.train --model-type ensemble \
  --ensemble-models models/catboost_600_000_model.joblib models/lightgbm_600_000_model.joblib models/xgboost_600_000_model.joblib \
  --model models/ensemble_600_000_model.joblib

# Interface de suivi MLflow (http://127.0.0.1:5000)
mlflow ui --port 5000

# Prédiction depuis un fichier PGN
python -m src.predict assets/demo.pgn --time-limit 0.05
```

## 8. Limites et pistes d'amélioration

- **Limites de l'ACPL et de la précision :** bien que centraux dans la prédiction, ces indicateurs ne mesurent pas le niveau réel de manière absolue. Ils varient fortement selon la complexité de la partie (une position simple ou avec de nombreux échanges de pièces facilite le choix des meilleurs coups), le niveau de l'adversaire (les gaffes d'un joueur plus faible rendent les bons coups évidents) et la longueur de la partie (maintenir une précision élevée sur la durée est plus difficile).
- **Partie isolée et absence de cadence :** la précision diminue sur une partie isolée (comparée aux 15 parties agrégées à l'entraînement) ou lorsque la cadence est absente (la partie étant alors assimilée à du Classique, format le plus proche en l'absence de pression liée au temps).
- **Écart d'échelle Elo entre plateformes :** le modèle est entraîné sur les classements Lichess, dont l'écart avec Chess.com varie selon la cadence et la tranche d'Elo. Calibrer le modèle pour Chess.com nécessiterait un jeu d'entraînement dédié, mais la plateforme ne met pas à disposition d'archives publiques massives de parties annotées comme Lichess.
- **Modélisation séquentielle :** explorer des représentations séquentielles des coups (plutôt que des statistiques agrégées) afin de mieux discriminer les niveaux au-delà de 2200 Elo.