# <img src="assets/knight.png" width="32" style="vertical-align: middle;" alt="Logo"/> Prédiction du classement Elo aux échecs

> **Démo en ligne :** [Tester l'application sur Streamlit](https://alex-chess-elo-prediction.streamlit.app/)

Ce projet vise à prédire le classement Elo des joueurs d'échecs à partir de leurs parties au format PGN, toutes cadences confondues (Bullet, Blitz, Rapide et Classique).

La solution combine un modèle **CatBoost** et l'analyse des coups par le moteur **Stockfish** afin d'estimer le niveau des joueurs à partir d'indicateurs tels que la qualité des coups, la régularité du jeu et la gestion du temps, tout en expliquant chaque prédiction grâce à **SHAP**.

Le projet intègre un suivi des expérimentations avec **MLflow** lors de l'entraînement. L'application, conteneurisée avec **Docker**, expose ensuite le modèle via une API **FastAPI** couplée à une interface utilisateur interactive développée avec **Streamlit**.

## 1. Données et collecte

Les données d'entraînement sont issues des archives publiques de Lichess (mois d'octobre 2026) au format compressé `.pgn.zst`. Afin d'éviter le téléchargement et la décompression complète de fichiers volumineux sur disque, les archives sont traitées directement en streaming.

Seules les parties satisfaisant les critères suivants sont conservées :
- parties en variante standard comportant les temps à la pendule (`[%clk]`) et les évaluations Stockfish (`[%eval]`) ;
- durée d'au moins 10 coups complets (20 demi-coups) ;
- joueurs au classement Elo compris entre 400 et 3200 (hors classements provisoires des nouveaux comptes).

La performance d'un joueur pouvant varier d'une partie à l'autre, les observations sont regroupées par couple (joueur, cadence) afin de constituer des profils statistiques plus représentatifs. Chaque profil regroupe exactement **15 parties** d'un même joueur pour une cadence donnée. Le jeu de données final comprend ainsi **8 000 profils** (soit **120 000 parties**), répartis comme suit :

| Cadence | Profils collectés | Parties par profil | Total de parties |
| :--- | :---: | :---: | :---: |
| Bullet | 2 500 | 15 | 37 500 |
| Blitz | 2 500 | 15 | 37 500 |
| Rapide | 2 500 | 15 | 37 500 |
| Classique | 500 | 15 | 7 500 |
| **Total** | **8 000** | **15** | **120 000** |

> **Note :** le nombre de profils en Classique est volontairement limité à 500. Les parties longues annotées étant nettement moins fréquentes que les autres cadences sur Lichess, ce quota permet de conserver une représentation exploitable de cette cadence sans allonger excessivement le temps de collecte.

Contrairement à l'entraînement, la prédiction fonctionne dès une seule partie et accepte des fichiers PGN incomplets : les évaluations manquantes sont calculées automatiquement par Stockfish, tandis que l'absence de cadence ou de temps à la pendule est gérée par le pipeline de prétraitement (avec un impact sur la précision de la prédiction).

## 2. Feature engineering

À partir des parties annotées par Stockfish, des variables explicatives sont extraites pour chaque partie, puis agrégées à l'échelle de chaque profil (joueur, cadence) à l'aide de statistiques descriptives (moyenne, médiane, écart-type et taux). Cette agrégation permet de caractériser à la fois le niveau de jeu moyen et la régularité du joueur.

Les variables construites sont réparties en quatre familles :
- **Qualité de jeu :** précision ([formule Lichess](https://lichess.org/page/accuracy)), ACPL (perte moyenne par rapport au coup optimal, mesurée en centipions, 100 cp = valeur d'un pion) calculée globalement et par phase de jeu (ouverture, milieu de jeu et finale) et fréquence des imprécisions (50–99 cp), erreurs (100–199 cp) et gaffes (≥ 200 cp).
- **Structure et dynamique du jeu :** régularité de la qualité des coups, score moyen, longueur des parties, écart matériel final, fréquence et moment du roque, répartition des issues (*abandon, échec et mat, nulle et temps écoulé*).
- **Ouvertures :** code ECO de l'ouverture principale et diversité des ouvertures jouées.
- **Gestion du temps :** cadence, temps initial, incrément, temps moyen et variabilité de réflexion par coup, temps consacré à l'ouverture, temps restant en fin de partie et fréquence des situations de zeitnot (< 10 s ou < 10 % du temps initial).

Lichess appariant des joueurs de niveau proche, l'Elo de l'adversaire est exclu des variables explicatives.

Les variables catégorielles sont encodées directement dans le pipeline de prétraitement : *One-Hot Encoding* pour la cadence et *Target Encoding* pour le code ECO, afin de limiter la dimensionnalité.

Les valeurs manquantes, principalement liées à des situations de jeu non rencontrées (par exemple l'absence de roque ou une finale non atteinte sur une partie courte), sont imputées au sein même du pipeline (par la médiane pour les variables numériques et par la valeur la plus fréquente pour les variables catégorielles).

## 3. Méthodologie

L'entraînement et l'évaluation du modèle reposent sur un protocole visant à prévenir les fuites de données et assurer la reproductibilité des expérimentations.

- **Découpage et validation croisée par joueur :** un même joueur pouvant disposer de plusieurs profils (un par cadence), le jeu de données est réparti en ensembles d'entraînement (80 %) et de test (20 %) via *GroupShuffleSplit*, en regroupant les observations par joueur. La comparaison et la sélection des modèles s'appuient sur une validation croisée *GroupKFold* à 5 plis, garantissant qu'un même joueur n'apparaît jamais simultanément en entraînement, en validation ou en test.
- **Comparaison des modèles :** cinq algorithmes sont évalués sur les mêmes plis au sein d'un pipeline scikit-learn unifié : une baseline (moyenne), une régression linéaire régularisée (Ridge) et trois modèles de gradient boosting (XGBoost, LightGBM et CatBoost). La métrique principale est l'erreur absolue moyenne (**MAE**, exprimée en points Elo), complétée par la racine de l'erreur quadratique moyenne (**RMSE**) et le coefficient de détermination (**R²**).
- **Optimisation des hyperparamètres :** à l'issue du benchmark, **CatBoost**, le modèle le plus performant, est retenu pour une optimisation bayésienne avec **Optuna** (algorithme TPE). Ses principaux hyperparamètres sont ajustés par validation croisée, avant un ré-entraînement final sur l'ensemble des données d'entraînement et une évaluation sur le jeu de test.
- **Suivi des expérimentations :** l'ensemble du processus d'entraînement est suivi avec **MLflow**. Les modèles du benchmark, les essais Optuna (enregistrés sous forme de runs imbriqués), ainsi que le pipeline final et ses rapports d'erreur par cadence et par tranche d'Elo sont centralisés pour faciliter la comparaison et le suivi des versions.
- **Explicabilité :** l'interprétation des prédictions repose sur **SHAP** (*TreeExplainer*), qui quantifie la contribution de chaque variable à l'Elo prédit. Ces contributions permettent d'identifier et de visualiser, à l'échelle individuelle, les facteurs influençant la prédiction pour chaque profil.

## 4. Résultats

### Comparaison des modèles (validation croisée à 5 plis)

Les cinq modèles sont évalués sur les mêmes plis de validation croisée (GroupKFold groupé par joueur) sur l'ensemble d'entraînement :

| Modèle | MAE (Elo) | RMSE (Elo) | R² |
| :--- | :---: | :---: | :---: |
| **CatBoost** | **156.3** | **199.5** | **0.796** |
| LightGBM | 160.0 | 204.0 | 0.787 |
| XGBoost | 161.8 | 206.5 | 0.782 |
| Ridge | 211.8 | 269.7 | 0.628 |
| Baseline (moyenne) | 361.3 | 442.4 | -0.001 |

Les modèles de gradient boosting surpassent nettement la régression linéaire (Ridge), ce qui suggère des relations non linéaires entre les caractéristiques du jeu et le classement Elo. **CatBoost** obtient les meilleurs résultats sur l'ensemble des métriques. L'optimisation bayésienne avec **Optuna** permet ensuite de réduire sa MAE en validation croisée à **155.4 Elo**.

---

### Performances sur le jeu de test

Le modèle CatBoost optimisé est ré-entraîné sur l'ensemble des données d'entraînement puis évalué sur le jeu de test (1 605 profils de joueurs jamais vus lors de l'entraînement) :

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

La MAE diminue à mesure que la cadence s'allonge, passant de 169.1 Elo en Bullet à 109.1 Elo en Classique. Cette tendance peut notamment s'expliquer par la pression temporelle plus importante aux cadences rapides, susceptible d'accentuer la variabilité des décisions et des performances d'une partie à l'autre. À l'inverse, les cadences plus longues permettent davantage de réflexion, ce qui peut rendre les indicateurs de qualité de jeu plus représentatifs du niveau du joueur.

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

Les meilleures performances sont obtenues sur les tranches intermédiaires, entre 1400 et 2000 Elo, avec une MAE d'environ 140 Elo. Les erreurs sont plus importantes en dessous de 1400 Elo, particulièrement sous les 1000 Elo, en raison d'une plus forte variabilité d'une partie à l'autre (gaffes fréquentes) et d'un effectif plus restreint. Au-delà de 2000 Elo, l'augmentation de l'erreur peut notamment s'expliquer par la difficulté à distinguer des niveaux de jeu élevés, pour lesquels les différences reposent davantage sur des nuances positionnelles et stratégiques.

## 5. Architecture et application

### Architecture logicielle

L'application repose sur une architecture découplée en deux services, conteneurisée avec **Docker** et orchestrée via **Docker Compose** :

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
- **Interface utilisateur (Streamlit) :** communique avec l'API lorsque la variable d'environnement `API_URL` est renseignée (en local ou via Docker Compose). En son absence, l'application bascule automatiquement en mode autonome local afin de rester déployable directement sur Streamlit Community Cloud.
- **Conteneurisation (Docker) :** l'image intègre l'environnement Python, le moteur Stockfish, le code applicatif et le modèle entraîné, permettant de démarrer l'ensemble des services en une seule commande.

#### Principaux endpoints de l'API

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Vérifie l'état du serveur, le chargement du modèle et la disponibilité de Stockfish |
| `POST` | `/predict/pgn` | Analyse un texte PGN brut et retourne les prédictions Elo ainsi que les statistiques |
| `POST` | `/predict/player` | Récupère les dernières parties d'un joueur (Lichess ou Chess.com) et lance la prédiction |

---

### Fonctionnalités de l'interface

L'application propose plusieurs méthodes d'importation des parties : recherche par pseudo sur **Lichess** ou **Chess.com** (jusqu'aux 20 dernières parties), import de fichiers `.pgn` / `.txt`, collage de texte PGN brut ou test sur des exemples de parties intégrés. Le temps d'analyse par coup accordé à Stockfish est configurable depuis la barre latérale.

Les résultats sont organisés en quatre onglets :

- **Classement prédit :** affiche l'Elo prédit, le nombre de parties, la précision moyenne et l'ACPL moyen pour chaque couple (joueur, cadence). Un tableau complémentaire détaille les résultats partie par partie.
- **Profil du joueur :** affiche une carte de synthèse composée de 6 scores sur 99 (*Ouverture, Milieu de jeu, Finale, Solidité, Régularité, Gestion du temps*), la répartition des erreurs et l'ACPL par phase de jeu.
- **Facteurs clés (SHAP) :** présente un graphique *waterfall* issu de *shap.TreeExplainer* détaillant l'impact positif ou négatif de chaque variable sur la prédiction finale du profil sélectionné.
- **Analyse de partie :** propose un échiquier interactif couplé à Stockfish avec une barre d'évaluation en direct, une classification des coups (*Meilleur coup, Bon coup, Imprécision, Erreur, Gaffe*) et des raccourcis permettant de naviguer directement entre les erreurs du joueur.

## 6. Structure du projet

```text
chess-elo-prediction/
├── .streamlit/             # Configuration Streamlit
├── assets/                 # Ressources (CSS, logo, PGN d'exemple)
├── models/                 # Pipeline CatBoost entraîné (.joblib)
├── notebooks/              # Analyse exploratoire et graphiques
├── src/
│   ├── api.py              # Serveur d'inférence FastAPI
│   ├── config.py           # Constantes et chemins du projet
│   ├── data_loader.py      # Collecte Lichess et APIs joueurs
│   ├── features.py         # Extraction et agrégation des variables
│   ├── predict.py          # Inférence PGN et annotation Stockfish
│   ├── train.py            # Benchmark CV, Optuna et suivi MLflow
│   └── ui.py               # Composants UI, SHAP et échiquier JS
├── app.py                  # Application web Streamlit
├── docker-compose.yml      # Orchestration API + UI
├── Dockerfile              # Image Docker (Python + Stockfish)
└── packages.txt            # Dépendance système (Streamlit Cloud)
```

## 7. Installation et utilisation

Cloner le dépôt :

```bash
git clone https://github.com/Alex-Nanthaphak/chess-elo-prediction.git
cd chess-elo-prediction
```

### Avec Docker (recommandé — API FastAPI + Interface Streamlit)

Prérequis : [Docker Desktop](https://www.docker.com/products/docker-desktop/) installé et démarré.

```bash
docker compose up --build
```

Une fois les conteneurs démarrés, les services sont accessibles aux adresses suivantes :
- **Interface Streamlit :** `http://localhost:8501`
- **Documentation FastAPI (Swagger UI) :** `http://localhost:8000/docs`
- **État de l'API (healthcheck) :** `http://localhost:8000/health`

Pour arrêter les conteneurs : `docker compose down`.

### En local (mode Streamlit autonome)

Prérequis : Python 3.11+ et [Stockfish](https://stockfishchess.org/download/) (nécessaire pour les parties sans évaluations `[%eval]`, configurable via `STOCKFISH_PATH` ou depuis la barre latérale de l'interface Streamlit).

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

# Interface MLflow (http://127.0.0.1:5000)
mlflow ui --port 5000

# Prédiction depuis un fichier PGN
python -m src.predict assets/demo.pgn --time-limit 0.05
```