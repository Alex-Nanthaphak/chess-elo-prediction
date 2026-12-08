# <sub><img src="assets/knight.png" alt="" height="32" /></sub> Prédiction du classement Elo aux échecs

Ce projet vise à prédire le classement Elo des joueurs d'échecs à partir de leurs parties au format PGN, toutes cadences confondues (Bullet, Blitz, Rapide et Classique).

La solution combine l'analyse des coups par le moteur Stockfish et un modèle CatBoost afin d'estimer le niveau des joueurs à partir d'indicateurs tels que la précision des coups, la régularité du jeu et la gestion du temps, tout en expliquant chaque prédiction grâce à SHAP.

Le projet intègre un suivi des expérimentations avec MLflow lors de l'entraînement. L'application, conteneurisée avec Docker, expose ensuite le modèle via une API FastAPI couplée à une interface utilisateur interactive développée avec Streamlit.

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

---