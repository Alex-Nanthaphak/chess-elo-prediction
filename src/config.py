import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SEED = 42

LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst"
GAMES_PER_PLAYER = 15
PLAYER_QUOTAS = {"Bullet": 2500, "Blitz": 2500, "Rapide": 2500, "Classique": 500}
MAX_RAW_GAMES_TO_SCAN = 96_000_000
MIN_PLIES = 20

DATASET_PATH = DATA_DIR / f"lichess_120_000_dataset.parquet"
MODEL_PATH = MODELS_DIR / f"catboost_120_000_model.joblib"
STOCKFISH_PATH = os.getenv("STOCKFISH_PATH") or shutil.which("stockfish") or ""

CADENCE_ORDER = ["Bullet", "Blitz", "Rapide", "Classique"]
META_COLS = ["player_name", "n_games", "target_elo"]
LOW_CARD_CAT = ["time_category"]
HIGH_CARD_CAT = ["top_eco_code"]
RESULT_LABELS = {1.0: "Victoire", 0.5: "Nulle", 0.0: "Défaite"}