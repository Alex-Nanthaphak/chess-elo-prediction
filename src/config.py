import math
import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SEED = 42

LICHESS_URLS = [
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst",
    "https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst",
]
LICHESS_URL = LICHESS_URLS[0]

GAMES_PER_PLAYER = 15

ELO_BINS = [0, 1000, 1200, 1400, 1600, 1800, 2000, 2200, math.inf]
ELO_LABELS = ["<1000", "1000-1200", "1200-1400", "1400-1600", "1600-1800", "1800-2000", "2000-2200", "2200+"]
ELO_QUOTAS = {
    "Bullet": {
        "<1000": 1500,
        "1000-1200": 1500,
        "1200-1400": 1480,
        "1400-1600": 1450,
        "1600-1800": 1450,
        "1800-2000": 1470,
        "2000-2200": 1550,
        "2200+": 2600,
    },
    "Blitz": {
        "<1000": 1710,
        "1000-1200": 1630,
        "1200-1400": 1610,
        "1400-1600": 1570,
        "1600-1800": 1570,
        "1800-2000": 1570,
        "2000-2200": 1580,
        "2200+": 1760,
    },
    "Rapide": {
        "<1000": 1750,
        "1000-1200": 1750,
        "1200-1400": 1750,
        "1400-1600": 1800,
        "1600-1800": 1800,
        "1800-2000": 1800,
        "2000-2200": 1750,
        "2200+": 600,
    },
    "Classique": {
        "<1000": 40,
        "1000-1200": 120,
        "1200-1400": 160,
        "1400-1600": 180,
        "1600-1800": 180,
        "1800-2000": 160,
        "2000-2200": 120,
        "2200+": 40,
    },
}
PLAYER_QUOTAS = {cat: sum(bands.values()) for cat, bands in ELO_QUOTAS.items()}

MAX_RAW_GAMES_TO_SCAN = 96_000_000

MIN_PLIES = 20
COLLECT_MIN_PLIES = 30 
MAX_ELO_DIFF = 300
ELO_PREFILTER_MARGIN = 150

DATASET_PATH = DATA_DIR / "lichess_600_000_stratified_dataset.parquet"
MODEL_PATH = MODELS_DIR / "voting_600_000_model.joblib"
STOCKFISH_PATH = os.getenv("STOCKFISH_PATH") or shutil.which("stockfish") or ""

CADENCE_ORDER = ["Bullet", "Blitz", "Rapide", "Classique"]
META_COLS = ["player_name", "n_games", "target_elo"]
LOW_CARD_CAT = ["time_category"]
HIGH_CARD_CAT = ["top_eco_code"]
RESULT_LABELS = {1.0: "Victoire", 0.5: "Nulle", 0.0: "Défaite"}