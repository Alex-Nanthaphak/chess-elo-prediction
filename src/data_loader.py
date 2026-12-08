import io
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import chess.pgn
import pandas as pd
import requests
from tqdm import tqdm

from src.config import (
    DATASET_PATH,
    GAMES_PER_PLAYER,
    LICHESS_URL,
    MAX_RAW_GAMES_TO_SCAN,
    PLAYER_QUOTAS,
)
from src.features import aggregate_player_profiles, extract_features_from_game, parse_time_control


def iter_annotated_raw_pgns(text_stream):
    headers = []
    for raw_line in text_stream:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("["):
            if line.startswith("[Event "):
                headers = [line]
            else:
                headers.append(line)
        else:
            if "[%eval " in line and headers:
                yield "\n".join(headers) + "\n\n" + line
            headers = []


def load_or_collect_dataset(
    dataset_path: Path | str = DATASET_PATH,
    lichess_url: str = LICHESS_URL,
    games_per_player: int = GAMES_PER_PLAYER,
    player_quotas: dict[str, int] = PLAYER_QUOTAS,
    max_raw_games: int = MAX_RAW_GAMES_TO_SCAN,
    show_progress: bool = True,
) -> pd.DataFrame:
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        return pd.read_parquet(dataset_path)

    import zstandard as zstd

    complete_counts = {cat: 0 for cat in player_quotas}
    player_rows = defaultdict(list)
    done_pairs = set()
    final_rows = []
    game_id = 0

    with requests.get(lichess_url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with zstd.ZstdDecompressor().stream_reader(resp.raw) as reader, tqdm(
            total=sum(player_quotas.values()),
            desc=f"Profils ({games_per_player} parties/joueur)",
            disable=not show_progress,
        ) as pbar:
            stream = io.TextIOWrapper(io.BufferedReader(reader), encoding="utf-8", errors="replace")

            for scanned, raw_pgn in enumerate(iter_annotated_raw_pgns(stream), 1):
                if scanned > max_raw_games or all(complete_counts[c] >= player_quotas[c] for c in player_quotas):
                    break

                tc = re.search(r'\[TimeControl "([^"]+)"\]', raw_pgn)
                cat = parse_time_control(tc.group(1))[3] if tc else "Unknown"
                if cat not in player_quotas or complete_counts[cat] >= player_quotas[cat]:
                    continue

                w = re.search(r'\[White "([^"]+)"\]', raw_pgn)
                b = re.search(r'\[Black "([^"]+)"\]', raw_pgn)
                if not (w and b):
                    continue
                if (w.group(1), cat) in done_pairs and (b.group(1), cat) in done_pairs:
                    continue

                game = chess.pgn.read_game(io.StringIO(raw_pgn))
                extracted = extract_features_from_game(game, game_id=game_id) if game else None
                if not extracted:
                    continue
                game_id += 1

                for row in extracted:
                    key = (row["player_name"], cat)
                    if key in done_pairs or complete_counts[cat] >= player_quotas[cat]:
                        continue
                    player_rows[key].append(row)
                    if len(player_rows[key]) == games_per_player:
                        final_rows.extend(player_rows.pop(key))
                        done_pairs.add(key)
                        complete_counts[cat] += 1
                        pbar.update(1)
                        if complete_counts[cat] == player_quotas[cat]:
                            for k in [k for k in player_rows if k[1] == cat]:
                                del player_rows[k]
                            pbar.set_postfix(complete_counts)
                        elif sum(complete_counts.values()) % 50 == 0:
                            pbar.set_postfix(complete_counts)

    df_games = pd.DataFrame(final_rows)
    df = aggregate_player_profiles(df_games, include_target=True)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dataset_path, index=False)
    return df

API_USER_AGENT = "ChessEloPredictor (FastAPI & Streamlit portfolio app)"


def fetch_lichess_pgn(username: str, max_games: int = 10) -> str:
    clean_user = username.strip()
    url = f"https://lichess.org/api/games/user/{quote(clean_user)}"
    resp = requests.get(
        url,
        params={
            "max": max_games,
            "evals": "true",
            "clocks": "true",
            "opening": "true",
            "perfType": "bullet,blitz,rapid,classical",
        },
        headers={"Accept": "application/x-chess-pgn", "User-Agent": API_USER_AGENT},
        timeout=30,
    )
    if resp.status_code == 404:
        raise ValueError(f"Joueur Lichess introuvable : {clean_user}")
    if resp.status_code == 429:
        raise ValueError("Trop de requêtes vers Lichess. Patientez quelques secondes avant de réessayer.")
    resp.raise_for_status()

    resp.encoding = "utf-8"
    pgn_text = resp.text.strip()
    if not pgn_text:
        raise ValueError(f"Aucune partie standard (Bullet/Blitz/Rapide/Classique) trouvée pour {clean_user}.")
    return pgn_text


def fetch_chesscom_pgn(username: str, max_games: int = 10) -> str:
    headers = {"User-Agent": API_USER_AGENT}
    arch_resp = requests.get(
        f"https://api.chess.com/pub/player/{username.strip().lower()}/games/archives",
        headers=headers,
        timeout=15,
    )
    if arch_resp.status_code == 404:
        raise ValueError(f"Joueur Chess.com introuvable : {username}")
    arch_resp.raise_for_status()

    archives = arch_resp.json().get("archives", [])
    pgns = []
    for archive_url in reversed(archives):
        games = requests.get(archive_url, headers=headers, timeout=15).json().get("games", [])
        for g in reversed(games):
            if g.get("rules") == "chess" and g.get("pgn"):
                pgns.append(g["pgn"])
                if len(pgns) >= max_games:
                    return "\n\n".join(pgns)

    if not pgns:
        raise ValueError("Aucune partie standard récente trouvée pour ce compte Chess.com.")
    return "\n\n".join(pgns)


def fetch_chesscom_avatar(username: str) -> str | None:
    try:
        resp = requests.get(
            f"https://api.chess.com/pub/player/{username.strip().lower()}",
            headers={"User-Agent": API_USER_AGENT},
            timeout=5,
        )
        if resp.ok:
            return resp.json().get("avatar")
    except Exception:
        pass
    return None


if __name__ == "__main__":
    df = load_or_collect_dataset()
    n_games_profile = int(df["n_games"].median())
    print(f"Profils agrégés : {len(df)} ({len(df) * n_games_profile} parties joueur) | Joueurs uniques : {df['player_name'].nunique()}")