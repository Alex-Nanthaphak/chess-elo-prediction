import argparse
import io
import math
import os
import pickle
import re
import time
import urllib3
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

API_USER_AGENT = "ChessEloPredictor (FastAPI & Streamlit portfolio app)"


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


class ResumableHTTPStream:
    """Flux HTTP en lecture continue qui se reconnecte automatiquement via Range en cas de coupure."""

    def __init__(self, url: str, user_agent: str, max_retries: int = 20):
        self.url = url
        self.user_agent = user_agent
        self.max_retries = max_retries
        self.pos = 0
        self.total_size: int | None = None
        self.resp: requests.Response | None = None

    def _open(self) -> None:
        self.close()
        headers = {"User-Agent": self.user_agent}
        if self.pos > 0:
            headers["Range"] = f"bytes={self.pos}-"
        resp = requests.get(self.url, headers=headers, stream=True, timeout=(15, 60))
        if self.pos > 0 and resp.status_code != 206:
            resp.close()
            raise RuntimeError(f"Reprise HTTP non supportée (code {resp.status_code}).")
        resp.raise_for_status()
        if self.pos == 0 and "Content-Length" in resp.headers:
            self.total_size = int(resp.headers["Content-Length"])
        self.resp = resp

    def read(self, size: int = -1) -> bytes:
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.resp is None:
                    self._open()
                chunk = self.resp.raw.read(size)
                if chunk:
                    self.pos += len(chunk)
                    return chunk
                if self.total_size is None or self.pos >= self.total_size:
                    return b""
                raise urllib3.exceptions.IncompleteRead(self.pos, self.total_size - self.pos)
            except (urllib3.exceptions.HTTPError, requests.RequestException, OSError, TimeoutError) as exc:
                self.close()
                if attempt == self.max_retries:
                    raise
                wait_s = min(30, 2 * attempt)
                tqdm.write(
                    f"[Réseau] Coupure à {self.pos / 1e6:.1f} Mo ({type(exc).__name__}). "
                    f"Reconnexion dans {wait_s}s ({attempt}/{self.max_retries})..."
                )
                time.sleep(wait_s)
        return b""

    def close(self) -> None:
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()


def _save_checkpoint(ckpt_path: Path, state: dict) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, ckpt_path)


def fetch_flagged_players(usernames: list[str], batch_size: int = 300) -> tuple[set[str], set[str]]:
    """Retourne (joueurs_tos_violation, comptes_bots) en minuscules via l'API Lichess."""
    tos_flagged: set[str] = set()
    bot_accounts: set[str] = set()
    headers = {"User-Agent": API_USER_AGENT, "Content-Type": "text/plain"}

    for i in tqdm(range(0, len(usernames), batch_size), desc="Vérification comptes Lichess"):
        batch = usernames[i : i + batch_size]
        payload = ",".join(batch)

        for attempt in range(1, 7):
            try:
                resp = requests.post(
                    "https://lichess.org/api/users",
                    data=payload.encode("utf-8"),
                    headers=headers,
                    timeout=30,
                )
            except requests.RequestException as exc:
                if attempt == 6:
                    raise
                wait_s = min(30, 5 * attempt)
                tqdm.write(f"[Lichess API] Erreur réseau ({type(exc).__name__}), pause {wait_s}s...")
                time.sleep(wait_s)
                continue

            if resp.status_code == 429:
                wait_s = int(resp.headers.get("Retry-After", 65))
                tqdm.write(f"[Lichess 429] Pause de {wait_s}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            for u in resp.json():
                uid = str(u.get("id", "")).lower()
                if u.get("tosViolation"):
                    tos_flagged.add(uid)
                if u.get("title") == "BOT":
                    bot_accounts.add(uid)
            break
        else:
            raise RuntimeError(f"Échec de vérification Lichess après 6 tentatives (lot {i // batch_size + 1}).")
        time.sleep(2.5)

    return tos_flagged, bot_accounts


def clean_and_trim_profiles(
    df: pd.DataFrame,
    target_quotas: dict[str, int],
) -> pd.DataFrame:
    """Retire les comptes bannis/BOT via l'API Lichess puis tronque aux quotas exacts."""
    unique_users = df["player_name"].dropna().astype(str).unique().tolist()
    if not unique_users:
        return df

    tos_flagged, bots = fetch_flagged_players(unique_users)
    excluded = tos_flagged | bots

    df_clean = df[~df["player_name"].str.lower().isin(excluded)].copy()

    print(f"Joueurs uniques vérifiés  : {len(unique_users)}")
    print(f"Comptes ToS violation     : {len(tos_flagged)} ({len(tos_flagged) / len(unique_users):.2%})")
    print(f"Comptes BOT               : {len(bots)} ({len(bots) / len(unique_users):.2%})")
    print(f"Profils sains disponibles : {len(df_clean)} / {len(df)}")

    parts = []
    for cat, quota in target_quotas.items():
        sub = df_clean[df_clean["time_category"] == cat]
        if len(sub) < quota:
            print(f"[Attention] Quota {cat} incomplet après nettoyage : {len(sub)}/{quota}")
        parts.append(sub.head(quota))

    return pd.concat(parts, ignore_index=True)


def collect_dataset(
    dataset_path: Path | str = DATASET_PATH,
    lichess_url: str = LICHESS_URL,
    games_per_player: int = GAMES_PER_PLAYER,
    player_quotas: dict[str, int] = PLAYER_QUOTAS,
    max_raw_games: int = MAX_RAW_GAMES_TO_SCAN,
    clean_banned: bool = True,
    overcollect_ratio: float = 0.10,
    checkpoint_every: int = 100,
    show_progress: bool = True,
) -> pd.DataFrame:
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        print(f"Dataset déjà présent : {dataset_path}")
        return pd.read_parquet(dataset_path)

    raw_path = dataset_path.with_suffix(".raw.parquet")
    collect_quotas = {
        cat: math.ceil(q * (1.0 + overcollect_ratio)) if clean_banned else q
        for cat, q in player_quotas.items()
    }

    if raw_path.exists():
        print(f"Dataset brut existant détecté ({raw_path}), passage direct au nettoyage.")
        df_raw = pd.read_parquet(raw_path)
    else:
        import zstandard as zstd

        ckpt_path = dataset_path.with_suffix(".checkpoint.pkl")
        complete_counts = {cat: 0 for cat in collect_quotas}
        player_rows = defaultdict(list)
        done_pairs = set()
        final_rows = []
        game_id = 0
        last_scanned = 0

        if ckpt_path.exists():
            with open(ckpt_path, "rb") as f:
                state = pickle.load(f)
            if (
                state.get("lichess_url") == lichess_url
                and state.get("games_per_player") == games_per_player
                and state.get("collect_quotas") == collect_quotas
            ):
                complete_counts = state["complete_counts"]
                player_rows = defaultdict(list, state["player_rows"])
                done_pairs = state["done_pairs"]
                final_rows = state["final_rows"]
                game_id = state["game_id"]
                last_scanned = state["last_scanned"]
                print(
                    f"Reprise depuis le checkpoint : {sum(complete_counts.values())} profils déjà collectés "
                    f"({last_scanned:,} parties annotées à sauter)."
                )

        resume_scanned = last_scanned
        completed_since_ckpt = 0
        total_to_collect = sum(collect_quotas.values())

        def persist_state() -> None:
            _save_checkpoint(
                ckpt_path,
                {
                    "lichess_url": lichess_url,
                    "games_per_player": games_per_player,
                    "collect_quotas": collect_quotas,
                    "complete_counts": complete_counts,
                    "player_rows": dict(player_rows),
                    "done_pairs": done_pairs,
                    "final_rows": final_rows,
                    "game_id": game_id,
                    "last_scanned": last_scanned,
                },
            )

        try:
            with ResumableHTTPStream(lichess_url, user_agent=API_USER_AGENT) as http_stream:
                with zstd.ZstdDecompressor().stream_reader(http_stream) as reader, tqdm(
                    total=total_to_collect,
                    initial=sum(complete_counts.values()),
                    desc="Reprise (avance rapide)" if resume_scanned > 0 else f"Profils ({games_per_player} parties/joueur)",
                    disable=not show_progress,
                ) as pbar:
                    pbar.set_postfix(complete_counts)
                    stream = io.TextIOWrapper(io.BufferedReader(reader), encoding="utf-8", errors="replace")

                    for scanned, raw_pgn in enumerate(iter_annotated_raw_pgns(stream), 1):
                        if scanned <= resume_scanned:
                            if scanned % 50_000 == 0:
                                pbar.set_postfix_str(f"avance rapide {scanned:,}/{resume_scanned:,}")
                            continue
                        if resume_scanned > 0 and scanned == resume_scanned + 1:
                            pbar.set_description(f"Profils ({games_per_player} parties/joueur)")
                            pbar.set_postfix(complete_counts)

                        if scanned > max_raw_games or all(
                            complete_counts[c] >= q for c, q in collect_quotas.items()
                        ):
                            break

                        tc = re.search(r'\[TimeControl "([^"]+)"\]', raw_pgn)
                        cat = parse_time_control(tc.group(1))[3] if tc else "Unknown"
                        if cat not in collect_quotas or complete_counts[cat] >= collect_quotas[cat]:
                            last_scanned = scanned
                            continue

                        w = re.search(r'\[White "([^"]+)"\]', raw_pgn)
                        b = re.search(r'\[Black "([^"]+)"\]', raw_pgn)
                        if not (w and b):
                            last_scanned = scanned
                            continue
                        if (w.group(1), cat) in done_pairs and (b.group(1), cat) in done_pairs:
                            last_scanned = scanned
                            continue

                        game = chess.pgn.read_game(io.StringIO(raw_pgn))
                        extracted = extract_features_from_game(game, game_id=game_id) if game else None
                        if not extracted:
                            last_scanned = scanned
                            continue
                        game_id += 1

                        for row in extracted:
                            key = (row["player_name"], cat)
                            if key in done_pairs or complete_counts[cat] >= collect_quotas[cat]:
                                continue
                            player_rows[key].append(row)
                            if len(player_rows[key]) == games_per_player:
                                final_rows.extend(player_rows.pop(key))
                                done_pairs.add(key)
                                complete_counts[cat] += 1
                                completed_since_ckpt += 1
                                pbar.update(1)
                                if complete_counts[cat] == collect_quotas[cat]:
                                    for k in [k for k in player_rows if k[1] == cat]:
                                        del player_rows[k]
                                    pbar.set_postfix(complete_counts)
                                elif sum(complete_counts.values()) % 25 == 0:
                                    pbar.set_postfix(complete_counts)

                        last_scanned = scanned
                        if completed_since_ckpt >= checkpoint_every:
                            persist_state()
                            completed_since_ckpt = 0
        except BaseException as exc:
            if last_scanned > resume_scanned or completed_since_ckpt > 0:
                persist_state()
                print(
                    f"\nCollecte interrompue ({type(exc).__name__}). "
                    f"Checkpoint sauvegardé ({sum(complete_counts.values())} profils) dans {ckpt_path}."
                )
            raise

        if not final_rows:
            raise RuntimeError("Aucun profil complet n'a pu être collecté.")

        df_games = pd.DataFrame(final_rows)
        df_raw = aggregate_player_profiles(df_games, include_target=True)
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_parquet(raw_path, index=False)
        ckpt_path.unlink(missing_ok=True)
        print(f"Dataset brut sauvegardé : {raw_path} ({len(df_raw)} profils)")

    if clean_banned:
        df_final = clean_and_trim_profiles(df_raw, target_quotas=player_quotas)
    else:
        df_final = df_raw

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(dataset_path, index=False)
    print(f"Dataset final prêt : {dataset_path} ({len(df_final)} profils)")
    return df_final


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
        r = requests.get(archive_url, headers=headers, timeout=15)
        r.raise_for_status()
        games = r.json().get("games", [])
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
    parser = argparse.ArgumentParser(description="Collecte et nettoyage du dataset Lichess.")
    parser.add_argument("--output", default=str(DATASET_PATH), help="Chemin du fichier .parquet final")
    parser.add_argument("--skip-clean", action="store_true", help="Ne pas filtrer les comptes bannis via l'API Lichess")
    args = parser.parse_args()

    df = collect_dataset(
        dataset_path=args.output,
        clean_banned=not args.skip_clean,
    )
    n_games_profile = int(df["n_games"].median())
    print(
        f"Profils agrégés : {len(df)} ({len(df) * n_games_profile} parties joueur) | "
        f"Joueurs uniques : {df['player_name'].nunique()}"
    )