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
    COLLECT_MIN_PLIES,
    DATASET_PATH,
    ELO_BINS,
    ELO_LABELS,
    ELO_PREFILTER_MARGIN,
    ELO_QUOTAS,
    GAMES_PER_PLAYER,
    LICHESS_URLS,
    MAX_ELO_DIFF,
    MAX_RAW_GAMES_TO_SCAN,
)
from src.features import (
    aggregate_player_profiles,
    extract_features_from_game,
    get_elo_band,
    parse_time_control,
)

API_USER_AGENT = "ChessEloPredictor (FastAPI & Streamlit portfolio app)"

RE_TIME_CONTROL = re.compile(r'\[TimeControl "([^"]+)"\]')
RE_WHITE = re.compile(r'\[White "([^"]+)"\]')
RE_BLACK = re.compile(r'\[Black "([^"]+)"\]')
RE_WHITE_ELO = re.compile(r'\[WhiteElo "(\d+)"\]')
RE_BLACK_ELO = re.compile(r'\[BlackElo "(\d+)"\]')
RE_VARIANT = re.compile(r'\[Variant "([^"]+)"\]')
RE_TERMINATION = re.compile(r'\[Termination "([^"]+)"\]')
RE_BOT_TITLE = re.compile(r'\[(?:White|Black)Title "BOT"\]')
RE_PROVISIONAL = re.compile(r'\[(?:White|Black)RatingDiff "[^"]*\?[^"]*"\]')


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


def flatten_quotas(elo_quotas: dict[str, dict[str, int]]) -> dict[tuple[str, str], int]:
    return {
        (cat, band): quota
        for cat, bands in elo_quotas.items()
        for band, quota in bands.items()
    }


def get_open_intervals(
    cat: str,
    complete_counts: dict[tuple[str, str], int],
    collect_quotas: dict[tuple[str, str], int],
) -> list[tuple[float, float]]:
    return [
        (lo, hi)
        for lo, hi, label in zip(ELO_BINS[:-1], ELO_BINS[1:], ELO_LABELS)
        if complete_counts.get((cat, label), 0) < collect_quotas.get((cat, label), 0)
    ]


def is_elo_near_open_band(
    elo: float,
    open_intervals: list[tuple[float, float]],
    margin: int,
) -> bool:
    return any((lo - margin) <= elo < (hi + margin) for lo, hi in open_intervals)


def all_quotas_filled(
    complete_counts: dict[tuple[str, str], int],
    collect_quotas: dict[tuple[str, str], int],
) -> bool:
    return all(complete_counts[k] >= q for k, q in collect_quotas.items())


def cat_totals(
    complete_counts: dict[tuple[str, str], int],
    categories,
) -> dict[str, int]:
    return {
        cat: sum(complete_counts.get((cat, band), 0) for band in ELO_LABELS)
        for cat in categories
    }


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
    target_quotas: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Retire les comptes bannis/BOT via l'API Lichess puis tronque aux quotas (cadence, tranche Elo)."""
    unique_users = df["player_name"].dropna().astype(str).unique().tolist()
    if not unique_users:
        return df

    tos_flagged, bots = fetch_flagged_players(unique_users)
    excluded = tos_flagged | bots

    df_clean = df[~df["player_name"].str.lower().isin(excluded)].copy()
    df_clean["elo_band"] = df_clean["target_elo"].apply(get_elo_band)

    print(f"Joueurs uniques vérifiés  : {len(unique_users)}")
    print(f"Comptes ToS violation     : {len(tos_flagged)} ({len(tos_flagged) / len(unique_users):.2%})")
    print(f"Comptes BOT               : {len(bots)} ({len(bots) / len(unique_users):.2%})")
    print(f"Profils sains disponibles : {len(df_clean)} / {len(df)}")

    parts = []
    for cat, band_quotas in target_quotas.items():
        for band, quota in band_quotas.items():
            sub = df_clean[(df_clean["time_category"] == cat) & (df_clean["elo_band"] == band)]
            if len(sub) < quota:
                print(f"[Attention] Quota ({cat}, {band}) incomplet après nettoyage : {len(sub)}/{quota}")
            parts.append(sub.head(quota))

    return pd.concat(parts, ignore_index=True).drop(columns=["elo_band"])


def collect_dataset(
    dataset_path: Path | str = DATASET_PATH,
    lichess_urls: list[str] = LICHESS_URLS,
    games_per_player: int = GAMES_PER_PLAYER,
    elo_quotas: dict[str, dict[str, int]] = ELO_QUOTAS,
    max_raw_games: int = MAX_RAW_GAMES_TO_SCAN,
    min_plies: int = COLLECT_MIN_PLIES,
    max_elo_diff: int | None = MAX_ELO_DIFF,
    elo_prefilter_margin: int = ELO_PREFILTER_MARGIN,
    clean_banned: bool = True,
    overcollect_ratio: float = 0.12,
    checkpoint_every: int = 250,
    finalize: bool = False,
    show_progress: bool = True,
) -> pd.DataFrame | None:
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        print(f"Dataset déjà présent : {dataset_path}")
        return pd.read_parquet(dataset_path)

    lichess_urls = list(lichess_urls)
    if not lichess_urls:
        raise ValueError("Aucune archive Lichess spécifiée dans lichess_urls.")

    raw_path = dataset_path.with_suffix(".raw.parquet")
    base_quotas = flatten_quotas(elo_quotas)
    collect_quotas = {
        key: math.ceil(q * (1.0 + overcollect_ratio)) if clean_banned else q
        for key, q in base_quotas.items()
    }

    if raw_path.exists():
        print(f"Dataset brut existant détecté ({raw_path}), passage direct au nettoyage.")
        df_raw = pd.read_parquet(raw_path)
    else:
        import zstandard as zstd

        ckpt_path = dataset_path.with_suffix(".checkpoint.pkl")
        complete_counts = {key: 0 for key in collect_quotas}
        player_rows = defaultdict(list)
        done_pairs = set()
        final_rows = []
        game_id = 0
        url_index = 0
        last_scanned = 0

        if ckpt_path.exists():
            with open(ckpt_path, "rb") as f:
                state = pickle.load(f)
            state_urls = list(state.get("lichess_urls", []))
            prefix_ok = (
                len(state_urls) <= len(lichess_urls)
                and lichess_urls[: len(state_urls)] == state_urls
            )
            if (
                prefix_ok
                and state.get("games_per_player") == games_per_player
                and state.get("collect_quotas") == collect_quotas
                and state.get("min_plies") == min_plies
                and state.get("max_elo_diff") == max_elo_diff
            ):
                complete_counts = state["complete_counts"]
                player_rows = defaultdict(list, state["player_rows"])
                done_pairs = state["done_pairs"]
                final_rows = state["final_rows"]
                game_id = state["game_id"]
                url_index = state["url_index"]
                last_scanned = state["last_scanned"]
                print(
                    f"Reprise depuis le checkpoint : {sum(complete_counts.values())} profils déjà collectés "
                    f"(archive {url_index + 1}/{len(lichess_urls)}, {last_scanned:,} parties annotées à sauter)."
                )
            else:
                print(
                    "[Info] Checkpoint existant incompatible avec la configuration actuelle "
                    "(URLs, quotas ou filtres modifiés). Redémarrage depuis zéro."
                )

        start_url_index = url_index
        start_last_scanned = last_scanned
        total_to_collect = sum(collect_quotas.values())
        open_intervals_by_cat = {
            cat: get_open_intervals(cat, complete_counts, collect_quotas)
            for cat in elo_quotas
        }

        def persist_state() -> None:
            _save_checkpoint(
                ckpt_path,
                {
                    "lichess_urls": lichess_urls,
                    "games_per_player": games_per_player,
                    "collect_quotas": collect_quotas,
                    "min_plies": min_plies,
                    "max_elo_diff": max_elo_diff,
                    "complete_counts": complete_counts,
                    "player_rows": dict(player_rows),
                    "done_pairs": done_pairs,
                    "final_rows": final_rows,
                    "game_id": game_id,
                    "url_index": url_index,
                    "last_scanned": last_scanned,
                },
            )

        with tqdm(
            total=total_to_collect,
            initial=sum(complete_counts.values()),
            desc=f"Profils ({games_per_player} parties/joueur)",
            disable=not show_progress,
        ) as pbar:
            pbar.set_postfix(cat_totals(complete_counts, elo_quotas.keys()))

            for url_idx in range(start_url_index, len(lichess_urls)):
                if all_quotas_filled(complete_counts, collect_quotas):
                    break

                current_url = lichess_urls[url_idx]
                url_index = url_idx
                resume_scanned = start_last_scanned if url_idx == start_url_index else 0
                last_scanned = resume_scanned
                completed_since_ckpt = 0

                tqdm.write(f"[Archive {url_idx + 1}/{len(lichess_urls)}] {current_url}")
                if resume_scanned > 0:
                    pbar.set_description(f"Reprise archive {url_idx + 1}/{len(lichess_urls)}")
                else:
                    pbar.set_description(f"Archive {url_idx + 1}/{len(lichess_urls)} ({games_per_player} parties/joueur)")
                    pbar.set_postfix(cat_totals(complete_counts, elo_quotas.keys()))

                try:
                    with ResumableHTTPStream(current_url, user_agent=API_USER_AGENT) as http_stream:
                        with zstd.ZstdDecompressor().stream_reader(http_stream) as reader:
                            stream = io.TextIOWrapper(io.BufferedReader(reader), encoding="utf-8", errors="replace")

                            for scanned, raw_pgn in enumerate(iter_annotated_raw_pgns(stream), 1):
                                if scanned <= resume_scanned:
                                    if scanned % 50_000 == 0:
                                        pbar.set_postfix_str(f"avance rapide {scanned:,}/{resume_scanned:,}")
                                    continue
                                if resume_scanned > 0 and scanned == resume_scanned + 1:
                                    pbar.set_description(
                                        f"Archive {url_idx + 1}/{len(lichess_urls)} ({games_per_player} parties/joueur)"
                                    )
                                    pbar.set_postfix(cat_totals(complete_counts, elo_quotas.keys()))

                                if scanned > max_raw_games or all_quotas_filled(complete_counts, collect_quotas):
                                    break

                                tc_m = RE_TIME_CONTROL.search(raw_pgn)
                                cat = parse_time_control(tc_m.group(1))[3] if tc_m else "Unknown"
                                open_intervals = open_intervals_by_cat.get(cat)
                                if not open_intervals:
                                    last_scanned = scanned
                                    continue

                                if RE_BOT_TITLE.search(raw_pgn) or RE_PROVISIONAL.search(raw_pgn):
                                    last_scanned = scanned
                                    continue
                                var_m = RE_VARIANT.search(raw_pgn)
                                if var_m and var_m.group(1) != "Standard":
                                    last_scanned = scanned
                                    continue
                                term_m = RE_TERMINATION.search(raw_pgn)
                                if term_m and "rules infraction" in term_m.group(1).lower():
                                    last_scanned = scanned
                                    continue

                                we_m = RE_WHITE_ELO.search(raw_pgn)
                                be_m = RE_BLACK_ELO.search(raw_pgn)
                                if not (we_m and be_m):
                                    last_scanned = scanned
                                    continue
                                w_elo, b_elo = int(we_m.group(1)), int(be_m.group(1))
                                if not (400 <= w_elo <= 3200 and 400 <= b_elo <= 3200):
                                    last_scanned = scanned
                                    continue
                                if max_elo_diff is not None and abs(w_elo - b_elo) > max_elo_diff:
                                    last_scanned = scanned
                                    continue

                                w_m = RE_WHITE.search(raw_pgn)
                                b_m = RE_BLACK.search(raw_pgn)
                                if not (w_m and b_m):
                                    last_scanned = scanned
                                    continue
                                w_key = (w_m.group(1), cat)
                                b_key = (b_m.group(1), cat)
                                w_ok = (w_key not in done_pairs) and (
                                    w_key in player_rows or is_elo_near_open_band(w_elo, open_intervals, elo_prefilter_margin)
                                )
                                b_ok = (b_key not in done_pairs) and (
                                    b_key in player_rows or is_elo_near_open_band(b_elo, open_intervals, elo_prefilter_margin)
                                )
                                if not (w_ok or b_ok):
                                    last_scanned = scanned
                                    continue

                                game = chess.pgn.read_game(io.StringIO(raw_pgn))
                                extracted = (
                                    extract_features_from_game(
                                        game,
                                        game_id=game_id,
                                        min_plies=min_plies,
                                        max_elo_diff=max_elo_diff,
                                    )
                                    if game
                                    else None
                                )
                                if not extracted:
                                    last_scanned = scanned
                                    continue
                                game_id += 1

                                for row in extracted:
                                    key = (row["player_name"], cat)
                                    current_open = open_intervals_by_cat[cat]
                                    if key in done_pairs or not current_open:
                                        continue
                                    if key not in player_rows and not is_elo_near_open_band(
                                        row["target_elo"], current_open, elo_prefilter_margin
                                    ):
                                        continue

                                    player_rows[key].append(row)
                                    if len(player_rows[key]) == games_per_player:
                                        rows = player_rows.pop(key)
                                        mean_elo = sum(r["target_elo"] for r in rows) / games_per_player
                                        band = get_elo_band(mean_elo)
                                        done_pairs.add(key)

                                        if complete_counts[(cat, band)] < collect_quotas[(cat, band)]:
                                            final_rows.extend(rows)
                                            complete_counts[(cat, band)] += 1
                                            completed_since_ckpt += 1
                                            pbar.update(1)

                                            if complete_counts[(cat, band)] == collect_quotas[(cat, band)]:
                                                updated_open = get_open_intervals(cat, complete_counts, collect_quotas)
                                                open_intervals_by_cat[cat] = updated_open
                                                if not updated_open:
                                                    for k in [k for k in player_rows if k[1] == cat]:
                                                        del player_rows[k]
                                                else:
                                                    prune_margin = elo_prefilter_margin + 100
                                                    to_drop = [
                                                        k for k, p_rows in player_rows.items()
                                                        if k[1] == cat
                                                        and len(p_rows) >= 3
                                                        and not is_elo_near_open_band(
                                                            sum(r["target_elo"] for r in p_rows) / len(p_rows),
                                                            updated_open,
                                                            prune_margin,
                                                        )
                                                    ]
                                                    for k in to_drop:
                                                        del player_rows[k]
                                                tqdm.write(
                                                    f"[Quota atteint] {cat} {band} : "
                                                    f"{complete_counts[(cat, band)]}/{collect_quotas[(cat, band)]}"
                                                )
                                                pbar.set_postfix(cat_totals(complete_counts, elo_quotas.keys()))
                                            elif sum(complete_counts.values()) % 25 == 0:
                                                pbar.set_postfix(cat_totals(complete_counts, elo_quotas.keys()))

                                last_scanned = scanned
                                if completed_since_ckpt >= checkpoint_every:
                                    persist_state()
                                    completed_since_ckpt = 0
                except BaseException as exc:
                    if last_scanned > resume_scanned or completed_since_ckpt > 0:
                        persist_state()
                        print(
                            f"\nCollecte interrompue ({type(exc).__name__}). "
                            f"Checkpoint sauvegardé ({sum(complete_counts.values())}/{total_to_collect} profils, "
                            f"archive {url_index + 1}/{len(lichess_urls)}) dans {ckpt_path}."
                        )
                    raise

                if all_quotas_filled(complete_counts, collect_quotas):
                    break

                url_index = url_idx + 1
                last_scanned = 0
                persist_state()
                tqdm.write(
                    f"[Archive {url_idx + 1}/{len(lichess_urls)} terminée] "
                    f"{sum(complete_counts.values())}/{total_to_collect} profils collectés."
                )

        if not all_quotas_filled(complete_counts, collect_quotas):
            missing = [
                f"{cat} {band}: {complete_counts[(cat, band)]}/{collect_quotas[(cat, band)]}"
                for (cat, band) in collect_quotas
                if complete_counts[(cat, band)] < collect_quotas[(cat, band)]
            ]
            if not finalize:
                print("\nQuotas incomplets après lecture de toutes les archives configurées :")
                for line in missing:
                    print(f"  - {line}")
                print(
                    f"\nCheckpoint conservé dans {ckpt_path}.\n"
                    "  • Pour continuer sur un mois supplémentaire : ajoutez une URL à LICHESS_URLS "
                    "(ou passez --extra-urls <url>) puis relancez.\n"
                    "  • Pour finaliser malgré tout avec les profils déjà collectés : relancez avec --finalize."
                )
                return None
            print(f"\n[Finalisation partielle] {len(missing)} cellule(s) sous le quota de surcollecte.")

        if not final_rows:
            raise RuntimeError("Aucun profil complet n'a pu être collecté.")

        df_games = pd.DataFrame(final_rows)
        df_raw = aggregate_player_profiles(df_games, include_target=True)
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_parquet(raw_path, index=False)
        ckpt_path.unlink(missing_ok=True)
        print(f"Dataset brut sauvegardé : {raw_path} ({len(df_raw)} profils)")

    if clean_banned:
        df_final = clean_and_trim_profiles(df_raw, target_quotas=elo_quotas)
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
    parser = argparse.ArgumentParser(description="Collecte stratifiée et nettoyage du dataset Lichess.")
    parser.add_argument("--output", default=str(DATASET_PATH), help="Chemin du fichier .parquet final")
    parser.add_argument("--skip-clean", action="store_true", help="Ne pas filtrer les comptes bannis via l'API Lichess")
    parser.add_argument(
        "--extra-urls",
        nargs="+",
        default=None,
        help="Archives Lichess supplémentaires à ajouter après LICHESS_URLS",
    )
    parser.add_argument(
        "--overcollect-ratio",
        type=float,
        default=0.12,
        help="Marge de surcollecte avant filtrage ToS/BOT (défaut : 0.12)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=250,
        help="Fréquence de sauvegarde du checkpoint en profils acceptés (défaut : 250)",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Finaliser et nettoyer le dataset même si tous les quotas ne sont pas remplis",
    )
    args = parser.parse_args()

    urls = list(LICHESS_URLS) + [u for u in (args.extra_urls or []) if u not in LICHESS_URLS]

    df = collect_dataset(
        dataset_path=args.output,
        lichess_urls=urls,
        clean_banned=not args.skip_clean,
        overcollect_ratio=args.overcollect_ratio,
        checkpoint_every=args.checkpoint_every,
        finalize=args.finalize,
    )
    if df is not None and not df.empty:
        n_games_profile = int(df["n_games"].median())
        print(
            f"Profils agrégés : {len(df)} ({len(df) * n_games_profile} parties joueur) | "
            f"Joueurs uniques : {df['player_name'].nunique()}"
        )