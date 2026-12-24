import argparse
import io
import os
from pathlib import Path

import chess.engine
import chess.pgn
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import CADENCE_ORDER, MIN_PLIES, MODEL_PATH, RESULT_LABELS, STOCKFISH_PATH
from src.features import RES_MAP, aggregate_player_profiles, extract_features_from_game
from src.data_loader import fetch_chesscom_pgn, fetch_lichess_pgn


def annotate_with_stockfish(
    game: chess.pgn.Game, engine, time_limit: float = 0.05
) -> tuple[chess.pgn.Game, list[str | None]]:
    board = game.board()
    best_moves: list[str | None] = []
    next_best_uci: str | None = None

    if not board.is_game_over():
        info0 = engine.analyse(board, chess.engine.Limit(time=time_limit))
        pv0 = info0.get("pv")
        if pv0:
            next_best_uci = pv0[0].uci()

    for node in game.mainline():
        best_moves.append(next_best_uci)
        board.push(node.move)
        next_best_uci = None

        if not board.is_game_over():
            info = engine.analyse(board, chess.engine.Limit(time=time_limit))
            if node.eval() is None and "score" in info:
                node.set_eval(info["score"])
            pv = info.get("pv")
            if pv:
                next_best_uci = pv[0].uci()

    return game, best_moves


def predict_elo_from_pgn(
    pgn_source: str | Path,
    model_path: Path | str = MODEL_PATH,
    stockfish_path: str | None = None,
    time_limit: float = 0.05,
    pipeline=None,
    progress_callback=None,
    show_progress: bool = False,
) -> dict:
    """Extrait les parties d'un PGN, agrège chaque profil (joueur, cadence) et prédit son Elo."""
    if isinstance(pgn_source, Path) or (isinstance(pgn_source, str) and os.path.isfile(pgn_source)):
        with open(pgn_source, encoding="utf-8") as f:
            pgn_text = f.read()
    else:
        pgn_text = pgn_source

    if pipeline is None:
        pipeline = joblib.load(model_path)
    feature_cols = list(pipeline.feature_names_in_)
    sf_path = STOCKFISH_PATH if stockfish_path is None else stockfish_path

    stream = io.StringIO(pgn_text)
    games = []
    while True:
        g = chess.pgn.read_game(stream)
        if g is None:
            break
        games.append(g)

    if not games:
        raise ValueError("Aucune partie trouvée dans le PGN.")

    all_rows = []
    analyzed_games = []
    tc_labels = []
    engine = None
    total = len(games)
    skipped_count = 0

    iterator = tqdm(games, desc="Analyse des parties") if show_progress else games

    try:
        for idx, game in enumerate(iterator, 1):
            h = game.headers
            nodes = list(game.mainline())

            if (
                len(nodes) < MIN_PLIES
                or h.get("Variant", "Standard") != "Standard"
                or h.get("Result") not in RES_MAP
            ):
                skipped_count += 1
                if progress_callback:
                    progress_callback(idx, total, skipped_count)
                continue

            best_moves = None
            if any(n.eval() is None for n in nodes[:-1]):
                if not sf_path or not os.path.exists(sf_path):
                    raise ValueError(f"Partie #{idx} sans évaluations [%eval] : chemin Stockfish invalide.")
                if engine is None:
                    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
                game, best_moves = annotate_with_stockfish(game, engine=engine, time_limit=time_limit)

            rows = extract_features_from_game(game, game_id=idx, require_elo=False, default_classical=True)
            if not rows:
                skipped_count += 1
                if progress_callback:
                    progress_callback(idx, total, skipped_count)
                continue

            all_rows.extend(rows)
            tc_raw = h.get("TimeControl", "?")
            cat_lbl = rows[0]["time_category"]
            cadence_lbl = f"{cat_lbl} ({tc_raw})" if tc_raw and tc_raw not in ("-", "?") and "/" not in tc_raw else cat_lbl
            analyzed_games.append({
                "game_id": idx,
                "white": h.get("White", "Unknown"),
                "black": h.get("Black", "Unknown"),
                "cadence": cadence_lbl,
                "result": h.get("Result", "*"),
                "pgn": str(game),
                "best_moves": best_moves,
            })
            tc_labels.extend([h.get("TimeControl", "?")] * 2)
            if progress_callback:
                progress_callback(idx, total, skipped_count)
    finally:
        if engine is not None:
            engine.quit()

    if not all_rows:
        raise ValueError("Aucune partie valide trouvée dans le PGN.")

    df_games = pd.DataFrame(all_rows)
    df_profiles = aggregate_player_profiles(df_games, include_target=False)
    df_profiles["Elo prédit"] = np.round(pipeline.predict(df_profiles[feature_cols])).astype(int)

    games_summary = pd.DataFrame({
        "Partie": df_games["game_id"],
        "Cadence": [
            f"{cat} ({tc})" if tc and tc not in ("-", "?") and "/" not in tc else cat
            for cat, tc in zip(df_games["time_category"], tc_labels)
        ],
        "Camp": df_games["color"],
        "Joueur": df_games["player_name"],
        "Résultat": df_games["result_score"].map(RESULT_LABELS),
        "Précision (%)": df_games["accuracy_pct"].round(1),
        "ACPL": df_games["acpl"].round(1),
    })

    profiles_summary = df_profiles[[
        "time_category", "player_name", "Elo prédit", "n_games", "accuracy_pct_mean", "acpl_mean"
    ]].rename(columns={
        "time_category": "Cadence",
        "player_name": "Joueur",
        "n_games": "Parties",
        "accuracy_pct_mean": "Précision moy. (%)",
        "acpl_mean": "ACPL moyen",
    })

    return {
        "games_summary": games_summary,
        "profiles_summary": profiles_summary,
        "df_games": df_games,
        "df_profiles": df_profiles,
        "n_analyzed": len(all_rows) // 2,
        "n_skipped": skipped_count,
        "analyzed_games": analyzed_games
    }


def predict_elo_from_account(
    platform: str,
    username: str,
    max_games: int = 10,
    model_path: Path | str = MODEL_PATH,
    stockfish_path: str | None = None,
    time_limit: float = 0.05,
    pipeline=None,
    progress_callback=None,
    show_progress: bool = False,
) -> dict:
    """Récupère les dernières parties d'un compte Lichess ou Chess.com et prédit son Elo."""
    plat = platform.strip().lower()
    if plat == "lichess":
        pgn_text = fetch_lichess_pgn(username, max_games=max_games)
    elif plat in ("chesscom", "chess.com"):
        pgn_text = fetch_chesscom_pgn(username, max_games=max_games)
    else:
        raise ValueError(f"Plateforme non supportée : {platform} (attendu : lichess ou chesscom)")

    return predict_elo_from_pgn(
        pgn_text,
        model_path=model_path,
        stockfish_path=stockfish_path,
        time_limit=time_limit,
        pipeline=pipeline,
        progress_callback=progress_callback,
        show_progress=show_progress,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prédit le classement Elo depuis un fichier PGN ou un compte Lichess/Chess.com."
    )
    parser.add_argument("pgn_file", nargs="?", default=None, help="Chemin vers le fichier .pgn à analyser")
    parser.add_argument("--lichess", metavar="PSEUDO", help="Pseudo d'un joueur Lichess")
    parser.add_argument("--chesscom", metavar="PSEUDO", help="Pseudo d'un joueur Chess.com")
    parser.add_argument("--max-games", type=int, default=10, help="Nombre de parties à récupérer (défaut : 10)")
    parser.add_argument(
        "--only-player",
        action="store_true",
        help="Affiche uniquement le joueur importé (sans ses adversaires)",
    )
    parser.add_argument("--model", default=str(MODEL_PATH), help="Chemin vers le modèle .joblib")
    parser.add_argument("--stockfish", default=None, help="Chemin vers l'exécutable Stockfish")
    parser.add_argument("--time-limit", type=float, default=0.05, help="Temps Stockfish par coup en secondes")
    args = parser.parse_args()

    sources = [bool(args.pgn_file), bool(args.lichess), bool(args.chesscom)]
    if sum(sources) != 1:
        parser.error("Fournissez exactement une source : un fichier PGN, --lichess <pseudo> ou --chesscom <pseudo>.")

    target_user = None
    if args.lichess:
        target_user = args.lichess.strip()
        print(f"Récupération des parties de {target_user} sur Lichess...")
        res = predict_elo_from_account(
            "lichess",
            target_user,
            max_games=args.max_games,
            model_path=args.model,
            stockfish_path=args.stockfish,
            time_limit=args.time_limit,
            show_progress=True,
        )
    elif args.chesscom:
        target_user = args.chesscom.strip()
        print(f"Récupération des parties de {target_user} sur Chess.com...")
        res = predict_elo_from_account(
            "chesscom",
            target_user,
            max_games=args.max_games,
            model_path=args.model,
            stockfish_path=args.stockfish,
            time_limit=args.time_limit,
            show_progress=True,
        )
    else:
        res = predict_elo_from_pgn(
            args.pgn_file,
            model_path=args.model,
            stockfish_path=args.stockfish,
            time_limit=args.time_limit,
            show_progress=True,
        )

    n_ok, n_skip = res["n_analyzed"], res["n_skipped"]
    print(f"\n{n_ok} {'partie analysée' if n_ok <= 1 else 'parties analysées'}.")
    if n_skip > 0:
        print(f"{n_skip} {'partie ignorée' if n_skip == 1 else 'parties ignorées'} (moins de 10 coups ou variante non standard).")

    profiles = res["profiles_summary"]
    if target_user and args.only_player:
        own = profiles[profiles["Joueur"].str.lower() == target_user.lower()]
        if not own.empty:
            profiles = own

    for cat in CADENCE_ORDER:
        sub = profiles[profiles["Cadence"] == cat]
        if sub.empty:
            continue
        sub = sub.drop(columns=["Cadence"]).sort_values(["Elo prédit", "Parties"], ascending=[False, False])
        print(f"\n--- {cat} ---")
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.1f}"))