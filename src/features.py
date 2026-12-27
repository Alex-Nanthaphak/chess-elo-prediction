import math
import chess
import chess.pgn
import numpy as np
import pandas as pd

from src.config import ELO_BINS, ELO_LABELS, MAX_ELO_DIFF, MIN_PLIES

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
RES_MAP = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}
KEY_STD_COLS = ["acpl", "acpl_opening", "accuracy_pct"]
TERM_CATEGORIES = ["Nulle", "Abandon", "Temps écoulé", "Échec et mat"]

NON_PAWN_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def get_elo_band(elo: float) -> str:
    """Retourne le libellé de la tranche d'Elo correspondant à la valeur donnée."""
    for lo, hi, label in zip(ELO_BINS[:-1], ELO_BINS[1:], ELO_LABELS):
        if lo <= elo < hi:
            return label
    return ELO_LABELS[-1]


def count_non_pawn_material(board: chess.Board) -> int:
    return sum(
        len(board.pieces(pt, c)) * PIECE_VALUES[pt]
        for c in (chess.WHITE, chess.BLACK)
        for pt in NON_PAWN_PIECES
    )


def mean_nan(values) -> float:
    return float(np.mean(values)) if values else np.nan


def parse_time_control(tc_str: str | None, default_classical: bool = False):
    fallback = (1800, 0, 1800, "Classique") if default_classical else (np.nan, np.nan, np.nan, "Unknown")
    tc = (tc_str or "").strip()

    if not tc or tc in ("-", "?") or "/" in tc:
        return fallback
    try:
        parts = tc.split("+")
        base_s = int(parts[0])
        inc_s = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return fallback

    dur = base_s + 40 * inc_s
    if dur < 180:
        cat = "Bullet"
    elif dur < 480:
        cat = "Blitz"
    elif dur < 1500:
        cat = "Rapide"
    else:
        cat = "Classique"
    return base_s, inc_s, dur, cat


def cp_to_win_pct(cp: float) -> float:
    """Convertit un avantage en centipions en probabilité de victoire [0, 100] (modèle sigmoïde Lichess)."""
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def win_loss_to_accuracy(win_loss: float) -> float:
    """Convertit une perte de chance de gain (win%) en score de précision [0, 100] (formule Lichess)."""
    if win_loss <= 0.0:
        return 100.0
    raw = 103.1668100711649 * math.exp(-0.04354415386753951 * win_loss) - 3.166924740191411 + 1.0
    return float(np.clip(raw, 0.0, 100.0))


def compute_lichess_game_accuracy(
    win_pcts_white: list[float],
    move_accs_all: list[tuple[bool, float]],
) -> dict[bool, float]:
    """Calcule la précision globale Lichess (moyenne pondérée par volatilité + moyenne harmonique)."""
    n_moves = len(move_accs_all)
    if n_moves == 0 or len(win_pcts_white) < 2:
        return {chess.WHITE: np.nan, chess.BLACK: np.nan}

    window_size = min(int(np.clip(n_moves // 10, 2, 8)), len(win_pcts_white))
    first_window = win_pcts_white[:window_size]
    windows = [first_window] * (window_size - 2) + [
        win_pcts_white[i : i + window_size]
        for i in range(len(win_pcts_white) - window_size + 1)
    ]
    weights = [float(np.clip(np.std(w), 0.5, 12.0)) for w in windows]

    result = {}
    for color in (chess.WHITE, chess.BLACK):
        c_accs = [acc for turn, acc in move_accs_all if turn == color]
        c_weights = [w for (turn, _), w in zip(move_accs_all, weights) if turn == color]
        if not c_accs:
            result[color] = np.nan
            continue
        weighted_mean = float(np.average(c_accs, weights=c_weights))
        harmonic_mean = float(len(c_accs) / sum(1.0 / max(1.0, a) for a in c_accs))
        result[color] = (weighted_mean + harmonic_mean) / 2.0
    return result


def extract_features_from_game(
    game: chess.pgn.Game,
    game_id: int = 0,
    require_elo: bool = True,
    default_classical: bool = False,
    min_plies: int = MIN_PLIES,
    max_elo_diff: int | None = MAX_ELO_DIFF,
):
    """Extrait les variables tabulaires d'une partie pour les Blancs et les Noirs."""
    h = game.headers
    if h.get("Variant", "Standard") != "Standard" or h.get("Result") not in RES_MAP:
        return None

    elos = {chess.WHITE: None, chess.BLACK: None}
    if require_elo:
        if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
            return None
        if "rules infraction" in h.get("Termination", "").lower():
            return None
        try:
            elos = {chess.WHITE: int(h["WhiteElo"]), chess.BLACK: int(h["BlackElo"])}
        except (KeyError, ValueError):
            return None
        rating_diffs = h.get("WhiteRatingDiff", "") + h.get("BlackRatingDiff", "")
        if "?" in rating_diffs or not all(400 <= e <= 3200 for e in elos.values()):
            return None
        if max_elo_diff is not None and abs(elos[chess.WHITE] - elos[chess.BLACK]) > max_elo_diff:
            return None

    base_t, inc, _, cat = parse_time_control(h.get("TimeControl", ""), default_classical=default_classical)
    if cat == "Unknown":
        return None

    board = game.board()
    stats = {}
    for c in (chess.WHITE, chess.BLACK):
        stats[c] = {
            "cpls": [], "open": [], "mid": [], "end": [],
            "times": [], "open_t": [], "recap_times": [],
            "blunders": 0, "mistakes": 0, "inacc": 0, "trouble": 0,
            "did_castle": 0, "last_clk": float(base_t),
        }

    prev_eval = 20.0
    prev_win_w = cp_to_win_pct(prev_eval)
    win_pcts_white = [prev_win_w]
    move_accs_all: list[tuple[bool, float]] = []
    ply = 0
    eval_count = 0
    prev_capture_sq: int | None = None

    for node in game.mainline():
        move = node.move
        turn = board.turn
        s = stats[turn]
        ply += 1

        if board.is_castling(move):
            s["did_castle"] = 1

        is_capture = board.is_capture(move)
        is_recapture = is_capture and (prev_capture_sq is not None) and (move.to_square == prev_capture_sq)

        board.push(move)

        ev = node.eval()
        if ev is not None:
            eval_count += 1
            curr_eval = float(np.clip(ev.white().score(mate_score=1000), -1000, 1000))
            curr_win_w = cp_to_win_pct(curr_eval)
            win_pcts_white.append(curr_win_w)

            sign = 1.0 if turn == chess.WHITE else -1.0
            cpl = max(0.0, sign * (prev_eval - curr_eval))
            win_loss = max(0.0, sign * (prev_win_w - curr_win_w))
            s["cpls"].append(cpl)
            move_accs_all.append((turn, win_loss_to_accuracy(win_loss)))

            if count_non_pawn_material(board) <= 26:
                s["end"].append(cpl)
            elif ply <= 20:
                s["open"].append(cpl)
            else:
                s["mid"].append(cpl)

            if cpl >= 200:
                s["blunders"] += 1
            elif cpl >= 100:
                s["mistakes"] += 1
            elif cpl >= 50:
                s["inacc"] += 1

            prev_eval = curr_eval
            prev_win_w = curr_win_w

        clk = node.clock()
        if clk is not None:
            if ply > 2:
                spent = max(0.0, s["last_clk"] - clk + inc)
                s["times"].append(spent)
                if ply <= 20:
                    s["open_t"].append(spent)
                if is_recapture:
                    s["recap_times"].append(spent)
            s["trouble"] += clk < min(10.0, 0.1 * base_t)
            s["last_clk"] = clk

        prev_capture_sq = move.to_square if is_capture else None

    if ply < min_plies or eval_count < ply * 0.7:
        return None

    raw_term = h.get("Termination", "").lower()
    is_time_forfeit = any(k in raw_term for k in ("time forfeit", "on time", "au temps", "temps écoulé"))
    if is_time_forfeit:
        term = "Temps écoulé"
    elif board.is_checkmate():
        term = "Échec et mat"
    elif h["Result"] == "1/2-1/2":
        term = "Nulle"
    else:
        term = "Abandon"

    game_accs = compute_lichess_game_accuracy(win_pcts_white, move_accs_all)

    if len(win_pcts_white) > 2:
        w_arr = np.asarray(win_pcts_white, dtype=float)
        total_var = float(np.sum(np.abs(np.diff(w_arr))))
        net_change = float(abs(w_arr[-1] - w_arr[0]))
        true_volatility = (total_var - net_change) / (len(w_arr) - 1)
    else:
        true_volatility = np.nan

    rows = []
    for c in (chess.WHITE, chess.BLACK):
        s = stats[c]
        n_m = max(1, (ply + int(c)) // 2)
        n_e = max(1, len(s["cpls"]))
        avg_t = mean_nan(s["times"])
        recap_t = mean_nan(s["recap_times"])
        recap_ratio = (
            recap_t / avg_t
            if (pd.notna(recap_t) and pd.notna(avg_t) and avg_t > 0)
            else np.nan
        )

        rows.append({
            "game_id": game_id,
            "color": "Blancs" if c == chess.WHITE else "Noirs",
            "player_name": h.get("White" if c else "Black", "Unknown"),
            "target_elo": elos[c],
            "base_time": base_t,
            "increment": inc,
            "time_category": cat,
            "result_score": RES_MAP[h["Result"]][0 if c else 1],
            "termination_type": term,
            "eco_code": h.get("ECO", "Unknown"),
            "total_plies": ply,
            "did_castle": s["did_castle"],
            "acpl": mean_nan(s["cpls"]),
            "acpl_opening": mean_nan(s["open"]),
            "acpl_middlegame": mean_nan(s["mid"]),
            "acpl_endgame": mean_nan(s["end"]),
            "cpl_std": float(np.std(s["cpls"])) if len(s["cpls"]) > 1 else np.nan,
            "accuracy_pct": game_accs[c],
            "blunder_rate": s["blunders"] / n_e,
            "mistake_rate": s["mistakes"] / n_e,
            "inaccuracy_rate": s["inacc"] / n_e,
            "eval_volatility": true_volatility,
            "avg_time_per_move": mean_nan(s["times"]),
            "std_time_per_move": float(np.std(s["times"])) if s["times"] else np.nan,
            "opening_time_avg": mean_nan(s["open_t"]),
            "recapture_time_ratio": recap_ratio,
            "time_trouble_rate": (s["trouble"] / n_m) if s["times"] else np.nan,
            "final_clock_ratio": (s["last_clk"] / base_t) if s["times"] and base_t > 0 else np.nan,
        })
    return rows


def aggregate_player_profiles(df_games: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Agrège les statistiques de plusieurs parties par profil (player_name, time_category)."""
    num_cols = [
        "base_time", "increment", "did_castle", "acpl", "acpl_opening", "acpl_middlegame",
        "acpl_endgame", "cpl_std", "accuracy_pct", "blunder_rate",
        "mistake_rate", "inaccuracy_rate", "eval_volatility", "avg_time_per_move",
        "std_time_per_move", "opening_time_avg", "recapture_time_ratio", "time_trouble_rate", "final_clock_ratio",
    ]
    num_cols = [c for c in num_cols if c in df_games.columns]
    std_cols = [c for c in KEY_STD_COLS if c in df_games.columns]

    grp = df_games.groupby(["player_name", "time_category"], sort=False)

    agg_df = grp[num_cols].mean().add_suffix("_mean")
    agg_df["acpl_median"] = grp["acpl"].median()
    agg_df = agg_df.join(grp[std_cols].std().add_suffix("_std"))

    term_rates = (
        pd.crosstab(
            [df_games["player_name"], df_games["time_category"]],
            df_games["termination_type"],
            normalize="index",
        )
        .reindex(columns=TERM_CATEGORIES, fill_value=0.0)
        .add_prefix("term_rate_")
    )
    agg_df = agg_df.join(term_rates)

    agg_df["n_games"] = grp.size()
    agg_df["top_eco_code"] = grp["eco_code"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown")

    if include_target and "target_elo" in df_games.columns:
        agg_df["target_elo"] = grp["target_elo"].mean()

    return agg_df.reset_index()