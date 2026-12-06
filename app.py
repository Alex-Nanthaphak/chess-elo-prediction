import base64
import io
import os
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import requests
from urllib.parse import quote

from src.config import CADENCE_ORDER, MODEL_PATH, STOCKFISH_PATH
from src.predict import predict_elo_from_pgn

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

STOCKFISH_BIN = (
    STOCKFISH_PATH
    or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
)

CADENCE_ICONS = {
    "Bullet": "🚀",
    "Blitz": "⚡",
    "Rapide": "🕒",
    "Classique": "⏳",
}

CARD_HEIGHT = 340
CHART_BG = "#1A1D24"
TEXT_COLOR = "#E0E0E0"
MUTED_COLOR = "#8B949E"

SHAP_CONFIG = {
    "accuracy_pct_mean":      ("Précision moyenne", "{:.1f} %"),
    "accuracy_pct_std":       ("Variabilité de la précision", "{:.1f} pts"),
    "acpl_mean":              ("ACPL moyen", "{:.1f}"),
    "acpl_median":            ("ACPL médian", "{:.1f}"),
    "acpl_std":               ("Variabilité ACPL", "{:.1f}"),
    "acpl_opening_mean":      ("ACPL en ouverture", "{:.1f}"),
    "acpl_opening_std":       ("Variabilité ACPL en ouverture", "{:.1f}"),
    "acpl_middlegame_mean":   ("ACPL en milieu de jeu", "{:.1f}"),
    "acpl_endgame_mean":      ("ACPL en finale", "{:.1f}"),
    "avg_win_pct_loss_mean":  ("Perte moy. chances de gain / coup", "{:.1f} %"),
    "blunder_rate_mean":      ("Taux de gaffes", "{:.1%}"),
    "blunder_rate_std":       ("Variabilité taux de gaffes", "pts_pct"),
    "mistake_rate_mean":      ("Taux d'erreurs", "{:.1%}"),
    "inaccuracy_rate_mean":   ("Taux d'imprécisions", "{:.1%}"),
    "eval_volatility_mean":   ("Volatilité de la position", "{:.0f} cp"),
    "result_score_mean":      ("Score moyen", "{:.2f}"),
    "mat_end_diff_mean":      ("Écart matériel final", "{:+.1f}"),
    "did_castle_mean":        ("Taux de roque", "{:.0%}"),
    "castle_ply_mean":        ("Coup moyen du roque", "move_num"),
    "total_plies_mean":       ("Longueur moyenne", "moves"),
    "total_plies_std":        ("Variabilité de la longueur", "moves"),
    "base_time_mean":         ("Temps initial", "{:.0f} s"),
    "increment_mean":         ("Incrément par coup", "{:.0f} s"),
    "avg_time_per_move_mean": ("Temps moyen par coup", "{:.1f} s"),
    "avg_time_per_move_std":  ("Variabilité temps par coup", "{:.1f} s"),
    "std_time_per_move_mean": ("Variabilité temps intra-partie", "{:.1f} s"),
    "opening_time_avg_mean":  ("Temps moyen en ouverture", "{:.1f} s"),
    "time_trouble_rate_mean": ("Coups joués en zeitnot", "{:.1%}"),
    "final_clock_ratio_mean": ("Temps restant en fin de partie", "{:.1%}"),
    "eco_diversity":          ("Diversité des ouvertures", "{:.0%}"),
    "top_eco_code":           ("Ouverture favorite", "~{:.0f} Elo"),
    "term_rate_Abandon":      ("Fins par abandon", "{:.1%}"),
    "term_rate_Échec et mat": ("Fins par échec et mat", "{:.1%}"),
    "term_rate_Nulle":        ("Parties nulles", "{:.1%}"),
    "term_rate_Temps écoulé": ("Fins au temps", "{:.1%}"),
    "time_category_Bullet":   ("Cadence : Bullet", "bool"),
    "time_category_Blitz":    ("Cadence : Blitz", "bool"),
    "time_category_Rapide":   ("Cadence : Rapide", "bool"),
    "time_category_Classique":("Cadence : Classique", "bool"),
}

def load_css(path: Path) -> None:
    st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

@st.cache_data
def load_demo_pgn(path: Path) -> str:
    return path.read_text(encoding="utf-8")

st.set_page_config(page_title="Prédiction du classement Elo aux échecs", page_icon=str(ASSETS_DIR / "knight.png"), layout="wide")

load_css(ASSETS_DIR / "style.css")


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
        headers={
            "Accept": "application/x-chess-pgn",
            "User-Agent": "ChessEloPredictor (Streamlit portfolio app)",
        },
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
    headers = {"User-Agent": "ChessEloPredictor (Streamlit portfolio app)"}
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

def _update_progress(idx: int, total: int, n_skip: int):
    skip_label = f"{n_skip} {'partie ignorée' if n_skip <= 1 else 'parties ignorées'}"
    suffix = f" | {skip_label}" if n_skip > 0 else ""
    progress.progress(idx / total, text=f"Partie {idx}/{total} traitée{suffix}")


def format_cadence(cat: str) -> str:
    cat_str = str(cat).strip()
    low = cat_str.lower()
    for key, icon in CADENCE_ICONS.items():
        if key.lower()[:5] in low:
            return f"{icon} {cat_str}"
    return cat_str

def _highlight_main(row: pd.Series, main_player: str | None) -> list[str]:
    if main_player and row["Joueur"] == main_player:
        return ["background-color: rgba(129, 182, 76, 0.18); font-weight: 600;"] * len(row)
    return [""] * len(row)

def format_readable_cadence(cadence_val: str) -> str:
    txt = str(cadence_val).strip()

    def _convert_tc(match: re.Match) -> str:
        base_s = int(match.group(1))
        inc_s = int(match.group(2) or 0)
        if base_s >= 60:
            mins, secs = divmod(base_s, 60)
            base_lbl = f"{mins} min" if secs == 0 else f"{mins}m{secs:02d}"
        else:
            base_lbl = f"{base_s} s"
        return f"{base_lbl} + {inc_s}s" if inc_s > 0 else base_lbl

    converted = re.sub(r"\b(\d+)(?:\+(\d+))?\b", _convert_tc, txt)
    return format_cadence(converted)

def build_unified_games_table(games_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game_id, grp in games_summary.groupby("Partie", sort=False):
        white_rows = grp[grp["Camp"].astype(str).str.lower().str.contains("blanc|white|♔|⚪")]
        black_rows = grp[grp["Camp"].astype(str).str.lower().str.contains("noir|black|♚|⚫")]

        w = white_rows.iloc[0] if not white_rows.empty else grp.iloc[0]
        b = black_rows.iloc[0] if not black_rows.empty else (grp.iloc[1] if len(grp) > 1 else None)

        res_w = str(w["Résultat"]).strip().lower()
        if res_w in ("1-0", "0-1", "1/2-1/2", "½-½"):
            score = str(w["Résultat"]).strip()
        elif "victoire" in res_w or res_w in ("1", "1.0", "win"):
            score = "1 - 0"
        elif "défaite" in res_w or "defaite" in res_w or res_w in ("0", "0.0", "loss"):
            score = "0 - 1"
        else:
            score = "½ - ½"

        rows.append({
            "Partie": int(game_id),
            "Cadence": format_readable_cadence(w["Cadence"]),
            "Blancs": w["Joueur"],
            "Score": score,
            "Noirs": b["Joueur"] if b is not None else "—",
            "Préc. B (%)": w["Précision (%)"],
            "Préc. N (%)": b["Précision (%)"] if b is not None else np.nan,
            "ACPL B": w["ACPL"],
            "ACPL N": b["ACPL"] if b is not None else np.nan,
        })
    return pd.DataFrame(rows)

def _sync_from_profil():
    st.session_state["sel_shap"] = st.session_state["sel_profil"]

def _sync_from_shap():
    st.session_state["sel_profil"] = st.session_state["sel_shap"]


def render_chart_card(png_bytes: bytes, height: int = CARD_HEIGHT):
    b64 = base64.b64encode(png_bytes).decode("ascii")
    st.markdown(
        f"""
        <div style="background:{CHART_BG}; border:1px solid rgba(255,255,255,0.12);
                    border-radius:12px; padding:10px 12px; height:{height}px;
                    display:flex; align-items:center; justify-content:center;
                    box-sizing:border-box;">
            <img src="data:image/png;base64,{b64}"
                 style="max-width:100%; max-height:100%; object-fit:contain;" />
        </div>
        """,
        unsafe_allow_html=True,
    )

def estimate_reliability(row_sel: pd.Series) -> tuple[str, int, str]:
    n_g = int(row_sel["n_games"])
    has_clock = pd.notna(row_sel.get("avg_time_per_move_mean"))
    clock_penalty = 0 if has_clock else 20

    if n_g >= 5 and has_clock:
        return "Fiabilité élevée (≥ 5 parties)", 150, "#81B64C"
    if n_g >= 5 and not has_clock:
        return "Fiabilité modérée (sans pendules)", 150 + clock_penalty, "#E6B800"
    if n_g >= 2:
        suffix = "2 à 4 parties" if has_clock else "sans pendules"
        return f"Fiabilité modérée ({suffix})", 200 + clock_penalty, "#E6B800"
    return "Fiabilité faible (1 partie)", 250 + clock_penalty, "#E67E22"


def render_profile_metrics(row_sel: pd.Series):
    rel_label, margin, rel_color = estimate_reliability(row_sel)
    elo = int(row_sel["Elo prédit"])

    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between;
                    gap:10px; margin:6px 0 12px 0;">
            <h3 style="margin:0; padding:0;">
                {row_sel['player_name']}
            </h3>
            <span style="font-size:0.84rem; color:{rel_color}; font-weight:600;
                         background:rgba(255,255,255,0.04); border:1px solid {rel_color}55;
                         border-radius:999px; padding:4px 12px;">
                ● {rel_label} (± {margin} Elo)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1.container(border=True):
        st.metric(
            "Elo prédit",
            f"{elo}",
            help=f"Fourchette indicative : {elo - margin} – {elo + margin} Elo.",
        )
    with m2.container(border=True):
        st.metric("Précision moyenne", f"{row_sel['accuracy_pct_mean']:.1f} %")
    with m3.container(border=True):
        st.metric("ACPL moyen", f"{row_sel['acpl_mean']:.1f}")

def _exp_score(val, k: float, peak: float = 99.0) -> int | None:
    if pd.isna(val):
        return None
    score = peak * np.exp(-k * max(float(val), 0.0))
    return int(np.clip(round(score), 1, 99))


def compute_solidity_score(row_sel: pd.Series) -> int | None:
    b = row_sel.get("blunder_rate_mean")
    m = row_sel.get("mistake_rate_mean")
    i = row_sel.get("inaccuracy_rate_mean")
    if pd.isna(b) or pd.isna(m) or pd.isna(i):
        return None
    scale = 0.01 if max(b, m, i) > 1.0 else 1.0
    weighted_err = (3.0 * b + 1.5 * m + 0.5 * i) * scale
    return _exp_score(weighted_err, k=1.2)


def compute_time_management_score(row_sel: pd.Series) -> int | None:
    avg_t = row_sel.get("avg_time_per_move_mean")
    base_t = row_sel.get("base_time_mean")
    inc_t = row_sel.get("increment_mean")
    acpl = row_sel.get("acpl_mean")
    zt = row_sel.get("time_trouble_rate_mean")

    if pd.isna(avg_t) or pd.isna(base_t):
        return None

    budget_per_move = max(float(base_t) / 40.0 + (0.0 if pd.isna(inc_t) else float(inc_t)), 1.0)
    pace = float(avg_t) / budget_per_move
    zt = 0.0 if pd.isna(zt) else float(np.clip(zt, 0.0, 1.0))
    acpl_val = 50.0 if pd.isna(acpl) else max(float(acpl), 0.0)

    slow_penalty = 1.4 * max(0.0, pace - 0.95) ** 2
    rush_factor = max(0.0, 0.65 - pace)
    rush_penalty = 2.0 * rush_factor * (acpl_val / 100.0)
    quality_penalty = 0.003 * acpl_val
    zt_penalty = 2.0 * zt

    score = 99.0 * np.exp(-(slow_penalty + rush_penalty + quality_penalty + zt_penalty))
    return int(np.clip(round(score), 1, 99))


def compute_regularity_score(row_sel: pd.Series) -> int | None:
    return _exp_score(row_sel.get("cpl_std_mean"), k=0.0045)


def _bar_color_99(score: int) -> str:
    if score >= 75:
        return "#81B64C"
    if score >= 50:
        return "#4D8CC4"
    return "#E6B800"


def render_profile_card_99(row_sel: pd.Series):
    stats = [
        ("Ouverture", _exp_score(row_sel.get("acpl_opening_mean"), k=0.0125), "Non atteinte"),
        ("Milieu de jeu", _exp_score(row_sel.get("acpl_middlegame_mean"), k=0.010), "Non atteinte"),
        ("Finale", _exp_score(row_sel.get("acpl_endgame_mean"), k=0.009), "Non atteinte"),
        ("Solidité", compute_solidity_score(row_sel), "Indisponible"),
        ("Régularité", compute_regularity_score(row_sel), "Partie courte"),
        ("Gestion du temps", compute_time_management_score(row_sel), "Sans pendules"),
    ]

    valid_scores = [s for _, s, _ in stats if s is not None]
    overall = int(round(np.mean(valid_scores))) if valid_scores else 50

    rows_html = []
    for label, score, empty_txt in stats:
        if score is None:
            rows_html.append(
                f"<div style='margin-bottom:10px;'>"
                f"  <div style='display:flex; justify-content:space-between; font-size:0.84rem; margin-bottom:4px;'>"
                f"    <span style='color:#9CA3AF;'>{label}</span>"
                f"    <span style='color:#6B7280; font-style:italic;'>{empty_txt}</span>"
                f"  </div>"
                f"  <div style='height:7px; border-radius:999px; border:1px dashed #4B5563;'></div>"
                f"</div>"
            )
        else:
            color = _bar_color_99(score)
            rows_html.append(
                f"<div style='margin-bottom:10px;'>"
                f"  <div style='display:flex; justify-content:space-between; font-size:0.84rem; margin-bottom:4px;'>"
                f"    <span style='color:#D1D5DB;'>{label}</span>"
                f"    <strong style='color:#FFFFFF;'>{score}</strong>"
                f"  </div>"
                f"  <div style='height:7px; border-radius:999px; background:rgba(255,255,255,0.08); overflow:hidden;'>"
                f"    <div style='width:{score}%; height:100%; background:{color}; border-radius:999px;'></div>"
                f"  </div>"
                f"</div>"
            )

    st.markdown(
        f"""
        <div style="background:{CHART_BG}; border:1px solid rgba(255,255,255,0.12);
                    border-radius:12px; padding:14px 18px; color:#E0E0E0;
                    height:{CARD_HEIGHT}px; box-sizing:border-box;
                    display:flex; flex-direction:column; justify-content:space-between;">
            <div style="display:flex; justify-content:space-between; align-items:baseline;
                        border-bottom:1px solid rgba(255,255,255,0.10); padding-bottom:8px;">
                <div>
                    <div style="font-size:0.78rem; color:#9CA3AF; text-transform:uppercase; letter-spacing:0.04em;">
                        Note globale
                    </div>
                    <div style="font-size:1.65rem; font-weight:800; color:#81B64C; line-height:1.1;">
                        {overall} <span style="font-size:0.9rem; font-weight:600; color:#A7A6A2;">/ 99</span>
                    </div>
                </div>
                <span style="font-size:0.85rem; color:#A7A6A2;">{format_cadence(row_sel['time_category'])}</span>
            </div>
            <div>{''.join(rows_html)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def fig_to_png(fig, dpi: int = 300, bg_color: str | None = CHART_BG):
    buf = io.BytesIO()
    if bg_color is None:
        fig.patch.set_alpha(0.0)
        for ax in fig.axes:
            ax.patch.set_alpha(0.0)
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", transparent=True)
    else:
        fig.patch.set_facecolor(bg_color)
        for ax in fig.axes:
            ax.patch.set_facecolor(bg_color)
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=bg_color)
    plt.close(fig)
    return buf.getvalue()

def style_dark_ax(ax, hide_y_axis: bool = False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.tick_params(axis="x", colors=TEXT_COLOR)

    if hide_y_axis:
        ax.spines["left"].set_visible(False)
        ax.yaxis.set_visible(False)
    else:
        ax.spines["left"].set_color(MUTED_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.tick_params(axis="y", colors=TEXT_COLOR)

def format_shap_value(fmt: str, val: float) -> str:
    if fmt == "bool":
        return "Oui" if val >= 0.5 else "Non"
    if fmt == "pts_pct":
        return f"{val * 100:.1f} pts"
    if fmt == "moves":
        return f"{val / 2:.1f} coups"
    if fmt == "move_num":
        return f"{val / 2:.1f}"
    text = fmt.format(val)
    return text.replace("%", " %") if fmt.endswith("%}") else text

def plot_shap_waterfall(
    shap_values: np.ndarray,
    base_value: float,
    feature_names: list[str],
    display_vals: list[str],
    max_display: int = 10,
):
    n_feat = len(shap_values)
    order = np.argsort(np.abs(shap_values))[::-1]
    has_other = n_feat > max_display

    if has_other:
        top_idx = order[: max_display - 1]
        rest_idx = order[max_display - 1 :]
        vals = [float(shap_values[i]) for i in reversed(top_idx)]
        labels = [f"{feature_names[i]} ({display_vals[i]})" for i in reversed(top_idx)]
        vals.insert(0, float(shap_values[rest_idx].sum()))
        labels.insert(0, f"{len(rest_idx)} autres facteurs")
    else:
        vals = [float(shap_values[i]) for i in reversed(order)]
        labels = [f"{feature_names[i]} ({display_vals[i]})" for i in reversed(order)]

    starts, cur = [], base_value
    for v in vals:
        starts.append(cur)
        cur += v
    pred_value = cur

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y_pos = np.arange(len(vals))
    colors = ["#FF0051" if v >= 0 else "#008BFB" for v in vals]

    ax.barh(y_pos, vals, left=starts, height=0.62, color=colors, edgecolor="none", zorder=3)

    for i in range(len(vals) - 1):
        x_conn = starts[i] + vals[i]
        ax.plot([x_conn, x_conn], [y_pos[i] + 0.31, y_pos[i + 1] - 0.31],
                color=MUTED_COLOR, linestyle=":", linewidth=1.0, zorder=2)

    ax.axvline(base_value, color=MUTED_COLOR, linestyle="--", linewidth=1.0, zorder=1)
    ax.axvline(pred_value, color=TEXT_COLOR, linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)

    all_x = starts + [s + v for s, v in zip(starts, vals)] + [base_value, pred_value]
    span = max(max(all_x) - min(all_x), 60.0)
    ax.set_xlim(min(all_x) - span * 0.16, max(all_x) + span * 0.16)
    ax.set_ylim(-1.05, len(vals) + 0.15)

    for y, s, v in zip(y_pos, starts, vals):
        txt = f"{v:+.0f}"
        if abs(v) >= span * 0.09:
            ax.text(s + v / 2, y, txt, ha="center", va="center",
                    color="#FFFFFF", fontsize=9.5, fontweight="bold", zorder=4)
        else:
            offset = span * 0.015 if v >= 0 else -span * 0.015
            ax.text(s + v + offset, y, txt, ha="left" if v >= 0 else "right", va="center",
                    color="#FF4B7D" if v >= 0 else "#4DA6FF", fontsize=9.5, fontweight="bold", zorder=4)

    ax.text(base_value, -0.72, f"E[f(X)] = {round(base_value)}",
            ha="center", va="center", color=MUTED_COLOR, fontsize=10, fontweight="bold")
    ax.text(pred_value, len(vals) - 0.45, f"f(x) = {round(pred_value)}",
            ha="center", va="bottom", color=TEXT_COLOR, fontsize=10.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, color=TEXT_COLOR)
    if has_other:
        ax.get_yticklabels()[0].set_color(MUTED_COLOR)

    ax.tick_params(axis="x", colors=MUTED_COLOR, labelsize=9)
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(MUTED_COLOR)
    ax.grid(axis="x", color=MUTED_COLOR, alpha=0.15, zorder=0)
    plt.tight_layout()
    return fig


@st.cache_resource
def load_pipeline_and_explainer():
    pipeline = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(pipeline["model"])
    return pipeline, explainer

pipeline, shap_explainer = load_pipeline_and_explainer()
feature_cols = list(pipeline.feature_names_in_)


# Interface Streamlit
st.title("♘ Prédiction du classement Elo aux échecs")

st.markdown(
    "Modèle CatBoost entraîné sur 120 000 parties, couplé au moteur Stockfish pour évaluer chaque coup.   \n"
    "Compatible Lichess, Chess.com et toute partie en ligne ou sur échiquier au format PGN (résultats en équivalent Elo Lichess)."
)
st.caption("Pour une prédiction optimale, fournissez plusieurs parties d'un même joueur dans la même cadence.")

# Barre latérale
with st.sidebar:
    st.header("Paramètres")
    sf_time = st.slider(
            "Temps Stockfish par coup (s)",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01,
            help="Plus élevé = évaluation plus fine, mais plus lente.",
        )
    if STOCKFISH_BIN and os.path.exists(STOCKFISH_BIN):
        sf_path = STOCKFISH_BIN
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:8px; font-size:0.88rem;
                        color:#C8D1C4; background:rgba(129,182,76,0.12);
                        border:1px solid rgba(129,182,76,0.35); border-radius:8px;
                        padding:6px 12px; margin-top:4px; margin-bottom:12px;">
                <span style="width:8px; height:8px; border-radius:50%;
                             background-color:#81B64C; display:inline-block;"></span>
                <span>Moteur Stockfish prêt</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        with st.form("stockfish_form"):
            sf_path = st.text_input("Chemin local vers Stockfish", value=st.session_state.get("sf_path", ""))
            if st.form_submit_button("Appliquer", use_container_width=True):
                st.session_state["sf_path"] = sf_path.strip()
        sf_path = st.session_state.get("sf_path", sf_path)

    st.header("Lexique")
    st.caption(
        "**Précision** : score (0 à 100 %) évaluant la qualité globale des coups ([**formule Lichess**](https://lichess.org/page/accuracy)).  \n\n"
        "**ACPL** : perte moyenne par rapport au coup optimal, mesurée en centipions (100 cp = valeur d'un pion ; plus bas = meilleur).  \n\n"
        "**Zeitnot** : proportion de coups joués avec très peu de temps restant (< 10 s ou < 10 % du temps initial)."
    )


# Zone d'importation
has_results = isinstance(st.session_state.get("results"), dict)
run_id = st.session_state.get("run_id", 0)
expander_label = "Importer ou coller des parties PGN" + ("\u200b" * run_id)

with st.expander(expander_label, expanded=not has_results):
    tab_api, tab_upload, tab_paste = st.tabs(
        ["Importer via un pseudo", "Importer des fichiers", "Coller un texte PGN"]
    )
    pgn_input = ""

    with tab_api:
        c1, c2, c3 = st.columns([1.2, 2, 1.3])
        platform = c1.selectbox("Plateforme", ["Lichess", "Chess.com"])
        api_user = c2.text_input("Nom d'utilisateur", placeholder="ex. DrNykterstein")
        api_max = c3.number_input("Dernières parties", min_value=1, max_value=20, value=5)
        st.caption("Appuyez sur **Entrée** après avoir saisi le pseudo pour activer le bouton de prédiction.")

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Choisissez un ou plusieurs fichiers (.pgn, .txt)",
            type=["pgn", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            pgn_input = "\n\n".join(
                f.getvalue().decode("utf-8", errors="replace") for f in uploaded_files
            )

    with tab_paste:
        pasted = st.text_area("Collez le contenu PGN ici", height=180)
        st.caption("Cliquez en dehors de la zone (ou appuyez sur **Ctrl + Entrée**) pour activer le bouton de prédiction.")
        if pasted.strip():
            pgn_input = pasted

    has_input = bool(pgn_input.strip() or api_user.strip())
    col_run, col_demo = st.columns([2, 1])
    with col_run:
        run_clicked = st.button(
            "Prédire le classement Elo",
            type="primary",
            use_container_width=True,
            disabled=not has_input,
        )
    with col_demo:
        demo_clicked = st.button(
            "Tester avec un exemple",
            icon=":material/auto_awesome:",
            use_container_width=True,
        )

# Prédiction du classement Elo
if run_clicked or demo_clicked:
    progress = st.progress(0, text="Préparation de l'analyse...")
    analysis_ok = False

    try:
        if demo_clicked:
            source_pgn = load_demo_pgn(ASSETS_DIR / "demo.pgn")
        elif api_user.strip():
            progress.progress(0, text=f"Récupération des parties de {api_user.strip()} sur {platform}...")
            if platform == "Lichess":
                source_pgn = fetch_lichess_pgn(api_user, max_games=int(api_max))
            else:
                source_pgn = fetch_chesscom_pgn(api_user, max_games=int(api_max))
        else:
            source_pgn = pgn_input

        st.session_state["results"] = predict_elo_from_pgn(
            source_pgn,
            pipeline=pipeline,
            stockfish_path=sf_path,
            time_limit=sf_time,
            progress_callback=_update_progress,
        )
        analysis_ok = True
        st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
        st.session_state["plot_cache"] = {}
        st.session_state.pop("sel_profil", None)
        st.session_state.pop("sel_shap", None)
        st.session_state["imported_user"] = (
            api_user.strip().lower() if (not demo_clicked and api_user.strip()) else None
        )
    except Exception as e:
        st.session_state.pop("results", None)
        st.error(str(e))
    finally:
        progress.empty()

    if analysis_ok:
        st.rerun()


if has_results:
    res = st.session_state["results"]
    games_summary = res["games_summary"]
    profiles_summary = res["profiles_summary"]
    n_analyzed = res["n_analyzed"]
    n_skipped = res["n_skipped"]
    plot_cache = st.session_state.setdefault("plot_cache", {})

    df_profiles = (
        res["df_profiles"]
        .assign(
            _cat_order=pd.Categorical(res["df_profiles"]["time_category"], categories=CADENCE_ORDER, ordered=True)
        )
        .sort_values(["_cat_order", "Elo prédit", "n_games"], ascending=[True, False, False])
        .drop(columns="_cat_order")
        .reset_index(drop=True)
    )

    n_profiles = len(df_profiles)
    if n_profiles > 0:
        default_idx = int(
            df_profiles.sort_values(["n_games", "Elo prédit"], ascending=[False, False]).index[0]
        )
        for key in ("sel_profil", "sel_shap"):
            val = st.session_state.get(key)
            if not isinstance(val, int) or not (0 <= val < n_profiles):
                st.session_state[key] = default_idx

    analyzed_txt = "1 partie analysée" if n_analyzed == 1 else f"{n_analyzed} parties analysées"
    if n_skipped > 0:
        skip_txt = "1 partie ignorée" if n_skipped == 1 else f"{n_skipped} parties ignorées"
        st.caption(f"{analyzed_txt}.  \n {skip_txt} (moins de 10 coups, variante non standard ou cadence non reconnue).")
    else:
        st.caption(f"{analyzed_txt}.")

    tab_rank, tab_profile, tab_shap = st.tabs(["Classement prédit", "Qualité des coups", "Facteurs clés (SHAP)"])

    # Onglet Classement prédit
    with tab_rank:
        imported_user = st.session_state.get("imported_user")
        present_cats = [c for c in CADENCE_ORDER if c in profiles_summary["Cadence"].values]
        if present_cats:
            cols = st.columns(min(len(present_cats), 2))
            for i, cat in enumerate(present_cats):
                sub = (
                    profiles_summary[profiles_summary["Cadence"] == cat]
                    .drop(columns=["Cadence"])
                    .sort_values(["Elo prédit", "Parties"], ascending=[False, False])
                    [["Joueur", "Elo prédit", "Parties", "Précision moy. (%)", "ACPL moyen"]]
                )

                main_player = None
                if imported_user:
                    matches = sub.loc[sub["Joueur"].str.lower() == imported_user, "Joueur"]
                    if not matches.empty:
                        main_player = matches.iloc[0]
                elif len(sub) > 1:
                    max_games = sub["Parties"].max()
                    top_players = sub.loc[sub["Parties"] == max_games, "Joueur"]
                    if len(top_players) == 1:
                        main_player = top_players.iloc[0]

                styled_sub = (
                    sub.round({"Précision moy. (%)": 1, "ACPL moyen": 1})
                    .style.apply(_highlight_main, axis=1, main_player=main_player)
                    .set_properties(subset=["Elo prédit"], **{"font-weight": "bold"})
                    .format({
                        "Elo prédit": "{:.0f}",
                        "Précision moy. (%)": "{:.1f}",
                        "ACPL moyen": "{:.1f}",
                    })
                )
                with cols[i % len(cols)]:
                    st.markdown(f"**{format_cadence(cat)}**")
                    st.dataframe(
                        styled_sub,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Précision moy. (%)": st.column_config.NumberColumn(format="%.1f"),
                            "ACPL moyen": st.column_config.NumberColumn(format="%.1f"),
                        },
                    )

        expander_title = (
            "Voir le détail de la partie analysée"
            if n_analyzed == 1
            else f"Voir le détail des {n_analyzed} parties analysées"
        )
        with st.expander(expander_title):
            unified_games = build_unified_games_table(games_summary)
            st.dataframe(
                unified_games,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Partie": st.column_config.NumberColumn(format="#%d"),
                    "Préc. B (%)": st.column_config.NumberColumn(format="%.1f"),
                    "Préc. N (%)": st.column_config.NumberColumn(format="%.1f"),
                    "ACPL B": st.column_config.NumberColumn(format="%.1f"),
                    "ACPL N": st.column_config.NumberColumn(format="%.1f"),
                },
            )

    options = [
        f"{format_cadence(r['time_category'])}\u00A0 | \u00A0{r['player_name']} ({r['n_games']} {'partie' if r['n_games'] == 1 else 'parties'} - Elo prédit : {r['Elo prédit']})"
        for _, r in df_profiles.iterrows()
    ]

    # Onglet Qualité des coups
    with tab_profile:
        if n_profiles > 0:
            selected_idx = st.selectbox(
                "Sélectionner un joueur :",
                range(n_profiles),
                format_func=lambda i: options[i],
                key="sel_profil",
                on_change=_sync_from_profil,
            )
            row_sel = df_profiles.iloc[selected_idx]
            profile_key = (row_sel["time_category"], row_sel["player_name"])
            render_profile_metrics(row_sel)

            cache_key = ("profile_charts", profile_key)
            if cache_key not in plot_cache:
                phases = [
                    ("Ouverture\n(coups 1-10)", row_sel["acpl_opening_mean"], "#4D8CC4"),
                    ("Milieu de jeu\n(coups 11-30)", row_sel["acpl_middlegame_mean"], "#4D8CC4"),
                    ("Finale\n(coups 31+)", row_sel["acpl_endgame_mean"], "#4D8CC4"),
                ]
                labels1 = [p[0] for p in phases]
                vals1 = [p[1] if pd.notna(p[1]) else 0.0 for p in phases]
                colors1 = [p[2] if pd.notna(p[1]) else "#4B5563" for p in phases]
                ymax1 = max(max(vals1, default=0.0) * 1.25, 20.0)

                fig1, ax1 = plt.subplots(figsize=(5.0, 4.0))
                bars1 = ax1.bar(labels1, vals1, color=colors1, width=0.58)
                for idx_b, (bar, (_, raw_val, _)) in enumerate(zip(bars1, phases)):
                    x_center = bar.get_x() + bar.get_width() / 2
                    if pd.notna(raw_val):
                        ax1.text(
                            x_center, raw_val + ymax1 * 0.025, f"{raw_val:.1f}",
                            ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold",
                        )
                    else:
                        ax1.text(
                            x_center, ymax1 * 0.08, "Non atteinte",
                            ha="center", va="bottom", color=MUTED_COLOR, fontsize=9, style="italic",
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="none", edgecolor=MUTED_COLOR, linestyle="--"),
                        )

                ax1.set_title("ACPL moyen par phase de jeu", pad=12, fontweight="bold")
                ax1.set_ylabel("ACPL moyen")
                ax1.set_ylim(0, ymax1)
                style_dark_ax(ax1, hide_y_axis=True)

                for tick_lbl, (_, raw_val, _) in zip(ax1.get_xticklabels(), phases):
                    if pd.isna(raw_val):
                        tick_lbl.set_color(MUTED_COLOR)
                plt.tight_layout()
                png1 = fig_to_png(fig1)

                err_rates = {
                    "Imprécisions\n(50-99 cp)": row_sel["inaccuracy_rate_mean"],
                    "Erreurs\n(100-199 cp)": row_sel["mistake_rate_mean"],
                    "Gaffes\n(≥ 200 cp)": row_sel["blunder_rate_mean"],
                }
                scale = 100.0 if max(err_rates.values(), default=0) <= 1.0 else 1.0
                err_pct = {k: v * scale for k, v in err_rates.items()}
                ymax2 = max(max(err_pct.values(), default=10.0) * 1.25, 5.0)

                fig2, ax2 = plt.subplots(figsize=(5.0, 4.0))
                bars2 = ax2.bar(
                    err_pct.keys(),
                    err_pct.values(),
                    color=["#E6B800", "#E67E22", "#C0392B"],
                    width=0.58,
                )
                ax2.bar_label(bars2, fmt="%.1f %%", padding=4, color=TEXT_COLOR, fontweight="bold")
                ax2.set_title("Répartition des erreurs par coup", pad=12, fontweight="bold")
                ax2.set_ylim(0, ymax2)
                style_dark_ax(ax2, hide_y_axis=True)
                plt.tight_layout()
                png2 = fig_to_png(fig2)

                plot_cache[cache_key] = (png1, png2)

            png1, png2 = plot_cache[cache_key]
            col_card, col_g1, col_g2 = st.columns([0.9, 1.15, 1.15])
            with col_card:
                render_profile_card_99(row_sel)
            with col_g1:
                render_chart_card(png2)
            with col_g2:
                render_chart_card(png1)

    # Onglet Facteurs clés (SHAP)
    with tab_shap:
        if n_profiles > 0:
            selected_idx = st.selectbox(
                "Sélectionner un joueur :",
                range(n_profiles),
                format_func=lambda i: options[i],
                key="sel_shap",
                on_change=_sync_from_shap,
            )
            row_sel = df_profiles.iloc[selected_idx]
            profile_key = (row_sel["time_category"], row_sel["player_name"])
            render_profile_metrics(row_sel)

            cache_key = ("shap", profile_key)
            if cache_key not in plot_cache:
                prep = pipeline["prep"]
                X_one = df_profiles.iloc[[selected_idx]][feature_cols]
                X_arr = prep.transform(X_one)
                if hasattr(X_arr, "toarray"):
                    X_arr = X_arr.toarray()

                raw_names = [c.split("__")[-1] for c in prep.get_feature_names_out()]
                fr_names = [SHAP_CONFIG[c][0] if c in SHAP_CONFIG else c for c in raw_names]

                display_vals = []
                for name, val in zip(raw_names, X_arr[0]):
                    if name == "top_eco_code":
                        display_vals.append(str(row_sel["top_eco_code"]))
                    elif name in SHAP_CONFIG:
                        display_vals.append(format_shap_value(SHAP_CONFIG[name][1], val))
                    else:
                        display_vals.append(f"{val:.1f}")

                sv = shap_explainer(X_arr)
                base_elo = round(float(sv.base_values[0]))
                pred_elo = round(float(sv.base_values[0] + sv.values[0].sum()))

                fig = plot_shap_waterfall(
                    sv.values[0], float(sv.base_values[0]), fr_names, display_vals, max_display=10
                )
                plot_cache[cache_key] = (fig_to_png(fig), base_elo, pred_elo)

            shap_png, base_elo, pred_elo = plot_cache[cache_key]
            st.caption(
                f"En partant de l'Elo moyen de référence en bas ($E[f(X)] = {base_elo}$), "
                f"les barres rouges tirent l'Elo prédit vers le haut et les barres bleues le tirent vers le bas, "
                f"jusqu'à la prédiction finale en haut ($f(x) = {pred_elo}$)."
            )

            col_shap, _ = st.columns([1.6, 0.4])
            with col_shap:
                st.image(shap_png, use_container_width=True)