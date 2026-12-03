import io
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.config import CADENCE_ORDER, MODEL_PATH, STOCKFISH_PATH
from src.predict import predict_elo_from_pgn

st.set_page_config(page_title="Prédiction du classement Elo aux échecs", page_icon="♟️", layout="wide")

STOCKFISH_BIN = (
    STOCKFISH_PATH
    or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
)

def _update_progress(idx: int, total: int, n_skip: int):
    skip_label = f"{n_skip} {'partie ignorée' if n_skip <= 1 else 'parties ignorées'}"
    suffix = f" | {skip_label}" if n_skip > 0 else ""
    progress.progress(idx / total, text=f"Partie {idx}/{total} traitée{suffix}")

CADENCE_ICONS = {
    "Bullet": "🚀",
    "Blitz": "⚡",
    "Rapide": "🕒",
    "Classique": "⏳",
}

def format_cadence(cat: str) -> str:
    cat_str = str(cat).strip()
    low = cat_str.lower()
    for key, icon in CADENCE_ICONS.items():
        if key.lower()[:5] in low:
            return f"{icon} {cat_str}"
    return cat_str

def _sync_from_profil():
    st.session_state["sel_shap"] = st.session_state["sel_profil"]

def _sync_from_shap():
    st.session_state["sel_profil"] = st.session_state["sel_shap"]

def render_profile_metrics(row_sel: pd.Series):
    n_g = int(row_sel["n_games"])
    games_lbl = "1 partie" if n_g == 1 else f"{n_g} parties"
    st.subheader(f"{row_sel['player_name']}\u00A0 | \u00A0{row_sel['time_category']} ({games_lbl})")

    m1, m2, m3 = st.columns(3)
    m1.metric("Elo prédit", f"{int(row_sel['Elo prédit'])}")
    m2.metric("Précision moyenne", f"{row_sel['accuracy_pct_mean']:.1f} %")
    m3.metric("ACPL moyen", f"{row_sel['acpl_mean']:.1f}")

CHART_BG = "#1A1D24"
TEXT_COLOR = "#E0E0E0"
MUTED_COLOR = "#8B949E"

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

def style_dark_shap(fig):
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_color(MUTED_COLOR)

        ax.tick_params(colors=TEXT_COLOR)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)

        for txt in ax.texts:
            r, g, b, _ = plt.matplotlib.colors.to_rgba(txt.get_color())
 
            if max(r, g, b) < 0.65 and abs(r - b) < 0.15:
                txt.set_color(TEXT_COLOR)

        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            r, g, b, _ = plt.matplotlib.colors.to_rgba(lbl.get_color())
            if max(r, g, b) < 0.65:
                lbl.set_color(TEXT_COLOR if max(r, g, b) < 0.2 else "#9CA3AF")

def format_shap_value(fmt: str, val: float) -> str:
    if fmt == "bool":
        return "Oui" if val >= 0.5 else "Non"
    if fmt == "pts_pct":
        return f"{val * 100:.1f} pts"
    text = fmt.format(val)
    return text.replace("%", " %") if fmt.endswith("%}") else text

SHAP_CONFIG = {
    "accuracy_pct_mean":      ("Précision moyenne", "{:.1f} %"),
    "accuracy_pct_std":       ("Variabilité de la précision", "{:.1f} pts"),
    "acpl_mean":              ("ACPL moyen", "{:.1f}"),
    "acpl_median":            ("ACPL médian", "{:.1f}"),
    "acpl_std":               ("Variabilité ACPL", "{:.1f}"),
    "acpl_opening_mean":      ("ACPL en ouverture", "{:.1f}"),
    "acpl_opening_std":       ("Variabilité ACPL (ouverture)", "{:.1f}"),
    "acpl_middlegame_mean":   ("ACPL en milieu de jeu", "{:.1f}"),
    "acpl_endgame_mean":      ("ACPL en finale", "{:.1f}"),
    "avg_win_pct_loss_mean":  ("Perte moy. chances de gain / coup", "{:.1f} %"),
    "blunder_rate_mean":      ("Taux de gaffes", "{:.1%}"),
    "blunder_rate_std":       ("Variabilité taux de gaffes", "pts_pct"),
    "mistake_rate_mean":      ("Taux d'erreurs", "{:.1%}"),
    "inaccuracy_rate_mean":   ("Taux d'imprécisions", "{:.1%}"),
    "eval_volatility_mean":   ("Volatilité de la position", "{:.0f} cp"),
    "result_score_mean":      ("Score moyen (0-1)", "{:.2f}"),
    "mat_end_diff_mean":      ("Écart matériel final", "{:+.1f}"),
    "did_castle_mean":        ("Taux de roque", "{:.0%}"),
    "castle_ply_mean":        ("Demi-coup moyen du roque", "{:.1f}"),
    "total_plies_mean":       ("Longueur moy. (demi-coups)", "{:.1f}"),
    "total_plies_std":        ("Variabilité de la longueur", "{:.1f}"),
    "base_time_mean":         ("Temps initial", "{:.0f} s"),
    "increment_mean":         ("Incrément par coup", "{:.0f} s"),
    "avg_time_per_move_mean": ("Temps moyen par coup", "{:.1f} s"),
    "avg_time_per_move_std":  ("Variabilité temps par coup", "{:.1f} s"),
    "std_time_per_move_mean": ("Variabilité temps intra-partie", "{:.1f} s"),
    "opening_time_avg_mean":  ("Temps moyen en ouverture", "{:.1f} s"),
    "time_trouble_rate_mean": ("Coups joués en zeitnot", "{:.1%}"),
    "final_clock_ratio_mean": ("Temps restant en fin de partie", "{:.1%}"),
    "eco_diversity":          ("Diversité des ouvertures", "{:.0%}"),
    "top_eco_code":           ("Ouverture favorite (ECO)", "~{:.0f} Elo"),
    "term_rate_Abandon":      ("Fins par abandon", "{:.1%}"),
    "term_rate_Échec et mat": ("Fins par échec et mat", "{:.1%}"),
    "term_rate_Nulle":        ("Parties nulles", "{:.1%}"),
    "term_rate_Temps écoulé": ("Fins au temps", "{:.1%}"),
    "time_category_Bullet":   ("Cadence : Bullet", "bool"),
    "time_category_Blitz":    ("Cadence : Blitz", "bool"),
    "time_category_Rapide":   ("Cadence : Rapide", "bool"),
    "time_category_Classique":("Cadence : Classique", "bool"),
}


@st.cache_resource
def load_pipeline_and_explainer():
    pipeline = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(pipeline["model"])
    return pipeline, explainer

pipeline, shap_explainer = load_pipeline_and_explainer()
feature_cols = list(pipeline.feature_names_in_)

st.markdown(
    """
    <style>
    :root {
        --chess-green: #81B64C;
    }

    /* Masque les indications dans les champs texte */
    div[data-testid="InputInstructions"] {
        display: none !important;
    }


    /* Agrandit l'icône d'aide (?) du curseur Stockfish */
    section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg,
    section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
        width: 20px !important;
        height: 20px !important;
    }


    /* Supprime la barre glissante native (BaseWeb + React Aria) et la ligne fine grise */
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"],
    div[data-testid="stTabs"] .react-aria-SelectionIndicator,
    div[data-testid="stTabs"] [role="tablist"] > div:not([role="tab"]):not(:has([role="tab"])) {
        display: none !important;
    }


    /* Onglets style Chess.com (sans boutons pleins, barre verte 4 px) */
    div[data-testid="stTabs"] [role="tab"] {
        border: none !important;
        border-radius: 0 !important;
        background-color: transparent !important;
        padding: 8px 4px 10px 4px !important;
        border-bottom: 4px solid transparent !important;
        color: #A7A6A2 !important;
    }
    div[data-testid="stTabs"] [role="tab"] * {
        color: #A7A6A2 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stTabs"] [role="tab"]:hover,
    div[data-testid="stTabs"] [role="tab"]:hover * {
        color: #FFFFFF !important;
    }
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        border-bottom: 4px solid var(--chess-green) !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {
        color: #FFFFFF !important;
    }


    /* Zone de dépôt : pointillés longs */
    [data-testid="stFileUploaderDropzone"] {
        border: none !important;
        border-radius: 10px !important;
        background-image: url("data:image/svg+xml,%3csvg width='100%25' height='100%25' xmlns='http://www.w3.org/2000/svg'%3e%3crect width='100%25' height='100%25' fill='none' rx='10' ry='10' stroke='rgba(255,255,255,0.45)' stroke-width='3' stroke-dasharray='10%2c 7' stroke-linecap='round'/%3e%3c/svg%3e") !important;
    }


    /* Bouton principal "Prédire le classement Elo" : bleu plein quand actif */
    button[data-testid="stBaseButton-primary"]:not(:disabled),
    button[data-testid="baseButton-primary"]:not(:disabled) {
        background-color: #2E6F9E !important;
        border-color: #2E6F9E !important;
        color: #FFFFFF !important;
    }
    button[data-testid="stBaseButton-primary"]:not(:disabled):hover,
    button[data-testid="baseButton-primary"]:not(:disabled):hover {
        background-color: #24587D !important;
        border-color: #24587D !important;
    }


    /* Bouton "Tester avec un exemple" : contour bleu */
    div[data-testid="stExpander"] div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"],
    div[data-testid="stExpander"] div[data-testid="stHorizontalBlock"] button[data-testid="baseButton-secondary"] {
        border: 1.5px solid #3B82F6 !important;
        color: #60A5FA !important;
        background-color: rgba(59, 130, 246, 0.08) !important;
    }
    div[data-testid="stExpander"] div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:hover,
    div[data-testid="stExpander"] div[data-testid="stHorizontalBlock"] button[data-testid="baseButton-secondary"]:hover {
        background-color: rgba(59, 130, 246, 0.18) !important;
        border-color: #60A5FA !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEMO_PGN = """
[White "webbers42"]
[Black "Crescythe"]
[Result "1-0"]
[TimeControl "600+0"]
[ECO "C00"]

1. e4 { [%eval 0.36] [%clk 0:09:58] } e6 { [%eval 0.44] [%clk 0:09:55] } 2. Nc3 { [%eval 0.36] [%clk 0:09:57] } d5 { [%eval 0.43] [%clk 0:09:53] } 3. e5?! { Inaccuracy. d4 was best. [%eval -0.55] [%clk 0:09:54] } (3. d4 { [%clk 0:09:54] } Nf6 { [%clk 0:09:54] } 4. e5 { [%clk 0:09:54] } Nfd7 { [%clk 0:09:54] } 5. f4 { [%clk 0:09:54] } c5 { [%clk 0:09:54] } 6. Nf3 { [%clk 0:09:54] } Nc6 { [%clk 0:09:54] } 7. Be3 { [%clk 0:09:54] } Be7 { [%clk 0:09:54] } 8. Qd2 { [%clk 0:09:54] } a6 { [%clk 0:09:54] }) 3... c5 { [%eval -0.45] [%clk 0:09:48] } 4. f4 { [%eval -0.48] [%clk 0:09:52] } Qb6 { [%eval -0.44] [%clk 0:09:40] } 5. Bb5+ { [%eval -0.54] [%clk 0:09:48] } Bd7 { [%eval -0.25] [%clk 0:09:38] } 6. Bxd7+ { [%eval -0.24] [%clk 0:09:46] } Nxd7 { [%eval -0.29] [%clk 0:09:38] } 7. d3 { [%eval -0.2] [%clk 0:09:45] } d4 { [%eval 0.25] [%clk 0:09:35] } 8. Ne4 { [%eval 0.25] [%clk 0:09:44] } Ne7?? { Blunder. f5 was best. [%eval 7.36] [%clk 0:09:24] } (8... f5 { [%clk 0:09:24] } 9. exf6 { [%clk 0:09:24] } Ngxf6 { [%clk 0:09:24] } 10. Nxf6+ { [%clk 0:09:24] } Nxf6 { [%clk 0:09:24] } 11. Nf3 { [%clk 0:09:24] } Bd6 { [%clk 0:09:24] } 12. Qe2 { [%clk 0:09:24] } O-O { [%clk 0:09:24] } 13. Qxe6+ { [%clk 0:09:24] } Kh8 { [%clk 0:09:24] } 14. O-O { [%clk 0:09:24] }) 9. Nd6+ { [%eval 7.47] [%clk 0:09:40] } Kd8 { [%eval 7.23] [%clk 0:09:17] } 10. Nxf7+ { [%eval 7.54] [%clk 0:09:39] } Ke8 { [%eval 7.52] [%clk 0:09:11] } 11. Nxh8 { [%eval 7.42] [%clk 0:09:38] } Nf5 { [%eval 8.38] [%clk 0:09:05] } 12. Qh5+ { [%eval 8.15] [%clk 0:09:36] } g6 { [%eval 8.1] [%clk 0:09:02] } 13. Qxh7 { [%eval 8.08] [%clk 0:09:35] } Rc8 { [%eval 9.26] [%clk 0:08:41] } 14. Qxg6+ { [%eval 9.04] [%clk 0:09:32] } Kd8 { [%eval 9.07] [%clk 0:08:38] } 15. Nf7+ { [%eval 8.78] [%clk 0:09:29] } Kc7 { [%eval 8.75] [%clk 0:08:35] } 16. Nd6 { [%eval 8.36] [%clk 0:09:28] } Bxd6 { [%eval 8.35] [%clk 0:08:23] } 17. exd6+ { [%eval 8.16] [%clk 0:09:27] } Qxd6 { [%eval 8.06] [%clk 0:08:22] } 18. g4 { [%eval 6.47] [%clk 0:09:22] } Qd5 { [%eval 6.5] [%clk 0:08:09] } 19. gxf5 { [%eval 6.26] [%clk 0:09:08] } Qxh1 { [%eval 6.99] [%clk 0:08:06] } 20. fxe6 { [%eval 5.15] [%clk 0:09:05] } Nf8?! { Inaccuracy. Nf6 was best. [%eval 8.37] [%clk 0:07:47] } (20... Nf6 { [%clk 0:07:47] } 21. Be3 { [%clk 0:07:47] } Rg8 { [%clk 0:07:47] } 22. Qf7+ { [%clk 0:07:47] } Kc6 { [%clk 0:07:47] } 23. O-O-O { [%clk 0:07:47] } dxe3 { [%clk 0:07:47] } 24. Ne2 { [%clk 0:07:47] } Qg2 { [%clk 0:07:47] } 25. Qxf6 { [%clk 0:07:47] } Qxe2 { [%clk 0:07:47] } 26. e7+ { [%clk 0:07:47] }) 21. Qf7+ { [%eval 8.15] [%clk 0:09:02] } Kb8 { [%eval 8.78] [%clk 0:07:43] } 22. Kf1 { [%eval 8.51] [%clk 0:08:58] } Qxh2 { [%eval 9.88] [%clk 0:07:29] } 23. e7 { [%eval 9.78] [%clk 0:08:55] } Nd7 { [%eval 9.75] [%clk 0:06:48] } 24. e8=Q { [%eval 9.61] [%clk 0:08:49] } Rxe8 { [%eval 9.51] [%clk 0:06:40] } 25. Qxe8+ { [%eval 9.42] [%clk 0:08:47] } Kc7 { [%eval 9.46] [%clk 0:06:38] } 26. c3 { [%eval 9.3] [%clk 0:08:40] } Qh7 { [%eval 9.28] [%clk 0:06:20] } 27. cxd4 { [%eval 9.1] [%clk 0:08:35] } cxd4 { [%eval 9.41] [%clk 0:06:12] } 28. Ne2 { [%eval 8.7] [%clk 0:08:31] } Qxd3 { [%eval 8.8] [%clk 0:06:10] } 29. f5 { [%eval 8.88] [%clk 0:08:23] } Qxf5+ { [%eval 8.92] [%clk 0:06:06] } 30. Ke1 { [%eval 8.72] [%clk 0:08:21] } Qd5 { [%eval 9.47] [%clk 0:05:56] } 31. Bf4+ { [%eval 8.96] [%clk 0:08:17] } Kc6? { Checkmate is now unavoidable. Kb6 was best. [%eval #11] [%clk 0:05:51] } (31... Kb6 { [%clk 0:05:51] } 32. Qg6+ { [%clk 0:05:51] } Qc6 { [%clk 0:05:51] } 33. Qxc6+ { [%clk 0:05:51] } Kxc6 { [%clk 0:05:51] } 34. Rd1 { [%clk 0:05:51] } d3 { [%clk 0:05:51] } 35. Rxd3 { [%clk 0:05:51] } Nc5 { [%clk 0:05:51] } 36. Rc3 { [%clk 0:05:51] } Kd5 { [%clk 0:05:51] } 37. Kd1 { [%clk 0:05:51] }) 32. Qg6+ { [%eval #10] [%clk 0:08:07] } Kc5 { [%eval #10] [%clk 0:05:47] } 33. Qg5? { Lost forced checkmate sequence. b4+ was best. [%eval 8.62] [%clk 0:08:04] } (33. b4+ { [%clk 0:08:04] } Kxb4 { [%clk 0:08:04] } 34. Rb1+ { [%clk 0:08:04] } Kc5 { [%clk 0:08:04] } 35. Qc2+ { [%clk 0:08:04] } Qc4 { [%clk 0:08:04] } 36. Qf5+ { [%clk 0:08:04] } Ne5 { [%clk 0:08:04] } 37. Qxe5+ { [%clk 0:08:04] } Qd5 { [%clk 0:08:04] } 38. Rc1+ { [%clk 0:08:04] } Kb6 { [%clk 0:08:04] }) 33... Qxg5 { [%eval 8.35] [%clk 0:05:41] } 34. Bxg5 { [%eval 7.94] [%clk 0:08:03] } Ne5 { [%eval 8] [%clk 0:05:39] } 35. Nxd4 { [%eval 7.16] [%clk 0:07:59] } Kxd4 { [%eval 7.05] [%clk 0:05:38] } 36. Rd1+ { [%eval 6.96] [%clk 0:07:58] } Kc4 { [%eval 7.41] [%clk 0:05:36] } 37. Rd8 { [%eval 5.97] [%clk 0:07:57] } Nf3+ { [%eval 5.95] [%clk 0:05:35] } 38. Kd1 { [%eval 5.81] [%clk 0:07:55] } Nxg5 { [%eval 5.75] [%clk 0:05:34] } 39. Rd7 { [%eval 5.72] [%clk 0:07:53] } a5 { [%eval 6.38] [%clk 0:05:28] } 40. Rxb7 { [%eval 6.17] [%clk 0:07:52] } a4 { [%eval 6.54] [%clk 0:05:26] } 41. a3 { [%eval 6.29] [%clk 0:07:49] } Ne4 { [%eval 6.39] [%clk 0:05:22] } 42. Rb4+ { [%eval 6.09] [%clk 0:07:47] } Kc5?! { Inaccuracy. Kd3 was best. [%eval 77.12] [%clk 0:05:21] } (42... Kd3 { [%clk 0:05:21] } 43. Rxa4 { [%clk 0:05:21] } Nd6 { [%clk 0:05:21] } 44. Ra5 { [%clk 0:05:21] } Nc4 { [%clk 0:05:21] } 45. Rb5 { [%clk 0:05:21] } Ne3+ { [%clk 0:05:21] } 46. Kc1 { [%clk 0:05:21] } Kc4 { [%clk 0:05:21] } 47. Rb7 { [%clk 0:05:21] } Nd5 { [%clk 0:05:21] } 48. b3+ { [%clk 0:05:21] }) 43. Rxe4 { [%eval #13] [%clk 0:07:46] } Kb5 { [%eval #13] [%clk 0:05:18] } 44. Rb4+ { [%eval #12] [%clk 0:07:45] } Ka5 { [%eval #7] [%clk 0:05:17] } 45. Kc2 { [%eval #6] [%clk 0:07:43] } Ka6 { [%eval #6] [%clk 0:05:13] } 46. Rxa4+ { [%eval #11] [%clk 0:07:42] } Kb5 { [%eval #11] [%clk 0:05:12] } 47. Rb4+ { [%eval 12.95] [%clk 0:07:40] } Ka5?! { Checkmate is now unavoidable. Kc6 was best. [%eval #6] [%clk 0:05:10] } (47... Kc6 { [%clk 0:05:10] } 48. Kb3 { [%clk 0:05:10] } Kd5 { [%clk 0:05:10] } 49. a4 { [%clk 0:05:10] } Kd6 { [%clk 0:05:10] } 50. Kc4 { [%clk 0:05:10] } Ke5 { [%clk 0:05:10] } 51. a5 { [%clk 0:05:10] } Ke4 { [%clk 0:05:10] } 52. a6 { [%clk 0:05:10] } Ke3 { [%clk 0:05:10] } 53. a7 { [%clk 0:05:10] }) 48. Kc3 { [%eval #6] [%clk 0:07:39] } Ka6 { [%eval #6] [%clk 0:05:08] } 49. Kc4 { [%eval #5] [%clk 0:07:38] } Ka5 { [%eval #5] [%clk 0:05:06] } 50. Kc5 { [%eval #4] [%clk 0:07:37] } Ka6 { [%eval #4] [%clk 0:05:05] } 51. b3 { [%eval #3] [%clk 0:07:35] } Ka5 { [%eval #1] [%clk 0:05:03] } 52. Ra4# { [%clk 0:07:34] } 1-0

[White "Crescythe"]
[Black "lokoyar76"]
[Result "0-1"]
[TimeControl "180+2"]
[ECO "D70"]

1. d4 { [%eval 0.21] [%clk 0:03:00] } Nf6 { [%eval 0.26] [%clk 0:03:00] } 2. c4 { [%eval 0.14] [%clk 0:03:00] } g6 { [%eval 0.23] [%clk 0:03:00] } 3. Nf3 { [%eval 0.29] [%clk 0:03:01] } d5 { [%eval 0.64] [%clk 0:03:00] } 4. Bf4?! { Inaccuracy. cxd5 was best. [%eval 0.07] [%clk 0:02:58] } (4. cxd5 { [%clk 0:02:58] } Bg7 { [%clk 0:02:58] } 5. Qa4+ { [%clk 0:02:58] } c6 { [%clk 0:02:58] } 6. dxc6 { [%clk 0:02:58] } Nxc6 { [%clk 0:02:58] } 7. Nc3 { [%clk 0:02:58] } Bf5 { [%clk 0:02:58] } 8. e3 { [%clk 0:02:58] } O-O { [%clk 0:02:58] } 9. Be2 { [%clk 0:02:58] } a6 { [%clk 0:02:58] }) 4... a6?! { Inaccuracy. Bg7 was best. [%eval 0.66] [%clk 0:02:58] } (4... Bg7 { [%clk 0:02:58] } 5. Nc3 { [%clk 0:02:58] } O-O { [%clk 0:02:58] } 6. Rc1 { [%clk 0:02:58] } dxc4 { [%clk 0:02:58] } 7. e3 { [%clk 0:02:58] } Be6 { [%clk 0:02:58] } 8. Ng5 { [%clk 0:02:58] } Bd5 { [%clk 0:02:58] } 9. e4 { [%clk 0:02:58] } h6 { [%clk 0:02:58] } 10. exd5 { [%clk 0:02:58] }) 5. e3 { [%eval 0.66] [%clk 0:02:58] } Bg7 { [%eval 0.63] [%clk 0:02:56] } 6. Nc3 { [%eval 0.64] [%clk 0:02:59] } O-O { [%eval 0.79] [%clk 0:02:54] } 7. Bd3?! { Inaccuracy. cxd5 was best. [%eval 0.14] [%clk 0:02:54] } (7. cxd5 { [%clk 0:02:54] } Nxd5 { [%clk 0:02:54] } 8. Nxd5 { [%clk 0:02:54] } Qxd5 { [%clk 0:02:54] } 9. Bxc7 { [%clk 0:02:54] } Bf5 { [%clk 0:02:54] } 10. Be2 { [%clk 0:02:54] } Rc8 { [%clk 0:02:54] } 11. Bg3 { [%clk 0:02:54] } Qa5+ { [%clk 0:02:54] } 12. Qd2 { [%clk 0:02:54] } Qd8 { [%clk 0:02:54] }) 7... Be6 { [%eval 0.48] [%clk 0:02:54] } 8. O-O? { Mistake. Qb3 was best. [%eval -0.74] [%clk 0:02:51] } (8. Qb3 { [%clk 0:02:51] } Nc6 { [%clk 0:02:51] } 9. Qxb7 { [%clk 0:02:51] } Qe8 { [%clk 0:02:51] } 10. c5 { [%clk 0:02:51] } Nh5 { [%clk 0:02:51] } 11. Bg3 { [%clk 0:02:51] } Nxg3 { [%clk 0:02:51] } 12. hxg3 { [%clk 0:02:51] } Qd7 { [%clk 0:02:51] } 13. Qb3 { [%clk 0:02:51] } Rab8 { [%clk 0:02:51] }) 8... dxc4 { [%eval -0.59] [%clk 0:02:54] } 9. Be2 { [%eval -0.57] [%clk 0:02:46] } b5 { [%eval -0.59] [%clk 0:02:51] } 10. Re1?! { Inaccuracy. Ng5 was best. [%eval -1.16] [%clk 0:02:24] } (10. Ng5 { [%clk 0:02:24] } Bd5 { [%clk 0:02:24] } 11. b3 { [%clk 0:02:24] } cxb3 { [%clk 0:02:24] } 12. axb3 { [%clk 0:02:24] } Nbd7 { [%clk 0:02:24] } 13. e4 { [%clk 0:02:24] } Bb7 { [%clk 0:02:24] } 14. e5 { [%clk 0:02:24] } Nd5 { [%clk 0:02:24] } 15. Nxd5 { [%clk 0:02:24] } Bxd5 { [%clk 0:02:24] }) 10... b4? { Mistake. c5 was best. [%eval 0.35] [%clk 0:02:49] } (10... c5 { [%clk 0:02:49] } 11. dxc5 { [%clk 0:02:49] } Nd5 { [%clk 0:02:49] } 12. Be5 { [%clk 0:02:49] } Bxe5 { [%clk 0:02:49] } 13. Nxe5 { [%clk 0:02:49] } Nxc3 { [%clk 0:02:49] } 14. bxc3 { [%clk 0:02:49] } Qc8 { [%clk 0:02:49] } 15. a4 { [%clk 0:02:49] } Rd8 { [%clk 0:02:49] } 16. Qc2 { [%clk 0:02:49] }) 11. Na4 { [%eval 0.42] [%clk 0:02:19] } Nbd7 { [%eval 0.28] [%clk 0:02:45] } 12. Rc1 { [%eval 0.43] [%clk 0:02:07] } Nb6?! { Inaccuracy. Nd5 was best. [%eval 1.07] [%clk 0:02:40] } (12... Nd5 { [%clk 0:02:40] } 13. Bxc4 { [%clk 0:02:40] } Nxf4 { [%clk 0:02:40] } 14. exf4 { [%clk 0:02:40] } Bg4 { [%clk 0:02:40] } 15. Bd5 { [%clk 0:02:40] } Rb8 { [%clk 0:02:40] } 16. h3 { [%clk 0:02:40] } Bxf3 { [%clk 0:02:40] } 17. Bxf3 { [%clk 0:02:40] } a5 { [%clk 0:02:40] } 18. Re2 { [%clk 0:02:40] }) 13. Nxb6?! { Inaccuracy. Nc5 was best. [%eval 0.41] [%clk 0:02:04] } (13. Nc5 { [%clk 0:02:04] } Bd5 { [%clk 0:02:04] } 14. Ne5 { [%clk 0:02:04] } a5 { [%clk 0:02:04] } 15. Nxc4 { [%clk 0:02:04] } Nfd7 { [%clk 0:02:04] } 16. Nxd7 { [%clk 0:02:04] } Nxd7 { [%clk 0:02:04] } 17. Bf3 { [%clk 0:02:04] } c6 { [%clk 0:02:04] } 18. Qe2 { [%clk 0:02:04] } Bxf3 { [%clk 0:02:04] }) 13... cxb6 { [%eval 0.46] [%clk 0:02:41] } 14. Bxc4 { [%eval 0.44] [%clk 0:02:04] } Bxc4 { [%eval 0.49] [%clk 0:02:42] } 15. Rxc4 { [%eval 0.52] [%clk 0:02:05] } Qd5 { [%eval 0.55] [%clk 0:02:43] } 16. Rxb4 { [%eval 0.51] [%clk 0:02:03] } a5?! { Inaccuracy. Qxa2 was best. [%eval 1.55] [%clk 0:02:44] } (16... Qxa2 { [%clk 0:02:44] } 17. e4 { [%clk 0:02:44] } Nd7 { [%clk 0:02:44] } 18. h4 { [%clk 0:02:44] } a5 { [%clk 0:02:44] } 19. Rb3 { [%clk 0:02:44] } Rfc8 { [%clk 0:02:44] } 20. e5 { [%clk 0:02:44] } e6 { [%clk 0:02:44] } 21. h5 { [%clk 0:02:44] } a4 { [%clk 0:02:44] } 22. Ra3 { [%clk 0:02:44] }) 17. Rxb6 { [%eval 1.47] [%clk 0:02:03] } Qxa2 { [%eval 1.59] [%clk 0:02:45] } 18. Rb7 { [%eval 1.43] [%clk 0:01:49] } Rab8?? { Blunder. e6 was best. [%eval 8.04] [%clk 0:02:41] } (18... e6 { [%clk 0:02:41] } 19. Qe2 { [%clk 0:02:41] } Qd5 { [%clk 0:02:41] } 20. Rb5 { [%clk 0:02:41] } Qc6 { [%clk 0:02:41] } 21. Rc5 { [%clk 0:02:41] } Qa6 { [%clk 0:02:41] } 22. Qxa6 { [%clk 0:02:41] } Rxa6 { [%clk 0:02:41] } 23. Rec1 { [%clk 0:02:41] } Nd5 { [%clk 0:02:41] } 24. Bg3 { [%clk 0:02:41] }) 19. Rxe7?? { Blunder. Bxb8 was best. [%eval 0] [%clk 0:01:46] } (19. Bxb8 { [%clk 0:01:46] } Qd5 { [%clk 0:01:46] } 20. Qb3 { [%clk 0:01:46] } Qxb3 { [%clk 0:01:46] } 21. Rxb3 { [%clk 0:01:46] } Ne4 { [%clk 0:01:46] } 22. Bg3 { [%clk 0:01:46] } e6 { [%clk 0:01:46] } 23. Ra3 { [%clk 0:01:46] } Rc8 { [%clk 0:01:46] } 24. Rxa5 { [%clk 0:01:46] } Bf8 { [%clk 0:01:46] }) 19... Rxb2 { [%eval 0] [%clk 0:02:37] } 20. Bg3 { [%eval 0] [%clk 0:01:38] } Nh5 { [%eval 0.1] [%clk 0:02:35] } 21. Ng5?? { Blunder. Rf1 was best. [%eval -7.11] [%clk 0:01:15] } (21. Rf1 { [%clk 0:01:15] } Nxg3 { [%clk 0:01:15] } 22. hxg3 { [%clk 0:01:15] } Rfb8 { [%clk 0:01:15] } 23. Qd3 { [%clk 0:01:15] } Bf8 { [%clk 0:01:15] } 24. Ra7 { [%clk 0:01:15] } Rb1 { [%clk 0:01:15] } 25. Rxb1 { [%clk 0:01:15] } Rxb1+ { [%clk 0:01:15] } 26. Kh2 { [%clk 0:01:15] } Qa1 { [%clk 0:01:15] }) 21... Nxg3 { [%eval -7.04] [%clk 0:02:32] } 22. hxg3 { [%eval -7.26] [%clk 0:01:16] } Rxf2 { [%eval -7.36] [%clk 0:02:32] } 23. Nh3 { [%eval -7.76] [%clk 0:00:40] } Rxg2+ { [%eval -7.05] [%clk 0:02:30] } 24. Kh1? { Checkmate is now unavoidable. Kf1 was best. [%eval #-2] [%clk 0:00:40] } (24. Kf1 { [%clk 0:00:40] } Rxg3 { [%clk 0:00:40] } 25. Nf2 { [%clk 0:00:40] } Qd5 { [%clk 0:00:40] } 26. Re4 { [%clk 0:00:40] } f5 { [%clk 0:00:40] } 27. Rh4 { [%clk 0:00:40] } h5 { [%clk 0:00:40] } 28. Rh2 { [%clk 0:00:40] } f4 { [%clk 0:00:40] } 29. e4 { [%clk 0:00:40] } Qg5 { [%clk 0:00:40] }) 24... Rh2+ { [%eval #-1] [%clk 0:02:29] } 25. Kg1 { [%eval #-1] [%clk 0:00:41] } Qg2# { [%clk 0:02:29] } 0-1

[White "Crescythe"]
[Black "sakr2211"]
[Result "1-0"]
[TimeControl "600+0"]
[ECO "D20"]

1. d4 { [%eval 0.26] [%clk 0:09:58] } d5 { [%eval 0.27] [%clk 0:09:59] } 2. c4 { [%eval 0.28] [%clk 0:09:57] } dxc4 { [%eval 0.39] [%clk 0:09:58] } 3. b3?? { Blunder. e4 was best. [%eval -1.66] [%clk 0:09:54] } (3. e4 { [%clk 0:09:54] } e5 { [%clk 0:09:54] } 4. Nf3 { [%clk 0:09:54] } exd4 { [%clk 0:09:54] } 5. Bxc4 { [%clk 0:09:54] } Bb4+ { [%clk 0:09:54] } 6. Nbd2 { [%clk 0:09:54] } Nc6 { [%clk 0:09:54] } 7. O-O { [%clk 0:09:54] } Nf6 { [%clk 0:09:54] } 8. e5 { [%clk 0:09:54] } Nd5 { [%clk 0:09:54] }) 3... cxb3 { [%eval -1.46] [%clk 0:09:56] } 4. axb3 { [%eval -1.34] [%clk 0:09:47] } Bd7?! { Inaccuracy. Nf6 was best. [%eval -0.39] [%clk 0:09:54] } (4... Nf6 { [%clk 0:09:54] } 5. e3 { [%clk 0:09:54] } e5 { [%clk 0:09:54] } 6. Nf3 { [%clk 0:09:54] } exd4 { [%clk 0:09:54] } 7. Qxd4 { [%clk 0:09:54] } Qxd4 { [%clk 0:09:54] } 8. Nxd4 { [%clk 0:09:54] } Bd7 { [%clk 0:09:54] } 9. Nb5 { [%clk 0:09:54] } Bb4+ { [%clk 0:09:54] } 10. Bd2 { [%clk 0:09:54] }) 5. Nf3 { [%eval -0.5] [%clk 0:09:46] } g6 { [%eval -0.14] [%clk 0:09:52] } 6. Bf4 { [%eval -0.64] [%clk 0:09:43] } Bg7 { [%eval -0.29] [%clk 0:09:51] } 7. e3 { [%eval -0.38] [%clk 0:09:41] } Nf6 { [%eval -0.45] [%clk 0:09:49] } 8. Nc3 { [%eval -0.8] [%clk 0:09:36] } O-O { [%eval -0.41] [%clk 0:09:47] } 9. Bc4 { [%eval -0.62] [%clk 0:09:29] } Nc6 { [%eval -0.37] [%clk 0:09:44] } 10. d5? { Mistake. O-O was best. [%eval -1.76] [%clk 0:09:18] } (10. O-O { [%clk 0:09:18] } Nb4 { [%clk 0:09:18] } 11. h3 { [%clk 0:09:18] } Bf5 { [%clk 0:09:18] } 12. g4 { [%clk 0:09:18] } Bd7 { [%clk 0:09:18] } 13. e4 { [%clk 0:09:18] } c6 { [%clk 0:09:18] } 14. Re1 { [%clk 0:09:18] } b5 { [%clk 0:09:18] } 15. Bf1 { [%clk 0:09:18] } a5 { [%clk 0:09:18] }) 10... Nb4 { [%eval -1.57] [%clk 0:09:21] } 11. Rc1 { [%eval -1.84] [%clk 0:09:05] } Bf5 { [%eval -1.31] [%clk 0:09:13] } 12. O-O { [%eval -1.37] [%clk 0:08:50] } c6 { [%eval -0.91] [%clk 0:08:53] } 13. d6 { [%eval -0.81] [%clk 0:08:40] } exd6 { [%eval -0.51] [%clk 0:08:43] } 14. Bxd6 { [%eval -0.34] [%clk 0:08:36] } Re8?? { Blunder. Bc2 was best. [%eval 4.27] [%clk 0:08:26] } (14... Bc2 { [%clk 0:08:26] } 15. Qd2 { [%clk 0:08:26] } a5 { [%clk 0:08:26] } 16. Bxf8 { [%clk 0:08:26] } Qxd2 { [%clk 0:08:26] } 17. Nxd2 { [%clk 0:08:26] } Bxf8 { [%clk 0:08:26] } 18. Na2 { [%clk 0:08:26] } Nxa2 { [%clk 0:08:26] } 19. Rxc2 { [%clk 0:08:26] } Nb4 { [%clk 0:08:26] } 20. Rcc1 { [%clk 0:08:26] }) 15. Ng5?? { Blunder. Bxb4 was best. [%eval -3.39] [%clk 0:08:17] } (15. Bxb4 { [%clk 0:08:17] } a5 { [%clk 0:08:17] } 16. Qxd8 { [%clk 0:08:17] } Rexd8 { [%clk 0:08:17] } 17. Be7 { [%clk 0:08:17] } Re8 { [%clk 0:08:17] } 18. Bd6 { [%clk 0:08:17] } b5 { [%clk 0:08:17] } 19. Be2 { [%clk 0:08:17] } Nd7 { [%clk 0:08:17] } 20. h4 { [%clk 0:08:17] } b4 { [%clk 0:08:17] }) 15... Ne4?? { Blunder. Nbd5 was best. [%eval 7.37] [%clk 0:07:52] } (15... Nbd5 { [%clk 0:07:52] } 16. e4 { [%clk 0:07:52] } Nxe4 { [%clk 0:07:52] } 17. Ncxe4 { [%clk 0:07:52] } Bxe4 { [%clk 0:07:52] } 18. Nxe4 { [%clk 0:07:52] } Rxe4 { [%clk 0:07:52] } 19. Qf3 { [%clk 0:07:52] } Re6 { [%clk 0:07:52] } 20. Bxd5 { [%clk 0:07:52] } cxd5 { [%clk 0:07:52] }) 16. Bxf7+ { [%eval 7.02] [%clk 0:08:04] } Kh8 { [%eval 6.77] [%clk 0:07:48] } 17. Bxe8? { Mistake. Ngxe4 was best. [%eval 3.83] [%clk 0:08:03] } (17. Ngxe4 { [%clk 0:08:03] } Re7 { [%clk 0:08:03] } 18. Bxe7 { [%clk 0:08:03] } Qxe7 { [%clk 0:08:03] } 19. Qd6 { [%clk 0:08:03] } Qxd6 { [%clk 0:08:03] } 20. Nxd6 { [%clk 0:08:03] } Bd3 { [%clk 0:08:03] } 21. Rfd1 { [%clk 0:08:03] } Bc2 { [%clk 0:08:03] } 22. Rxc2 { [%clk 0:08:03] } Nxc2 { [%clk 0:08:03] }) 17... Qxe8? { Mistake. Qxg5 was best. [%eval 7.81] [%clk 0:07:39] } (17... Qxg5 { [%clk 0:07:39] } 18. Bxb4 { [%clk 0:07:39] } Rd8 { [%clk 0:07:39] } 19. f4 { [%clk 0:07:39] } Qh4 { [%clk 0:07:39] } 20. Qe1 { [%clk 0:07:39] } Qxe1 { [%clk 0:07:39] } 21. Rfxe1 { [%clk 0:07:39] } Rxe8 { [%clk 0:07:39] } 22. Nxe4 { [%clk 0:07:39] } Bxe4 { [%clk 0:07:39] } 23. Bc3 { [%clk 0:07:39] }) 18. Bxb4?! { Inaccuracy. Ncxe4 was best. [%eval 4.66] [%clk 0:07:54] } (18. Ncxe4 { [%clk 0:07:54] } Rd8 { [%clk 0:07:54] } 19. Qf3 { [%clk 0:07:54] } Nd5 { [%clk 0:07:54] } 20. Bc5 { [%clk 0:07:54] } h6 { [%clk 0:07:54] } 21. g4 { [%clk 0:07:54] } Bxe4 { [%clk 0:07:54] } 22. Nxe4 { [%clk 0:07:54] } Kh7 { [%clk 0:07:54] }) 18... Nxg5 { [%eval 4.4] [%clk 0:07:34] } 19. Qe2 { [%eval 3.66] [%clk 0:07:11] } a5 { [%eval 3.85] [%clk 0:07:10] } 20. Bc5 { [%eval 3.81] [%clk 0:07:00] } Qe5?! { Inaccuracy. b5 was best. [%eval 5.41] [%clk 0:06:56] } (20... b5 { [%clk 0:06:56] } 21. Bd4 { [%clk 0:06:56] } Bxd4 { [%clk 0:06:56] } 22. exd4 { [%clk 0:06:56] } Qxe2 { [%clk 0:06:56] } 23. Nxe2 { [%clk 0:06:56] } Be6 { [%clk 0:06:56] } 24. h4 { [%clk 0:06:56] } Nf7 { [%clk 0:06:56] } 25. Rxc6 { [%clk 0:06:56] } Bxb3 { [%clk 0:06:56] } 26. Ra1 { [%clk 0:06:56] }) 21. Bd4 { [%eval 5.36] [%clk 0:06:51] } Qe7 { [%eval 5.79] [%clk 0:06:40] } 22. Qc4?! { Inaccuracy. Bxg7+ was best. [%eval 4.42] [%clk 0:06:30] } (22. Bxg7+ { [%clk 0:06:30] } Kxg7 { [%clk 0:06:30] } 23. e4 { [%clk 0:06:30] } Bd7 { [%clk 0:06:30] } 24. f4 { [%clk 0:06:30] } Ne6 { [%clk 0:06:30] } 25. Rcd1 { [%clk 0:06:30] } Nc5 { [%clk 0:06:30] } 26. Na4 { [%clk 0:06:30] } Be6 { [%clk 0:06:30] } 27. Nxc5 { [%clk 0:06:30] } Qxc5+ { [%clk 0:06:30] }) 22... Bxd4 { [%eval 4.78] [%clk 0:06:35] } 23. Qxd4+ { [%eval 4.76] [%clk 0:06:27] } Kg8 { [%eval 4.75] [%clk 0:06:32] } 24. Rcd1? { Mistake. e4 was best. [%eval 2.57] [%clk 0:06:14] } (24. e4 { [%clk 0:06:14] } Be6 { [%clk 0:06:14] } 25. f4 { [%clk 0:06:14] } Nf7 { [%clk 0:06:14] } 26. Na4 { [%clk 0:06:14] } Bxb3 { [%clk 0:06:14] } 27. Nc5 { [%clk 0:06:14] } a4 { [%clk 0:06:14] } 28. Nxb3 { [%clk 0:06:14] } axb3 { [%clk 0:06:14] } 29. e5 { [%clk 0:06:14] } Qe6 { [%clk 0:06:14] }) 24... Rd8?? { Blunder. Ne6 was best. [%eval 9.04] [%clk 0:06:24] } (24... Ne6 { [%clk 0:06:24] } 25. Qe5 { [%clk 0:06:24] } Qc5 { [%clk 0:06:24] } 26. f4 { [%clk 0:06:24] } Qxe5 { [%clk 0:06:24] } 27. fxe5 { [%clk 0:06:24] } Nc5 { [%clk 0:06:24] } 28. e4 { [%clk 0:06:24] } Be6 { [%clk 0:06:24] } 29. Na4 { [%clk 0:06:24] } Nxb3 { [%clk 0:06:24] } 30. Rd6 { [%clk 0:06:24] }) 25. Qxd8+ { [%eval 9.04] [%clk 0:06:08] } Qxd8 { [%eval 8.9] [%clk 0:06:16] } 26. Rxd8+ { [%eval 8.65] [%clk 0:06:07] } Kg7 { [%eval 8.65] [%clk 0:06:15] } 27. Rfd1 { [%eval 8.47] [%clk 0:05:57] } Bc2 { [%eval 9.22] [%clk 0:05:44] } 28. R1d7+ { [%eval 9.17] [%clk 0:05:47] } Kh6 { [%eval 9.69] [%clk 0:05:07] } 29. Rxb7 { [%eval 8.87] [%clk 0:05:37] } Bxb3 { [%eval 9.46] [%clk 0:04:57] } 30. Rh8 { [%eval 8.72] [%clk 0:05:27] } a4 { [%eval 8.88] [%clk 0:04:54] } 31. Rhxh7+ { [%eval 7.57] [%clk 0:05:26] } Nxh7 { [%eval 6.99] [%clk 0:04:53] } 32. Nxa4?? { Blunder. Ra7 was best. [%eval 3.32] [%clk 0:05:19] } (32. Ra7 { [%clk 0:05:19] } Nf6 { [%clk 0:05:19] } 33. Nxa4 { [%clk 0:05:19] } Bc4 { [%clk 0:05:19] } 34. f3 { [%clk 0:05:19] } g5 { [%clk 0:05:19] } 35. Rc7 { [%clk 0:05:19] } Bb5 { [%clk 0:05:19] } 36. Nc3 { [%clk 0:05:19] } g4 { [%clk 0:05:19] } 37. Nxb5 { [%clk 0:05:19] } cxb5 { [%clk 0:05:19] }) 32... Bxa4 { [%eval 2.95] [%clk 0:04:52] } 33. f4?! { Inaccuracy. h4 was best. [%eval 1.76] [%clk 0:05:09] } (33. h4 { [%clk 0:05:09] } g5 { [%clk 0:05:09] } 34. hxg5+ { [%clk 0:05:09] } Nxg5 { [%clk 0:05:09] } 35. Rb4 { [%clk 0:05:09] } Bb5 { [%clk 0:05:09] } 36. f4 { [%clk 0:05:09] } Ne6 { [%clk 0:05:09] } 37. Kf2 { [%clk 0:05:09] } Nc7 { [%clk 0:05:09] } 38. g4 { [%clk 0:05:09] } Nd5 { [%clk 0:05:09] }) 33... c5?? { Blunder. Nf6 was best. [%eval 3.88] [%clk 0:04:27] } (33... Nf6 { [%clk 0:04:27] } 34. Rf7 { [%clk 0:04:27] } Ne4 { [%clk 0:04:27] } 35. Re7 { [%clk 0:04:27] } Nf6 { [%clk 0:04:27] } 36. Kf2 { [%clk 0:04:27] } Nd5 { [%clk 0:04:27] } 37. Ra7 { [%clk 0:04:27] } Bb3 { [%clk 0:04:27] } 38. Ra3 { [%clk 0:04:27] } Bc2 { [%clk 0:04:27] } 39. g4 { [%clk 0:04:27] }) 34. Rc7 { [%eval 3.62] [%clk 0:05:01] } Nf6 { [%eval 4.01] [%clk 0:03:56] } 35. Rxc5 { [%eval 3.53] [%clk 0:04:57] } Nd7?! { Inaccuracy. Bd7 was best. [%eval 4.44] [%clk 0:03:53] } (35... Bd7 { [%clk 0:03:53] } 36. Rc4 { [%clk 0:03:53] } g5 { [%clk 0:03:53] } 37. Rd4 { [%clk 0:03:53] } Kg6 { [%clk 0:03:53] } 38. e4 { [%clk 0:03:53] } Bb5 { [%clk 0:03:53] } 39. f5+ { [%clk 0:03:53] } Kh5 { [%clk 0:03:53] } 40. e5 { [%clk 0:03:53] } Nd7 { [%clk 0:03:53] } 41. Rb4 { [%clk 0:03:53] }) 36. Ra5 { [%eval 4.44] [%clk 0:04:50] } Bc2 { [%eval 4.76] [%clk 0:03:49] } 37. Ra7 { [%eval 4.46] [%clk 0:04:44] } Nb6?! { Inaccuracy. Nf6 was best. [%eval 5.68] [%clk 0:03:45] } (37... Nf6 { [%clk 0:03:45] } 38. h3 { [%clk 0:03:45] } Ne4 { [%clk 0:03:45] } 39. g4 { [%clk 0:03:45] } g5 { [%clk 0:03:45] } 40. Ra5 { [%clk 0:03:45] } Kg6 { [%clk 0:03:45] } 41. Re5 { [%clk 0:03:45] } Bd3 { [%clk 0:03:45] } 42. Kg2 { [%clk 0:03:45] } Bc4 { [%clk 0:03:45] }) 38. Re7? { Mistake. g4 was best. [%eval 3.05] [%clk 0:04:36] } (38. g4 { [%clk 0:04:36] } Nc4 { [%clk 0:04:36] } 39. Kf2 { [%clk 0:04:36] } g5 { [%clk 0:04:36] } 40. Rc7 { [%clk 0:04:36] } Bb3 { [%clk 0:04:36] } 41. Rd7 { [%clk 0:04:36] } Kg6 { [%clk 0:04:36] } 42. Rd3 { [%clk 0:04:36] } Ba2 { [%clk 0:04:36] } 43. Rd5 { [%clk 0:04:36] } Kf6 { [%clk 0:04:36] }) 38... Nd5 { [%eval 2.86] [%clk 0:03:43] } 39. Re5 { [%eval 2.84] [%clk 0:04:27] } Nf6 { [%eval 2.77] [%clk 0:03:35] } 40. h4?? { Blunder. h3 was best. [%eval 0.48] [%clk 0:04:16] } (40. h3 { [%clk 0:04:16] } Kg7 { [%clk 0:04:16] } 41. g4 { [%clk 0:04:16] } Kf7 { [%clk 0:04:16] } 42. Kf2 { [%clk 0:04:16] } Ne4+ { [%clk 0:04:16] } 43. Kg2 { [%clk 0:04:16] } Ba4 { [%clk 0:04:16] } 44. Ra5 { [%clk 0:04:16] } Bc6 { [%clk 0:04:16] } 45. Kh2 { [%clk 0:04:16] } Ke6 { [%clk 0:04:16] }) 40... Ng4?! { Inaccuracy. Kg7 was best. [%eval 1.46] [%clk 0:03:31] } (40... Kg7 { [%clk 0:03:31] } 41. Rc5 { [%clk 0:03:31] } Bf5 { [%clk 0:03:31] } 42. Rc7+ { [%clk 0:03:31] } Kg8 { [%clk 0:03:31] } 43. Rc4 { [%clk 0:03:31] } Kf7 { [%clk 0:03:31] } 44. Kf2 { [%clk 0:03:31] } Be4 { [%clk 0:03:31] } 45. Rd4 { [%clk 0:03:31] } Ke6 { [%clk 0:03:31] } 46. Rxe4+ { [%clk 0:03:31] }) 41. Re7 { [%eval 1.41] [%clk 0:03:56] } Kh5?? { Blunder. Nf6 was best. [%eval 6.51] [%clk 0:03:24] } (41... Nf6 { [%clk 0:03:24] } 42. Rf7 { [%clk 0:03:24] } Ng4 { [%clk 0:03:24] } 43. Rc7 { [%clk 0:03:24] } Bd3 { [%clk 0:03:24] } 44. Re7 { [%clk 0:03:24] } Nf6 { [%clk 0:03:24] } 45. e4 { [%clk 0:03:24] } Kh5 { [%clk 0:03:24] } 46. e5 { [%clk 0:03:24] } Ne4 { [%clk 0:03:24] } 47. Rd7 { [%clk 0:03:24] }) 42. g3?? { Blunder. Rh7+ was best. [%eval 0.51] [%clk 0:03:52] } (42. Rh7+ { [%clk 0:03:52] } Nh6 { [%clk 0:03:52] } 43. Rh8 { [%clk 0:03:52] } Bf5 { [%clk 0:03:52] } 44. Kf2 { [%clk 0:03:52] } Bc2 { [%clk 0:03:52] } 45. g3 { [%clk 0:03:52] } Be4 { [%clk 0:03:52] } 46. Ke2 { [%clk 0:03:52] } Bh1 { [%clk 0:03:52] }) 42... Bd3?? { Blunder. Nf6 was best. [%eval 5.15] [%clk 0:03:18] } (42... Nf6 { [%clk 0:03:18] } 43. Kg2 { [%clk 0:03:18] } Be4+ { [%clk 0:03:18] } 44. Kf2 { [%clk 0:03:18] } Kg4 { [%clk 0:03:18] } 45. Re6 { [%clk 0:03:18] } Kf5 { [%clk 0:03:18] } 46. Rxf6+ { [%clk 0:03:18] } Kxf6 { [%clk 0:03:18] } 47. g4 { [%clk 0:03:18] } Kg7 { [%clk 0:03:18] } 48. Kg3 { [%clk 0:03:18] }) 43. e4?? { Blunder. Rh7+ was best. [%eval 2.33] [%clk 0:03:48] } (43. Rh7+ { [%clk 0:03:48] } Nh6 { [%clk 0:03:48] } 44. Rh8 { [%clk 0:03:48] } Kg4 { [%clk 0:03:48] } 45. Rxh6 { [%clk 0:03:48] } Kxg3 { [%clk 0:03:48] } 46. h5 { [%clk 0:03:48] } gxh5 { [%clk 0:03:48] } 47. Rxh5 { [%clk 0:03:48] } Kf3 { [%clk 0:03:48] } 48. Re5 { [%clk 0:03:48] } Be4 { [%clk 0:03:48] }) 43... Ne3?? { Blunder. Kh6 was best. [%eval 5.48] [%clk 0:03:15] } (43... Kh6 { [%clk 0:03:15] } 44. Kg2 { [%clk 0:03:15] } Bc2 { [%clk 0:03:15] } 45. Kf1 { [%clk 0:03:15] } Nf6 { [%clk 0:03:15] } 46. e5 { [%clk 0:03:15] } Ne4 { [%clk 0:03:15] } 47. Kg2 { [%clk 0:03:15] } Bd1 { [%clk 0:03:15] } 48. Rc7 { [%clk 0:03:15] } Bg4 { [%clk 0:03:15] } 49. Rc4 { [%clk 0:03:15] }) 44. e5?? { Blunder. Kf2 was best. [%eval 0.81] [%clk 0:03:36] } (44. Kf2 { [%clk 0:03:36] } Nc2 { [%clk 0:03:36] } 45. Re5+ { [%clk 0:03:36] } Kh6 { [%clk 0:03:36] } 46. g4 { [%clk 0:03:36] } Kg7 { [%clk 0:03:36] } 47. f5 { [%clk 0:03:36] } Kf7 { [%clk 0:03:36] } 48. Kf3 { [%clk 0:03:36] } Ne1+ { [%clk 0:03:36] } 49. Kg3 { [%clk 0:03:36] } Be2 { [%clk 0:03:36] }) 44... Be4?? { Blunder. Nf5 was best. [%eval 4.17] [%clk 0:03:04] } (44... Nf5 { [%clk 0:03:04] } 45. Rd7 { [%clk 0:03:04] } Bc4 { [%clk 0:03:04] } 46. Rc7 { [%clk 0:03:04] } Bd5 { [%clk 0:03:04] } 47. Rc5 { [%clk 0:03:04] } Bf7 { [%clk 0:03:04] } 48. Kf2 { [%clk 0:03:04] } Kg4 { [%clk 0:03:04] } 49. Rb5 { [%clk 0:03:04] } Nxg3 { [%clk 0:03:04] } 50. e6 { [%clk 0:03:04] }) 45. e6 { [%eval 4.35] [%clk 0:03:29] } Kg4 { [%eval 4.72] [%clk 0:02:54] } 46. Kf2 { [%eval 4.35] [%clk 0:03:21] } Nd5 { [%eval 5.25] [%clk 0:02:34] } 47. Ra7 { [%eval 5.11] [%clk 0:03:09] } Nf6 { [%eval 4.8] [%clk 0:02:23] } 48. e7 { [%eval 4.17] [%clk 0:03:05] } Kf5?! { Inaccuracy. Kh5 was best. [%eval 6.18] [%clk 0:02:05] } (48... Kh5 { [%clk 0:02:05] } 49. Ke3 { [%clk 0:02:05] } Bc6 { [%clk 0:02:05] } 50. Kd4 { [%clk 0:02:05] } Ne8 { [%clk 0:02:05] } 51. Ke5 { [%clk 0:02:05] } Bb5 { [%clk 0:02:05] } 52. Ke6 { [%clk 0:02:05] } Bc4+ { [%clk 0:02:05] } 53. Kd7 { [%clk 0:02:05] } Bf7 { [%clk 0:02:05] } 54. Ra5+ { [%clk 0:02:05] }) 49. Ke3?? { Blunder. Ra5+ was best. [%eval 2.51] [%clk 0:02:57] } (49. Ra5+ { [%clk 0:02:57] } Kg4 { [%clk 0:02:57] } 50. Re5 { [%clk 0:02:57] } Bc2 { [%clk 0:02:57] } 51. e8=Q { [%clk 0:02:57] } Nxe8 { [%clk 0:02:57] } 52. Rxe8 { [%clk 0:02:57] } Kf5 { [%clk 0:02:57] } 53. Re5+ { [%clk 0:02:57] } Kf6 { [%clk 0:02:57] } 54. g4 { [%clk 0:02:57] } Bd1 { [%clk 0:02:57] }) 49... Bc6? { Mistake. Bd5 was best. [%eval 4.79] [%clk 0:01:58] } (49... Bd5 { [%clk 0:01:58] } 50. Ra5 { [%clk 0:01:58] } Ke6 { [%clk 0:01:58] } 51. g4 { [%clk 0:01:58] } Kxe7 { [%clk 0:01:58] } 52. f5 { [%clk 0:01:58] } Bf7 { [%clk 0:01:58] } 53. Kf4 { [%clk 0:01:58] } gxf5 { [%clk 0:01:58] } 54. Ra7+ { [%clk 0:01:58] } Kf8 { [%clk 0:01:58] } 55. Kxf5 { [%clk 0:01:58] }) 50. Ra6?? { Blunder. Ra5+ was best. [%eval 0.29] [%clk 0:02:42] } (50. Ra5+ { [%clk 0:02:42] } Ke6 { [%clk 0:02:42] } 51. Ra6 { [%clk 0:02:42] } Kd6 { [%clk 0:02:42] } 52. Kd4 { [%clk 0:02:42] } Ne8 { [%clk 0:02:42] } 53. g4 { [%clk 0:02:42] } Nc7 { [%clk 0:02:42] } 54. Rb6 { [%clk 0:02:42] } Ne6+ { [%clk 0:02:42] } 55. Kc4 { [%clk 0:02:42] } Ng7 { [%clk 0:02:42] }) 50... Be8?? { Blunder. Nd5+ was best. [%eval 4.62] [%clk 0:01:56] } (50... Nd5+ { [%clk 0:01:56] } 51. Kd4 { [%clk 0:01:56] } Nxe7 { [%clk 0:01:56] } 52. Ra7 { [%clk 0:01:56] } Ke6 { [%clk 0:01:56] } 53. g4 { [%clk 0:01:56] } Bf3 { [%clk 0:01:56] } 54. Ra6+ { [%clk 0:01:56] } Kf7 { [%clk 0:01:56] } 55. g5 { [%clk 0:01:56] } Nf5+ { [%clk 0:01:56] } 56. Ke5 { [%clk 0:01:56] }) 51. Kf3 { [%eval 3.85] [%clk 0:02:19] } Nd5?? { Checkmate is now unavoidable. Bd7 was best. [%eval #1] [%clk 0:01:48] } (51... Bd7 { [%clk 0:01:48] } 52. e8=Q { [%clk 0:01:48] } Bxe8 { [%clk 0:01:48] } 53. g4+ { [%clk 0:01:48] } Nxg4 { [%clk 0:01:48] } 54. Ra5+ { [%clk 0:01:48] } Kf6 { [%clk 0:01:48] } 55. Kxg4 { [%clk 0:01:48] } Bd7+ { [%clk 0:01:48] } 56. Kf3 { [%clk 0:01:48] } Bc6+ { [%clk 0:01:48] } 57. Kg3 { [%clk 0:01:48] }) 52. g4# { [%clk 0:02:17] } 1-0

[White "jlb10333"]
[Black "Crescythe"]
[Result "0-1"]
[TimeControl "180+2"]
[ECO "A40"]

1. d4 { [%eval 0.15] [%clk 0:03:00] } e6 { [%eval 0.4] [%clk 0:03:01] } 2. Bf4 { [%eval 0.14] [%clk 0:03:01] } d5 { [%eval 0.1] [%clk 0:03:02] } 3. e3 { [%eval 0.13] [%clk 0:03:01] } c5 { [%eval 0.11] [%clk 0:03:02] } 4. c3 { [%eval 0] [%clk 0:02:59] } Nf6 { [%eval 0.04] [%clk 0:03:02] } 5. Nf3 { [%eval -0.01] [%clk 0:02:57] } Nc6 { [%eval 0.16] [%clk 0:02:59] } 6. Bd3 { [%eval -0.19] [%clk 0:02:48] } Qb6 { [%eval -0.11] [%clk 0:02:54] } 7. Qb3?! { Inaccuracy. Qc2 was best. [%eval -0.72] [%clk 0:02:34] } (7. Qc2 { [%clk 0:02:34] } Nh5 { [%clk 0:02:34] } 8. dxc5 { [%clk 0:02:34] } Bxc5 { [%clk 0:02:34] } 9. O-O { [%clk 0:02:34] } a5 { [%clk 0:02:34] } 10. Nbd2 { [%clk 0:02:34] } Bd7 { [%clk 0:02:34] } 11. a4 { [%clk 0:02:34] } h6 { [%clk 0:02:34] } 12. Nb3 { [%clk 0:02:34] } Nxf4 { [%clk 0:02:34] }) 7... Qxb3?! { Inaccuracy. c4 was best. [%eval 0.22] [%clk 0:02:53] } (7... c4 { [%clk 0:02:53] } 8. Qxb6 { [%clk 0:02:53] } axb6 { [%clk 0:02:53] } 9. Bc2 { [%clk 0:02:53] } b5 { [%clk 0:02:53] } 10. Kd1 { [%clk 0:02:53] } Be7 { [%clk 0:02:53] } 11. h3 { [%clk 0:02:53] } b4 { [%clk 0:02:53] } 12. cxb4 { [%clk 0:02:53] } Nxb4 { [%clk 0:02:53] } 13. Nc3 { [%clk 0:02:53] }) 8. axb3 { [%eval 0.27] [%clk 0:02:34] } b6 { [%eval 0.8] [%clk 0:02:48] } 9. O-O { [%eval 0.42] [%clk 0:02:32] } Be7 { [%eval 0.45] [%clk 0:02:46] } 10. Nbd2 { [%eval 0.17] [%clk 0:02:30] } O-O { [%eval 0.28] [%clk 0:02:40] } 11. h3 { [%eval 0.13] [%clk 0:02:29] } Bb7 { [%eval 0.23] [%clk 0:02:30] } 12. Rfe1 { [%eval -0.01] [%clk 0:02:14] } h6 { [%eval 0.24] [%clk 0:02:29] } 13. e4? { Mistake. dxc5 was best. [%eval -1.03] [%clk 0:02:12] } (13. dxc5 { [%clk 0:02:12] } bxc5 { [%clk 0:02:12] } 14. e4 { [%clk 0:02:12] } Rfc8 { [%clk 0:02:12] } 15. exd5 { [%clk 0:02:12] } exd5 { [%clk 0:02:12] } 16. Bg3 { [%clk 0:02:12] } Re8 { [%clk 0:02:12] } 17. Bb5 { [%clk 0:02:12] } a6 { [%clk 0:02:12] } 18. Ba4 { [%clk 0:02:12] } Bf8 { [%clk 0:02:12] }) 13... dxe4?! { Inaccuracy. cxd4 was best. [%eval -0.35] [%clk 0:02:23] } (13... cxd4 { [%clk 0:02:23] } 14. Nxd4 { [%clk 0:02:23] } Nxd4 { [%clk 0:02:23] } 15. cxd4 { [%clk 0:02:23] } dxe4 { [%clk 0:02:23] } 16. Nxe4 { [%clk 0:02:23] } Nd5 { [%clk 0:02:23] } 17. Bd2 { [%clk 0:02:23] } Rfd8 { [%clk 0:02:23] } 18. Red1 { [%clk 0:02:23] } Nb4 { [%clk 0:02:23] } 19. Bxb4 { [%clk 0:02:23] }) 14. Nxe4?! { Inaccuracy. Bxe4 was best. [%eval -1.02] [%clk 0:02:13] } (14. Bxe4 { [%clk 0:02:13] } Nxe4 { [%clk 0:02:13] } 15. Rxe4 { [%clk 0:02:13] } Na5 { [%clk 0:02:13] } 16. Ree1 { [%clk 0:02:13] } Bxf3 { [%clk 0:02:13] } 17. Nxf3 { [%clk 0:02:13] } Nxb3 { [%clk 0:02:13] } 18. Ra3 { [%clk 0:02:13] } Na5 { [%clk 0:02:13] } 19. d5 { [%clk 0:02:13] } Nc4 { [%clk 0:02:13] }) 14... Rfe8?? { Blunder. cxd4 was best. [%eval 0.87] [%clk 0:02:09] } (14... cxd4 { [%clk 0:02:09] } 15. Nxd4 { [%clk 0:02:09] } Nxd4 { [%clk 0:02:09] } 16. cxd4 { [%clk 0:02:09] } Nd5 { [%clk 0:02:09] } 17. Bd2 { [%clk 0:02:09] } Rfd8 { [%clk 0:02:09] } 18. Red1 { [%clk 0:02:09] } Nb4 { [%clk 0:02:09] } 19. Bxb4 { [%clk 0:02:09] } Bxb4 { [%clk 0:02:09] } 20. Nc3 { [%clk 0:02:09] }) 15. dxc5 { [%eval 0.91] [%clk 0:02:06] } bxc5 { [%eval 0.91] [%clk 0:02:08] } 16. Bb5?! { Inaccuracy. Ba6 was best. [%eval 0.13] [%clk 0:01:54] } (16. Ba6 { [%clk 0:01:54] } Bxa6 { [%clk 0:01:54] } 17. Nxf6+ { [%clk 0:01:54] } Bxf6 { [%clk 0:01:54] } 18. Rxa6 { [%clk 0:01:54] } Rac8 { [%clk 0:01:54] } 19. Be3 { [%clk 0:01:54] } Be7 { [%clk 0:01:54] } 20. Kf1 { [%clk 0:01:54] } Red8 { [%clk 0:01:54] } 21. Rea1 { [%clk 0:01:54] } g5 { [%clk 0:01:54] }) 16... a6 { [%eval 0.56] [%clk 0:01:51] } 17. Ba4?! { Inaccuracy. Nxf6+ was best. [%eval -0.07] [%clk 0:01:48] } (17. Nxf6+ { [%clk 0:01:48] } Bxf6 { [%clk 0:01:48] } 18. Be2 { [%clk 0:01:48] } Red8 { [%clk 0:01:48] } 19. Bc7 { [%clk 0:01:48] } Rd7 { [%clk 0:01:48] } 20. Bb6 { [%clk 0:01:48] } Be7 { [%clk 0:01:48] } 21. Red1 { [%clk 0:01:48] } Rd5 { [%clk 0:01:48] } 22. Kf1 { [%clk 0:01:48] } g5 { [%clk 0:01:48] }) 17... Red8 { [%eval 0.4] [%clk 0:01:49] } 18. Be3?? { Blunder. Ned2 was best. [%eval -5.98] [%clk 0:01:09] } (18. Ned2 { [%clk 0:01:09] } Nd5 { [%clk 0:01:09] } 19. Bh2 { [%clk 0:01:09] } g5 { [%clk 0:01:09] } 20. Nc4 { [%clk 0:01:09] } Nf4 { [%clk 0:01:09] } 21. Nfd2 { [%clk 0:01:09] } Kg7 { [%clk 0:01:09] } 22. f3 { [%clk 0:01:09] } Na7 { [%clk 0:01:09] } 23. Red1 { [%clk 0:01:09] } Rab8 { [%clk 0:01:09] }) 18... Nxe4 { [%eval -5.81] [%clk 0:01:47] } 19. Bf4 { [%eval -5.99] [%clk 0:00:46] } Nf6 { [%eval -6.03] [%clk 0:01:45] } 20. g4 { [%eval -6.72] [%clk 0:00:21] } Nb8 { [%eval -6.25] [%clk 0:01:32] } 21. Ne5 { [%eval -6.23] [%clk 0:00:19] } Bd6 { [%eval -6.02] [%clk 0:01:19] } 22. Rad1 { [%eval -6.04] [%clk 0:00:09] } Nd5 { [%eval -5.94] [%clk 0:01:12] } 23. Nc6 { [%eval -7.57] [%clk 0:00:06] } Nxc6 { [%eval -7.37] [%clk 0:01:12] } 24. Bxd6 { [%eval -7.99] [%clk 0:00:05] } Rxd6 { [%eval -7.81] [%clk 0:01:11] } 25. f3 { [%eval -8.31] [%clk 0:00:04] } Nce7 { [%eval -7.61] [%clk 0:01:02] } 26. c4 { [%eval -7.51] [%clk 0:00:04] } Rad8 { [%eval -7.35] [%clk 0:00:53] } 27. cxd5 { [%eval -7.35] [%clk 0:00:05] } Bxd5 { [%eval -6.96] [%clk 0:00:54] } 0-1

[White "Crescythe"]
[Black "4ekmateyou"]
[Result "0-1"]
[TimeControl "180+2"]
[ECO "A41"]

1. d4 { [%eval 0.26] [%clk 0:02:59] } d6 { [%eval 0.51] [%clk 0:02:58] } 2. c4 { [%eval 0.26] [%clk 0:02:59] } g6 { [%eval 0.55] [%clk 0:02:59] } 3. Nf3 { [%eval 0.44] [%clk 0:03:00] } Bg7 { [%eval 0.53] [%clk 0:03:01] } 4. Bf4?! { Inaccuracy. Nc3 was best. [%eval -0.18] [%clk 0:03:00] } (4. Nc3 { [%clk 0:03:00] } Nf6 { [%clk 0:03:00] } 5. e4 { [%clk 0:03:00] } O-O { [%clk 0:03:00] } 6. Be3 { [%clk 0:03:00] } e5 { [%clk 0:03:00] } 7. Be2 { [%clk 0:03:00] } Ng4 { [%clk 0:03:00] } 8. Bg5 { [%clk 0:03:00] } f6 { [%clk 0:03:00] } 9. Bc1 { [%clk 0:03:00] }) 4... Nf6 { [%eval 0.08] [%clk 0:03:02] } 5. Nc3 { [%eval 0.14] [%clk 0:02:58] } O-O { [%eval 0.19] [%clk 0:03:03] } 6. e3 { [%eval 0.12] [%clk 0:02:59] } Nbd7 { [%eval 0.4] [%clk 0:02:42] } 7. Bd3 { [%eval 0] [%clk 0:02:57] } e5 { [%eval 0.01] [%clk 0:02:42] } 8. dxe5 { [%eval -0.02] [%clk 0:02:54] } dxe5 { [%eval -0.01] [%clk 0:02:43] } 9. Nxe5 { [%eval -0.16] [%clk 0:02:46] } Nxe5 { [%eval 0.08] [%clk 0:02:43] } 10. Bxe5 { [%eval 0.11] [%clk 0:02:46] } Re8 { [%eval 0.09] [%clk 0:02:41] } 11. Bf4 { [%eval -0.17] [%clk 0:02:40] } Bg4 { [%eval 0.16] [%clk 0:02:30] } 12. f3?! { Inaccuracy. Be2 was best. [%eval -0.92] [%clk 0:02:24] } (12. Be2 { [%clk 0:02:24] } Bxe2 { [%clk 0:02:24] } 13. Qxd8 { [%clk 0:02:24] } Raxd8 { [%clk 0:02:24] } 14. Kxe2 { [%clk 0:02:24] } Rd4 { [%clk 0:02:24] } 15. Bxc7 { [%clk 0:02:24] } Rxc4 { [%clk 0:02:24] } 16. Bd6 { [%clk 0:02:24] } Nd7 { [%clk 0:02:24] } 17. Rab1 { [%clk 0:02:24] } Bxc3 { [%clk 0:02:24] }) 12... Be6?! { Inaccuracy. Nh5 was best. [%eval -0.01] [%clk 0:02:10] } (12... Nh5 { [%clk 0:02:10] } 13. O-O { [%clk 0:02:10] } Nxf4 { [%clk 0:02:10] } 14. exf4 { [%clk 0:02:10] } Be6 { [%clk 0:02:10] } 15. Kh1 { [%clk 0:02:10] } Bxc3 { [%clk 0:02:10] } 16. bxc3 { [%clk 0:02:10] } Qf6 { [%clk 0:02:10] } 17. f5 { [%clk 0:02:10] } Bxf5 { [%clk 0:02:10] } 18. Bxf5 { [%clk 0:02:10] }) 13. O-O?! { Inaccuracy. Bg5 was best. [%eval -0.77] [%clk 0:02:22] } (13. Bg5 { [%clk 0:02:22] } c6 { [%clk 0:02:22] } 14. Qd2 { [%clk 0:02:22] } Qb6 { [%clk 0:02:22] } 15. O-O { [%clk 0:02:22] } Qa5 { [%clk 0:02:22] } 16. Bh4 { [%clk 0:02:22] } Nd7 { [%clk 0:02:22] } 17. Rfd1 { [%clk 0:02:22] } Ne5 { [%clk 0:02:22] } 18. Ne4 { [%clk 0:02:22] } Qxd2 { [%clk 0:02:22] }) 13... Nh5 { [%eval -0.7] [%clk 0:01:53] } 14. Qc2 { [%eval -1.04] [%clk 0:01:56] } Nxf4 { [%eval -1.26] [%clk 0:01:14] } 15. exf4 { [%eval -1.19] [%clk 0:01:58] } c6?! { Inaccuracy. Qd4+ was best. [%eval -0.59] [%clk 0:01:07] } (15... Qd4+ { [%clk 0:01:07] } 16. Kh1 { [%clk 0:01:07] } Bxc4 { [%clk 0:01:07] } 17. Bxc4 { [%clk 0:01:07] } Qxc4 { [%clk 0:01:07] } 18. f5 { [%clk 0:01:07] } Rad8 { [%clk 0:01:07] } 19. fxg6 { [%clk 0:01:07] } hxg6 { [%clk 0:01:07] } 20. Rf2 { [%clk 0:01:07] } Re3 { [%clk 0:01:07] } 21. Ne4 { [%clk 0:01:07] }) 16. Rae1? { Mistake. Kh1 was best. [%eval -2.03] [%clk 0:01:40] } (16. Kh1 { [%clk 0:01:40] } Qd4 { [%clk 0:01:40] } 17. f5 { [%clk 0:01:40] } Bxc4 { [%clk 0:01:40] } 18. Rad1 { [%clk 0:01:40] } Bxd3 { [%clk 0:01:40] } 19. Rxd3 { [%clk 0:01:40] } Qb4 { [%clk 0:01:40] } 20. fxg6 { [%clk 0:01:40] } hxg6 { [%clk 0:01:40] } 21. Qd2 { [%clk 0:01:40] } a5 { [%clk 0:01:40] }) 16... Bh6?? { Blunder. Qd4+ was best. [%eval 0.04] [%clk 0:01:01] } (16... Qd4+ { [%clk 0:01:01] } 17. Kh1 { [%clk 0:01:01] } Bxc4 { [%clk 0:01:01] } 18. Bxc4 { [%clk 0:01:01] } Qxc4 { [%clk 0:01:01] } 19. f5 { [%clk 0:01:01] } Rad8 { [%clk 0:01:01] } 20. g4 { [%clk 0:01:01] } b5 { [%clk 0:01:01] } 21. Qb3 { [%clk 0:01:01] } Qxb3 { [%clk 0:01:01] } 22. axb3 { [%clk 0:01:01] }) 17. f5?! { Inaccuracy. g3 was best. [%eval -0.54] [%clk 0:01:23] } (17. g3 { [%clk 0:01:23] } Bg7 { [%clk 0:01:23] } 18. Kg2 { [%clk 0:01:23] } Qd7 { [%clk 0:01:23] } 19. g4 { [%clk 0:01:23] } Rad8 { [%clk 0:01:23] } 20. Rd1 { [%clk 0:01:23] } f5 { [%clk 0:01:23] } 21. Bxf5 { [%clk 0:01:23] } Bxf5 { [%clk 0:01:23] } 22. gxf5 { [%clk 0:01:23] } Qxf5 { [%clk 0:01:23] }) 17... Bxf5?! { Inaccuracy. Qd4+ was best. [%eval 0.26] [%clk 0:00:54] } (17... Qd4+ { [%clk 0:00:54] } 18. Qf2 { [%clk 0:00:54] } Qxf2+ { [%clk 0:00:54] } 19. Kxf2 { [%clk 0:00:54] } gxf5 { [%clk 0:00:54] } 20. Rb1 { [%clk 0:00:54] } Rad8 { [%clk 0:00:54] } 21. Rfd1 { [%clk 0:00:54] } Rd4 { [%clk 0:00:54] } 22. g4 { [%clk 0:00:54] } Kg7 { [%clk 0:00:54] } 23. Bxf5 { [%clk 0:00:54] }) 18. Rxe8+ { [%eval 0.15] [%clk 0:01:22] } Qxe8 { [%eval 0.14] [%clk 0:00:53] } 19. Bxf5 { [%eval 0.08] [%clk 0:01:22] } gxf5 { [%eval 0.13] [%clk 0:00:38] } 20. Qxf5 { [%eval 0.24] [%clk 0:01:22] } Qe3+ { [%eval 0.38] [%clk 0:00:33] } 21. Kh1 { [%eval 0.4] [%clk 0:01:20] } Re8?! { Inaccuracy. Bg7 was best. [%eval 1.2] [%clk 0:00:30] } (21... Bg7 { [%clk 0:00:30] } 22. Qd7 { [%clk 0:00:30] } Bxc3 { [%clk 0:00:30] } 23. bxc3 { [%clk 0:00:30] } Re8 { [%clk 0:00:30] } 24. h3 { [%clk 0:00:30] } Qe6 { [%clk 0:00:30] } 25. Qxb7 { [%clk 0:00:30] } Qxc4 { [%clk 0:00:30] } 26. Rc1 { [%clk 0:00:30] } a5 { [%clk 0:00:30] } 27. Qd7 { [%clk 0:00:30] }) 22. Qg4+?! { Inaccuracy. Ne4 was best. [%eval 0.19] [%clk 0:01:15] } (22. Ne4 { [%clk 0:01:15] } Re6 { [%clk 0:01:15] } 23. b3 { [%clk 0:01:15] } Bf4 { [%clk 0:01:15] } 24. Qg4+ { [%clk 0:01:15] } Kf8 { [%clk 0:01:15] } 25. Qh4 { [%clk 0:01:15] } Rh6 { [%clk 0:01:15] } 26. Qd8+ { [%clk 0:01:15] } Kg7 { [%clk 0:01:15] } 27. g3 { [%clk 0:01:15] } Qe2 { [%clk 0:01:15] }) 22... Bg7 { [%eval 0.18] [%clk 0:00:23] } 23. Ne4 { [%eval 0.23] [%clk 0:01:13] } h6?? { Blunder. Qe2 was best. [%eval 6.19] [%clk 0:00:15] } (23... Qe2 { [%clk 0:00:15] } 24. Rb1 { [%clk 0:00:15] } Qc2 { [%clk 0:00:15] } 25. Re1 { [%clk 0:00:15] } Re6 { [%clk 0:00:15] } 26. Rg1 { [%clk 0:00:15] }) 24. Nf6+ { [%eval 6.19] [%clk 0:01:12] } Kf8 { [%eval 6.15] [%clk 0:00:14] } 25. Nxe8 { [%eval 5.97] [%clk 0:01:13] } Qxe8 { [%eval 6.03] [%clk 0:00:13] } 26. Qd4?? { Blunder. Qf4 was best. [%eval -9.91] [%clk 0:01:05] } (26. Qf4 { [%clk 0:01:05] } Qd8 { [%clk 0:01:05] } 27. Re1 { [%clk 0:01:05] } Kg8 { [%clk 0:01:05] } 28. Qe3 { [%clk 0:01:05] } Qa5 { [%clk 0:01:05] } 29. Qe8+ { [%clk 0:01:05] } Bf8 { [%clk 0:01:05] } 30. Re4 { [%clk 0:01:05] } h5 { [%clk 0:01:05] } 31. Qe5 { [%clk 0:01:05] } Qd2 { [%clk 0:01:05] }) 26... Bxd4 { [%eval -9.5] [%clk 0:00:14] } 27. h3 { [%eval -10.54] [%clk 0:01:04] } Bxb2 { [%eval -9.71] [%clk 0:00:14] } 28. Kh2 { [%eval -10.01] [%clk 0:01:01] } Be5+ { [%eval -10.27] [%clk 0:00:15] } 29. Kh1 { [%eval -10.58] [%clk 0:01:02] } f6 { [%eval -10.1] [%clk 0:00:16] } 30. Re1 { [%eval -10.74] [%clk 0:01:02] } Qg6 { [%eval -10.29] [%clk 0:00:16] } 31. c5 { [%eval -11.66] [%clk 0:01:01] } Qc2 { [%eval -10.09] [%clk 0:00:16] } 32. Rf1 { [%eval -11.05] [%clk 0:00:57] } Qxc5 { [%eval -10.6] [%clk 0:00:17] } 33. f4 { [%eval -11.26] [%clk 0:00:57] } Bd4 { [%eval -10.41] [%clk 0:00:13] } 34. f5 { [%eval -13.14] [%clk 0:00:55] } Qc4 { [%eval -11.83] [%clk 0:00:12] } 35. Rd1 { [%eval -12.48] [%clk 0:00:53] } Bb6 { [%eval -10.59] [%clk 0:00:11] } 36. Rd6?! { Checkmate is now unavoidable. Re1 was best. [%eval #-6] [%clk 0:00:50] } (36. Re1 { [%clk 0:00:50] } h5 { [%clk 0:00:50] } 37. a3 { [%clk 0:00:50] } Qd4 { [%clk 0:00:50] } 38. Kh2 { [%clk 0:00:50] } Qf2 { [%clk 0:00:50] } 39. Ra1 { [%clk 0:00:50] } Qe2 { [%clk 0:00:50] } 40. Kh1 { [%clk 0:00:50] } Bc7 { [%clk 0:00:50] } 41. Rb1 { [%clk 0:00:50] } Qe5 { [%clk 0:00:50] }) 36... Ke7?! { Lost forced checkmate sequence. Qf1+ was best. [%eval -24.69] [%clk 0:00:10] } (36... Qf1+ { [%clk 0:00:10] } 37. Kh2 { [%clk 0:00:10] } Bg1+ { [%clk 0:00:10] } 38. Kg3 { [%clk 0:00:10] } Qf2+ { [%clk 0:00:10] } 39. Kg4 { [%clk 0:00:10] } h5+ { [%clk 0:00:10] } 40. Kxh5 { [%clk 0:00:10] } Qxf5+ { [%clk 0:00:10] } 41. Kh4 { [%clk 0:00:10] } Qg5# { [%clk 0:00:10] }) 37. Rd1 { [%eval -23.65] [%clk 0:00:49] } Qxa2 { [%eval -12.54] [%clk 0:00:09] } 38. Re1+ { [%eval -25.54] [%clk 0:00:48] } Kf7 { [%eval -12.84] [%clk 0:00:09] } 39. Rd1 { [%eval -12.89] [%clk 0:00:47] } Qc2 { [%eval -11.54] [%clk 0:00:07] } 40. Rd7+?! { Checkmate is now unavoidable. Rf1 was best. [%eval #-7] [%clk 0:00:47] } (40. Rf1 { [%clk 0:00:47] } Qe4 { [%clk 0:00:47] } 41. Kh2 { [%clk 0:00:47] } h5 { [%clk 0:00:47] } 42. Kh1 { [%clk 0:00:47] } Qe5 { [%clk 0:00:47] } 43. Rb1 { [%clk 0:00:47] } Qxf5 { [%clk 0:00:47] } 44. Rc1 { [%clk 0:00:47] } a5 { [%clk 0:00:47] } 45. Ra1 { [%clk 0:00:47] } Qd3 { [%clk 0:00:47] }) 40... Ke8 { [%eval #-7] [%clk 0:00:07] } 41. Rxb7 { [%eval #-5] [%clk 0:00:46] } Qxf5?! { Lost forced checkmate sequence. Qc1+ was best. [%eval -15.05] [%clk 0:00:03] } (41... Qc1+ { [%clk 0:00:03] } 42. Kh2 { [%clk 0:00:03] } Bg1+ { [%clk 0:00:03] } 43. Kg3 { [%clk 0:00:03] } Qe3+ { [%clk 0:00:03] } 44. Kg4 { [%clk 0:00:03] } h5+ { [%clk 0:00:03] } 45. Kxh5 { [%clk 0:00:03] } Qg5# { [%clk 0:00:03] }) 42. Rb8+ { [%eval -13.97] [%clk 0:00:44] } Kd7 { [%eval -10.74] [%clk 0:00:04] } 43. Rb7+ { [%eval -12.29] [%clk 0:00:45] } Bc7 { [%eval -11.01] [%clk 0:00:05] } 44. Rxa7?! { Checkmate is now unavoidable. Kg1 was best. [%eval #-1] [%clk 0:00:46] } (44. Kg1 { [%clk 0:00:46] } a5 { [%clk 0:00:46] } 45. g4 { [%clk 0:00:46] } Qg5 { [%clk 0:00:46] } 46. Kf2 { [%clk 0:00:46] } Kc8 { [%clk 0:00:46] } 47. Rb2 { [%clk 0:00:46] } Qf4+ { [%clk 0:00:46] } 48. Ke2 { [%clk 0:00:46] } Qe5+ { [%clk 0:00:46] } 49. Kd3 { [%clk 0:00:46] } a4 { [%clk 0:00:46] }) 44... Qb1# { [%clk 0:00:04] } 0-1

[White "Crescythe"]
[Black "Renslo66"]
[Result "1/2-1/2"]
[TimeControl "600+0"]
[ECO "D21"]

1. d4 { [%eval 0.18] [%clk 0:09:58] } e6 { [%eval 0.42] [%clk 0:09:57] } 2. c4 { [%eval 0.18] [%clk 0:09:57] } d5 { [%eval 0.28] [%clk 0:09:42] } 3. Nf3 { [%eval 0.28] [%clk 0:09:55] } dxc4 { [%eval 0.31] [%clk 0:09:39] } 4. b3?! { Inaccuracy. e3 was best. [%eval -0.75] [%clk 0:09:54] } (4. e3 { [%clk 0:09:54] } c5 { [%clk 0:09:54] } 5. Bxc4 { [%clk 0:09:54] } Nf6 { [%clk 0:09:54] } 6. O-O { [%clk 0:09:54] } a6 { [%clk 0:09:54] } 7. b3 { [%clk 0:09:54] } Nbd7 { [%clk 0:09:54] } 8. a4 { [%clk 0:09:54] } cxd4 { [%clk 0:09:54] } 9. Qxd4 { [%clk 0:09:54] } Bc5 { [%clk 0:09:54] }) 4... cxb3 { [%eval -0.82] [%clk 0:09:38] } 5. Qxb3 { [%eval -0.87] [%clk 0:09:53] } Nc6 { [%eval -0.63] [%clk 0:09:28] } 6. Bf4?? { Blunder. e3 was best. [%eval -2.96] [%clk 0:09:42] } (6. e3 { [%clk 0:09:42] } Nf6 { [%clk 0:09:42] } 7. Be2 { [%clk 0:09:42] } Be7 { [%clk 0:09:42] } 8. O-O { [%clk 0:09:42] } O-O { [%clk 0:09:42] } 9. Rd1 { [%clk 0:09:42] } b6 { [%clk 0:09:42] } 10. Nc3 { [%clk 0:09:42] } Bb7 { [%clk 0:09:42] } 11. e4 { [%clk 0:09:42] } Na5 { [%clk 0:09:42] }) 6... Bb4+? { Mistake. Nxd4 was best. [%eval -1.47] [%clk 0:09:24] } (6... Nxd4 { [%clk 0:09:24] } 7. Qb2 { [%clk 0:09:24] } Nxf3+ { [%clk 0:09:24] } 8. gxf3 { [%clk 0:09:24] } c6 { [%clk 0:09:24] } 9. Nd2 { [%clk 0:09:24] } Ne7 { [%clk 0:09:24] } 10. h4 { [%clk 0:09:24] } Qb6 { [%clk 0:09:24] } 11. Qc1 { [%clk 0:09:24] } Nd5 { [%clk 0:09:24] } 12. Nc4 { [%clk 0:09:24] }) 7. Nc3? { Mistake. Nbd2 was best. [%eval -2.8] [%clk 0:09:36] } (7. Nbd2 { [%clk 0:09:36] } Nxd4 { [%clk 0:09:36] } 8. Qb2 { [%clk 0:09:36] } Nc6 { [%clk 0:09:36] } 9. Qxg7 { [%clk 0:09:36] } Qf6 { [%clk 0:09:36] } 10. Bh6 { [%clk 0:09:36] } Bd7 { [%clk 0:09:36] } 11. Qxf6 { [%clk 0:09:36] } Nxf6 { [%clk 0:09:36] } 12. Bg7 { [%clk 0:09:36] } Bc3 { [%clk 0:09:36] }) 7... e5?? { Blunder. Nxd4 was best. [%eval 0] [%clk 0:09:16] } (7... Nxd4 { [%clk 0:09:16] } 8. Nxd4 { [%clk 0:09:16] } Qxd4 { [%clk 0:09:16] } 9. Bd2 { [%clk 0:09:16] } Nf6 { [%clk 0:09:16] } 10. e3 { [%clk 0:09:16] } Qc5 { [%clk 0:09:16] } 11. Bd3 { [%clk 0:09:16] } O-O { [%clk 0:09:16] } 12. O-O { [%clk 0:09:16] } Qe7 { [%clk 0:09:16] } 13. e4 { [%clk 0:09:16] }) 8. dxe5 { [%eval -0.07] [%clk 0:09:18] } Bxc3+?! { Inaccuracy. Nd4 was best. [%eval 0.74] [%clk 0:09:00] } (8... Nd4 { [%clk 0:09:00] } 9. Qb2 { [%clk 0:09:00] } c6 { [%clk 0:09:00] } 10. a3 { [%clk 0:09:00] } Nxf3+ { [%clk 0:09:00] } 11. gxf3 { [%clk 0:09:00] } Ba5 { [%clk 0:09:00] } 12. Bd2 { [%clk 0:09:00] } Ne7 { [%clk 0:09:00] } 13. O-O-O { [%clk 0:09:00] } O-O { [%clk 0:09:00] } 14. Ne4 { [%clk 0:09:00] }) 9. Qxc3 { [%eval 0.78] [%clk 0:09:14] } f6?? { Blunder. Qd5 was best. [%eval 3.98] [%clk 0:08:33] } (9... Qd5 { [%clk 0:08:33] } 10. e3 { [%clk 0:08:33] } Nge7 { [%clk 0:08:33] } 11. Be2 { [%clk 0:08:33] } Qa5 { [%clk 0:08:33] } 12. Qxa5 { [%clk 0:08:33] } Nxa5 { [%clk 0:08:33] } 13. O-O { [%clk 0:08:33] } c5 { [%clk 0:08:33] } 14. Ng5 { [%clk 0:08:33] } b6 { [%clk 0:08:33] } 15. Ne4 { [%clk 0:08:33] }) 10. exf6?? { Blunder. e3 was best. [%eval 1.14] [%clk 0:09:06] } (10. e3 { [%clk 0:09:06] } Qd5 { [%clk 0:09:06] } 11. Be2 { [%clk 0:09:06] } Qa5 { [%clk 0:09:06] } 12. Qxa5 { [%clk 0:09:06] } Nxa5 { [%clk 0:09:06] } 13. exf6 { [%clk 0:09:06] } Nxf6 { [%clk 0:09:06] } 14. Bxc7 { [%clk 0:09:06] } Nc6 { [%clk 0:09:06] } 15. O-O { [%clk 0:09:06] } Be6 { [%clk 0:09:06] }) 10... Nxf6 { [%eval 1.29] [%clk 0:08:28] } 11. e3 { [%eval 1.23] [%clk 0:09:01] } Ng4?? { Blunder. Be6 was best. [%eval 4.84] [%clk 0:08:07] } (11... Be6 { [%clk 0:08:07] } 12. Be2 { [%clk 0:08:07] } O-O { [%clk 0:08:07] } 13. Qb2 { [%clk 0:08:07] } Nd5 { [%clk 0:08:07] } 14. Bg3 { [%clk 0:08:07] } Qf6 { [%clk 0:08:07] } 15. Qxf6 { [%clk 0:08:07] } Nxf6 { [%clk 0:08:07] } 16. O-O { [%clk 0:08:07] } Ne4 { [%clk 0:08:07] } 17. Rfc1 { [%clk 0:08:07] }) 12. Qxg7 { [%eval 4.94] [%clk 0:08:45] } Rf8 { [%eval 6.06] [%clk 0:07:48] } 13. h3?! { Inaccuracy. Qxh7 was best. [%eval 4.77] [%clk 0:08:32] } (13. Qxh7 { [%clk 0:08:32] } Qf6 { [%clk 0:08:32] } 14. Rc1 { [%clk 0:08:32] } Qb2 { [%clk 0:08:32] } 15. Qc2 { [%clk 0:08:32] } Qxc2 { [%clk 0:08:32] } 16. Rxc2 { [%clk 0:08:32] } Nf6 { [%clk 0:08:32] } 17. Bb5 { [%clk 0:08:32] } Nd5 { [%clk 0:08:32] } 18. Bg3 { [%clk 0:08:32] } a6 { [%clk 0:08:32] }) 13... Nf6 { [%eval 5.25] [%clk 0:07:32] } 14. Be2 { [%eval 4.64] [%clk 0:08:10] } Bf5 { [%eval 5.59] [%clk 0:07:01] } 15. O-O { [%eval 4.94] [%clk 0:07:53] } Ne4?! { Inaccuracy. Rg8 was best. [%eval 7.7] [%clk 0:06:16] } (15... Rg8 { [%clk 0:06:16] } 16. Qh6 { [%clk 0:06:16] } Qe7 { [%clk 0:06:16] } 17. Rad1 { [%clk 0:06:16] } Rd8 { [%clk 0:06:16] } 18. Qh4 { [%clk 0:06:16] } Rg6 { [%clk 0:06:16] } 19. Rxd8+ { [%clk 0:06:16] } Kxd8 { [%clk 0:06:16] } 20. Bg5 { [%clk 0:06:16] } Kc8 { [%clk 0:06:16] } 21. Qf4 { [%clk 0:06:16] }) 16. Rfd1?! { Inaccuracy. Nd4 was best. [%eval 5.8] [%clk 0:07:17] } (16. Nd4 { [%clk 0:07:17] } Qf6 { [%clk 0:07:17] } 17. Nxf5 { [%clk 0:07:17] } Qxf5 { [%clk 0:07:17] } 18. Bg4 { [%clk 0:07:17] } Qf7 { [%clk 0:07:17] } 19. Qb2 { [%clk 0:07:17] } Nd6 { [%clk 0:07:17] } 20. Rac1 { [%clk 0:07:17] } h5 { [%clk 0:07:17] } 21. Bf3 { [%clk 0:07:17] } O-O-O { [%clk 0:07:17] }) 16... Qe7 { [%eval 5.77] [%clk 0:05:43] } 17. Qxe7+ { [%eval 5.64] [%clk 0:07:06] } Nxe7 { [%eval 5.6] [%clk 0:05:33] } 18. Bxc7?! { Inaccuracy. Rac1 was best. [%eval 4.05] [%clk 0:06:59] } (18. Rac1 { [%clk 0:06:59] } c6 { [%clk 0:06:59] } 19. Ng5 { [%clk 0:06:59] } Nxg5 { [%clk 0:06:59] } 20. Bxg5 { [%clk 0:06:59] } Rd8 { [%clk 0:06:59] } 21. Rxd8+ { [%clk 0:06:59] } Kxd8 { [%clk 0:06:59] } 22. f3 { [%clk 0:06:59] } Ke8 { [%clk 0:06:59] } 23. h4 { [%clk 0:06:59] } Be6 { [%clk 0:06:59] }) 18... Rg8?! { Inaccuracy. Nc3 was best. [%eval 6.12] [%clk 0:05:19] } (18... Nc3 { [%clk 0:05:19] } 19. Re1 { [%clk 0:05:19] } Nxe2+ { [%clk 0:05:19] } 20. Rxe2 { [%clk 0:05:19] } Bxh3 { [%clk 0:05:19] } 21. Rb2 { [%clk 0:05:19] } b6 { [%clk 0:05:19] } 22. e4 { [%clk 0:05:19] } Rg8 { [%clk 0:05:19] } 23. Bg3 { [%clk 0:05:19] } Bg4 { [%clk 0:05:19] } 24. Ne5 { [%clk 0:05:19] }) 19. Bb5+ { [%eval 5.75] [%clk 0:06:51] } Kf8 { [%eval 5.77] [%clk 0:05:12] } 20. Ne5? { Mistake. Bc4 was best. [%eval 3.58] [%clk 0:06:32] } (20. Bc4 { [%clk 0:06:32] } Rg6 { [%clk 0:06:32] } 21. Bd3 { [%clk 0:06:32] } Rc8 { [%clk 0:06:32] } 22. Be5 { [%clk 0:06:32] } Kf7 { [%clk 0:06:32] } 23. Bd4 { [%clk 0:06:32] } Nc6 { [%clk 0:06:32] }) 20... Bxh3?! { Inaccuracy. Nc3 was best. [%eval 4.65] [%clk 0:05:00] } (20... Nc3 { [%clk 0:05:00] } 21. Bc4 { [%clk 0:05:00] } Nxd1 { [%clk 0:05:00] } 22. Rxd1 { [%clk 0:05:00] } Rg7 { [%clk 0:05:00] } 23. g4 { [%clk 0:05:00] } Rc8 { [%clk 0:05:00] } 24. Kh2 { [%clk 0:05:00] } Bc2 { [%clk 0:05:00] } 25. Rd2 { [%clk 0:05:00] } Ba4 { [%clk 0:05:00] } 26. Bd6 { [%clk 0:05:00] }) 21. Bc4?? { Blunder. Nd7+ was best. [%eval -5.65] [%clk 0:05:55] } (21. Nd7+ { [%clk 0:05:55] } Kf7 { [%clk 0:05:55] } 22. Bc4+ { [%clk 0:05:55] } Be6 { [%clk 0:05:55] } 23. Bxe6+ { [%clk 0:05:55] } Kxe6 { [%clk 0:05:55] } 24. Rac1 { [%clk 0:05:55] } Rac8 { [%clk 0:05:55] } 25. Rc4 { [%clk 0:05:55] } Ng5 { [%clk 0:05:55] } 26. Nc5+ { [%clk 0:05:55] } Kf6 { [%clk 0:05:55] }) 21... Rxg2+ { [%eval -5.62] [%clk 0:04:56] } 22. Kf1 { [%eval -5.2] [%clk 0:05:52] } Rxf2+?? { Blunder. Rc8 was best. [%eval -1.73] [%clk 0:04:49] } (22... Rc8 { [%clk 0:04:49] } 23. Rd8+ { [%clk 0:04:49] } Rxd8 { [%clk 0:04:49] } 24. Bxd8 { [%clk 0:04:49] } Ng3+ { [%clk 0:04:49] } 25. fxg3 { [%clk 0:04:49] } Rxa2+ { [%clk 0:04:49] } 26. Ke1 { [%clk 0:04:49] } Rxa1+ { [%clk 0:04:49] } 27. Kd2 { [%clk 0:04:49] } Nc6 { [%clk 0:04:49] } 28. Nxc6 { [%clk 0:04:49] }) 23. Ke1 { [%eval -1.59] [%clk 0:05:41] } Rg2 { [%eval -1.6] [%clk 0:04:15] } 24. Rac1?? { Blunder. Bf1 was best. [%eval -4.37] [%clk 0:05:27] } (24. Bf1 { [%clk 0:05:27] } Rg1 { [%clk 0:05:27] } 25. Ke2 { [%clk 0:05:27] } Bf5 { [%clk 0:05:27] } 26. Nf3 { [%clk 0:05:27] } Rh1 { [%clk 0:05:27] } 27. Rdc1 { [%clk 0:05:27] } Nd5 { [%clk 0:05:27] } 28. Be5 { [%clk 0:05:27] } Re8 { [%clk 0:05:27] } 29. Bg2 { [%clk 0:05:27] } Ndc3+ { [%clk 0:05:27] }) 24... Rg1+?? { Blunder. Nf5 was best. [%eval -0.93] [%clk 0:04:09] } (24... Nf5 { [%clk 0:04:09] } 25. Bd3 { [%clk 0:04:09] } Rg1+ { [%clk 0:04:09] } 26. Ke2 { [%clk 0:04:09] } Nfg3+ { [%clk 0:04:09] } 27. Kf3 { [%clk 0:04:09] } Ng5+ { [%clk 0:04:09] } 28. Kf2 { [%clk 0:04:09] } Rg2+ { [%clk 0:04:09] } 29. Ke1 { [%clk 0:04:09] } Re8 { [%clk 0:04:09] } 30. Rd2 { [%clk 0:04:09] }) 25. Ke2 { [%eval -0.95] [%clk 0:05:24] } Ng3+?? { Blunder. Rg2+ was best. [%eval 2.27] [%clk 0:03:58] } (25... Rg2+ { [%clk 0:03:58] } 26. Kf3 { [%clk 0:03:58] } Nd2+ { [%clk 0:03:58] } 27. Kf4 { [%clk 0:03:58] } Rc8 { [%clk 0:03:58] } 28. Bb3 { [%clk 0:03:58] } Kg7 { [%clk 0:03:58] } 29. e4 { [%clk 0:03:58] } Re2 { [%clk 0:03:58] } 30. Kg3 { [%clk 0:03:58] } Bg2 { [%clk 0:03:58] } 31. Rxd2 { [%clk 0:03:58] }) 26. Kf2?? { Blunder. Kf3 was best. [%eval 0] [%clk 0:05:15] } (26. Kf3 { [%clk 0:05:15] } Rxd1 { [%clk 0:05:15] } 27. Rxd1 { [%clk 0:05:15] } Ngf5 { [%clk 0:05:15] } 28. Nd7+ { [%clk 0:05:15] } Kg7 { [%clk 0:05:15] } 29. Be5+ { [%clk 0:05:15] } Kh6 { [%clk 0:05:15] } 30. Bf4+ { [%clk 0:05:15] } Kg7 { [%clk 0:05:15] } 31. e4 { [%clk 0:05:15] } Nh4+ { [%clk 0:05:15] }) 26... Rxd1 { [%eval -0.04] [%clk 0:03:42] } 27. Rxd1 { [%eval -0.08] [%clk 0:05:13] } Ne4+ { [%eval -0.06] [%clk 0:03:40] } 28. Kf3 { [%eval -0.07] [%clk 0:04:57] } Ng5+ { [%eval 0] [%clk 0:03:35] } 29. Kf4 { [%eval 0.04] [%clk 0:04:49] } h6 { [%eval 0.39] [%clk 0:03:04] } 30. Bd6 { [%eval 0.46] [%clk 0:04:38] } Rd8?? { Blunder. Be6 was best. [%eval 4.92] [%clk 0:02:55] } (30... Be6 { [%clk 0:02:55] } 31. Bb5 { [%clk 0:02:55] } a6 { [%clk 0:02:55] } 32. Be2 { [%clk 0:02:55] } Ke8 { [%clk 0:02:55] } 33. e4 { [%clk 0:02:55] } Nc6 { [%clk 0:02:55] } 34. Bh5+ { [%clk 0:02:55] } Kd8 { [%clk 0:02:55] } 35. a4 { [%clk 0:02:55] }) 31. Ng6+ { [%eval 4.95] [%clk 0:04:28] } Kg7 { [%eval 4.97] [%clk 0:02:46] } 32. Be5+?! { Inaccuracy. Nxe7 was best. [%eval 3.95] [%clk 0:04:18] } (32. Nxe7 { [%clk 0:04:18] } Rf8+ { [%clk 0:04:18] } 33. Ke5 { [%clk 0:04:18] } Nf3+ { [%clk 0:04:18] } 34. Kd5 { [%clk 0:04:18] } Ng5 { [%clk 0:04:18] } 35. Kd4 { [%clk 0:04:18] } Rd8 { [%clk 0:04:18] } 36. Ke5 { [%clk 0:04:18] } h5 { [%clk 0:04:18] } 37. Kf4 { [%clk 0:04:18] } Kh6 { [%clk 0:04:18] }) 32... Kxg6 { [%eval 3.93] [%clk 0:02:37] } 33. Rxd8 { [%eval 3.81] [%clk 0:04:16] } Ne6+ { [%eval 3.83] [%clk 0:02:32] } 34. Bxe6 { [%eval 3.7] [%clk 0:04:13] } Bxe6 { [%eval 3.44] [%clk 0:02:28] } 35. Re8?! { Inaccuracy. e4 was best. [%eval 2.22] [%clk 0:04:04] } (35. e4 { [%clk 0:04:04] } Kf7 { [%clk 0:04:04] } 36. Bc3 { [%clk 0:04:04] } Nc6 { [%clk 0:04:04] } 37. Rd2 { [%clk 0:04:04] } h5 { [%clk 0:04:04] } 38. Rh2 { [%clk 0:04:04] } Ke7 { [%clk 0:04:04] } 39. a3 { [%clk 0:04:04] } Bg4 { [%clk 0:04:04] } 40. Be1 { [%clk 0:04:04] } Kd6 { [%clk 0:04:04] }) 35... Kf7 { [%eval 2.11] [%clk 0:02:22] } 36. Rh8?? { Blunder. Rb8 was best. [%eval -5.93] [%clk 0:03:51] } (36. Rb8 { [%clk 0:03:51] } Ng6+ { [%clk 0:03:51] } 37. Ke4 { [%clk 0:03:51] } Bd7 { [%clk 0:03:51] } 38. Kd4 { [%clk 0:03:51] } Bc6 { [%clk 0:03:51] } 39. Bd6 { [%clk 0:03:51] } Nh4 { [%clk 0:03:51] } 40. Rf8+ { [%clk 0:03:51] } Ke6 { [%clk 0:03:51] } 41. Bf4 { [%clk 0:03:51] } Nf3+ { [%clk 0:03:51] }) 36... Ng6+ { [%eval -6.02] [%clk 0:02:18] } 37. Ke4 { [%eval -5.8] [%clk 0:03:47] } Nxh8 { [%eval -5.38] [%clk 0:02:06] } 38. Bxh8 { [%eval -5.36] [%clk 0:03:47] } h5?! { Inaccuracy. Bxa2 was best. [%eval -3.77] [%clk 0:02:05] } (38... Bxa2 { [%clk 0:02:05] } 39. Bc3 { [%clk 0:02:05] } h5 { [%clk 0:02:05] } 40. Be1 { [%clk 0:02:05] } Ke7 { [%clk 0:02:05] } 41. Bb4+ { [%clk 0:02:05] } Kd7 { [%clk 0:02:05] } 42. Be1 { [%clk 0:02:05] } Be6 { [%clk 0:02:05] } 43. Ke5 { [%clk 0:02:05] } b6 { [%clk 0:02:05] } 44. e4 { [%clk 0:02:05] }) 39. Be5 { [%eval -3.83] [%clk 0:03:44] } h4 { [%eval -3.83] [%clk 0:02:05] } 40. a4 { [%eval -3.92] [%clk 0:03:40] } h3 { [%eval -3.01] [%clk 0:02:02] } 41. Kf3 { [%eval -3.04] [%clk 0:03:37] } Kg6?? { Blunder. b6 was best. [%eval 0] [%clk 0:01:58] } (41... b6 { [%clk 0:01:58] } 42. e4 { [%clk 0:01:58] } Ke7 { [%clk 0:01:58] } 43. Bb8 { [%clk 0:01:58] } Kd7 { [%clk 0:01:58] } 44. Bxa7 { [%clk 0:01:58] } Kc7 { [%clk 0:01:58] } 45. Kf2 { [%clk 0:01:58] } Kb7 { [%clk 0:01:58] } 46. Bxb6 { [%clk 0:01:58] } Kxb6 { [%clk 0:01:58] } 47. Kg1 { [%clk 0:01:58] }) 42. Kg3 { [%eval -0.06] [%clk 0:03:27] } Kf5 { [%eval 0] [%clk 0:01:55] } 43. Bd4 { [%eval 0] [%clk 0:03:22] } Ke4 { [%eval 0] [%clk 0:01:52] } 44. Bxa7 { [%eval 0] [%clk 0:03:20] } Kd3 { [%eval 0] [%clk 0:01:36] } 45. a5 { [%eval 0] [%clk 0:03:17] } Kc4 { [%eval 0] [%clk 0:01:29] } 46. Bb6 { [%eval 0] [%clk 0:03:00] } Kb5 { [%eval 0] [%clk 0:01:20] } 47. Bd8 { [%eval 0] [%clk 0:02:55] } Kc4 { [%eval 0] [%clk 0:01:13] } 48. e4 { [%eval 0] [%clk 0:02:41] } Kd4 { [%eval 0] [%clk 0:01:08] } 49. e5 { [%eval 0] [%clk 0:02:34] } Kxe5 { [%eval 0] [%clk 0:01:05] } 50. Kh2 { [%eval 0] [%clk 0:02:30] } Kf4 { [%eval 0] [%clk 0:01:02] } 51. Bc7+ { [%eval 0] [%clk 0:02:25] } Kf3 { [%eval 0] [%clk 0:01:00] } 52. Bd6 { [%eval 0] [%clk 0:02:18] } Kf2 { [%eval 0] [%clk 0:00:59] } 53. Be5 { [%eval 0] [%clk 0:02:14] } Ke3 { [%eval 0] [%clk 0:00:58] } 54. Bc7 { [%eval 0] [%clk 0:02:13] } Kd4 { [%eval 0] [%clk 0:00:57] } 55. Bb8 { [%eval 0] [%clk 0:02:11] } Kc5 { [%eval 0] [%clk 0:00:57] } 56. Bc7 { [%eval 0] [%clk 0:02:09] } Kc6 { [%eval 0] [%clk 0:00:57] } 57. Bd8 { [%eval 0] [%clk 0:02:08] } Kd7 { [%eval 0] [%clk 0:00:56] } 58. Bb6 { [%eval 0] [%clk 0:02:07] } Kc6 { [%eval 0] [%clk 0:00:54] } 59. Bf2 { [%eval 0] [%clk 0:01:57] } Kb5 { [%eval 0] [%clk 0:00:50] } 60. Be1 { [%eval 0] [%clk 0:01:56] } Ka6 { [%eval 0] [%clk 0:00:47] } 61. Bd2 { [%eval 0] [%clk 0:01:54] } Kb5 { [%eval 0] [%clk 0:00:46] } 62. Bc3 { [%eval 0] [%clk 0:01:48] } Ka6 { [%eval 0] [%clk 0:00:46] } 63. Bd2 { [%eval 0] [%clk 0:01:41] } Kb5 { [%eval 0] [%clk 0:00:46] } 64. Be1 { [%eval 0] [%clk 0:01:40] } Ka6 { [%eval 0] [%clk 0:00:46] } 65. Bb4 { [%eval 0] [%clk 0:01:37] } Kb5 { [%eval 0] [%clk 0:00:45] } 66. Bc3 { [%eval 0] [%clk 0:01:35] } Kc4 { [%eval 0] [%clk 0:00:45] } 67. Bd2 { [%eval 0] [%clk 0:01:34] } Kd3 { [%eval 0] [%clk 0:00:44] } 68. Be1 { [%eval 0] [%clk 0:01:31] } Ke2 { [%eval 0] [%clk 0:00:43] } 69. Bb4 { [%eval 0] [%clk 0:01:29] } Kd3 { [%eval 0] [%clk 0:00:39] } 70. Be7 { [%eval 0] [%clk 0:01:27] } Kc4 { [%eval 0] [%clk 0:00:39] } 71. Bd8 { [%eval 0] [%clk 0:01:27] } Kb5 { [%eval 0] [%clk 0:00:39] } 72. Bc7 { [%eval 0] [%clk 0:01:25] } Kc6 { [%eval 0] [%clk 0:00:37] } 73. Bb6 { [%eval 0] [%clk 0:01:22] } Kb5 { [%eval 0] [%clk 0:00:35] } 74. Bd8 { [%eval 0] [%clk 0:01:21] } Kc4 { [%eval 0] [%clk 0:00:35] } 75. Bh4 { [%eval 0] [%clk 0:01:16] } Kd5 { [%eval 0] [%clk 0:00:35] } 76. Be1 { [%eval 0] [%clk 0:01:14] } Kc6 { [%eval 0] [%clk 0:00:35] } 77. Kg3 { [%eval 0] [%clk 0:01:13] } Kb5 { [%eval 0] [%clk 0:00:34] } 78. Bd2 { [%eval 0] [%clk 0:01:10] } Kc4 { [%eval 0] [%clk 0:00:34] } 79. Be1① { [%eval 0] [%clk 0:01:09] } Kd3 { [%eval 0] [%clk 0:00:33] } 80. Bb4 { [%eval 0] [%clk 0:00:56] } Ke2 { [%eval 0] [%clk 0:00:33] } 81. Bc3 { [%eval 0] [%clk 0:00:53] } Kd3 { [%eval 0] [%clk 0:00:33] } 82. Bb4 { [%eval 0] [%clk 0:00:52] } Kc4 { [%eval 0] [%clk 0:00:32] } 83. Be1② { [%eval 0] [%clk 0:00:51] } Kb5 { [%eval 0] [%clk 0:00:32] } 84. Bd2 { [%eval 0] [%clk 0:00:49] } Kc4 { [%eval 0] [%clk 0:00:32] } 85. Be1③ { [%eval 0] [%clk 0:00:48] } 1/2-1/2

[White "upland_wildcat"]
[Black "Crescythe"]
[Result "1-0"]
[TimeControl "600+0"]
[ECO "A04"]

1. Nf3 { [%clk 0:09:58] } 1... e6 { [%clk 0:09:58] } { A04 Zukertort Opening: Queen's Gambit Invitation } 2. d3 { [%clk 0:09:43] } 2... d5 { [%clk 0:09:57] } 3. Bd2 { [%clk 0:09:33] } 3... Nf6 { [%clk 0:09:56] } 4. g3 { [%clk 0:09:32] } 4... c5 { [%clk 0:09:55] } 5. Bg2 { [%clk 0:09:26] } 5... Nc6 { [%clk 0:09:54] } 6. c4 { [%clk 0:08:51] } 6... dxc4 { [%clk 0:09:42] } 7. dxc4 { [%clk 0:08:47] } 7... Bd6 { [%clk 0:09:36] } 8. Nc3 { [%clk 0:08:35] } 8... O-O { [%clk 0:09:34] } 9. O-O { [%clk 0:08:27] } 9... b6 { [%clk 0:09:09] } 10. Qc2 { [%clk 0:08:06] } 10... Ba6 { [%clk 0:08:59] } 11. Ng5 { [%clk 0:07:56] } 11... g6 { [%clk 0:08:49] } 12. Bxc6 { [%clk 0:07:45] } 12... Rc8 { [%clk 0:08:33] } 13. Bb5 { [%clk 0:07:29] } 13... Bxb5 { [%clk 0:08:28] } 14. cxb5 { [%clk 0:07:25] } 14... Nd5 { [%clk 0:07:57] } 15. Nxd5 { [%clk 0:06:52] } 15... exd5 { [%clk 0:07:56] } 16. e4 { [%clk 0:06:42] } 16... d4 { [%clk 0:07:37] } 17. f4 { [%clk 0:06:15] } 17... Qd7 { [%clk 0:07:18] } 18. e5 { [%clk 0:06:07] } 18... Be7 { [%clk 0:07:02] } 19. f5 { [%clk 0:06:04] } 19... d3 { [%clk 0:06:36] } 20. Qc3 { [%clk 0:05:47] } 20... Rcd8 { [%clk 0:06:03] } 21. Nf3 { [%clk 0:05:33] } 21... Qxf5 { [%clk 0:05:49] } 22. e6 { [%clk 0:05:17] } 22... Qxe6 { [%clk 0:05:28] } 23. Bh6 { [%clk 0:05:14] } 23... Rfe8 { [%clk 0:05:12] } 24. Qg7# { [%clk 0:05:12] } { White wins. } 1-0

[White "Crescythe"]
[Black "kapilgarai"]
[Result "1-0"]
[TimeControl "600+0"]
[ECO "D21"]

1. d4 { [%eval 0.22] [%clk 0:09:58] } e6 { [%eval 0.43] [%clk 0:09:59] } 2. c4 { [%eval 0.23] [%clk 0:09:57] } d5 { [%eval 0.22] [%clk 0:09:58] } 3. Nf3 { [%eval 0.26] [%clk 0:09:55] } dxc4 { [%eval 0.26] [%clk 0:09:56] } 4. b3?! { Inaccuracy. e3 was best. [%eval -0.8] [%clk 0:09:51] } (4. e3 { [%clk 0:09:51] } a6 { [%clk 0:09:51] } 5. Bxc4 { [%clk 0:09:51] } c5 { [%clk 0:09:51] } 6. Bb3 { [%clk 0:09:51] } Nf6 { [%clk 0:09:51] } 7. Nc3 { [%clk 0:09:51] } b5 { [%clk 0:09:51] } 8. e4 { [%clk 0:09:51] } cxd4 { [%clk 0:09:51] } 9. Nxd4 { [%clk 0:09:51] } Bc5 { [%clk 0:09:51] }) 4... cxb3 { [%eval -0.95] [%clk 0:09:55] } 5. axb3 { [%eval -1.02] [%clk 0:09:49] } Bb4+ { [%eval -0.91] [%clk 0:09:52] } 6. Bd2 { [%eval -0.87] [%clk 0:09:41] } Bxd2+ { [%eval -0.57] [%clk 0:09:50] } 7. Nbxd2 { [%eval -0.77] [%clk 0:09:36] } Nc6 { [%eval -0.8] [%clk 0:09:47] } 8. Nc4 { [%eval -0.84] [%clk 0:09:34] } Nge7 { [%eval -0.75] [%clk 0:09:40] } 9. e3 { [%eval -0.73] [%clk 0:09:31] } O-O { [%eval -0.81] [%clk 0:09:39] } 10. Be2 { [%eval -0.99] [%clk 0:09:29] } a5 { [%eval -0.95] [%clk 0:09:27] } 11. O-O { [%eval -0.99] [%clk 0:09:24] } Nf5?! { Inaccuracy. b6 was best. [%eval 0.09] [%clk 0:09:17] } (11... b6 { [%clk 0:09:17] } 12. Nfe5 { [%clk 0:09:17] } Nb4 { [%clk 0:09:17] } 13. Bf3 { [%clk 0:09:17] } Ned5 { [%clk 0:09:17] } 14. Nd3 { [%clk 0:09:17] } Rb8 { [%clk 0:09:17] } 15. Nce5 { [%clk 0:09:17] } Qd6 { [%clk 0:09:17] } 16. Qd2 { [%clk 0:09:17] } Nxd3 { [%clk 0:09:17] } 17. Nxd3 { [%clk 0:09:17] }) 12. Qc2? { Mistake. Nfe5 was best. [%eval -1.2] [%clk 0:09:08] } (12. Nfe5 { [%clk 0:09:08] } Bd7 { [%clk 0:09:08] } 13. Bf3 { [%clk 0:09:08] } Nxe5 { [%clk 0:09:08] } 14. dxe5 { [%clk 0:09:08] } Bb5 { [%clk 0:09:08] } 15. Bxb7 { [%clk 0:09:08] } Rb8 { [%clk 0:09:08] } 16. Be4 { [%clk 0:09:08] } a4 { [%clk 0:09:08] } 17. Qc2 { [%clk 0:09:08] } axb3 { [%clk 0:09:08] }) 12... b5?? { Blunder. Nb4 was best. [%eval 1.28] [%clk 0:09:07] } (12... Nb4 { [%clk 0:09:07] } 13. Qe4 { [%clk 0:09:07] } Nd6 { [%clk 0:09:07] } 14. Qg4 { [%clk 0:09:07] } b6 { [%clk 0:09:07] } 15. h4 { [%clk 0:09:07] } Bb7 { [%clk 0:09:07] } 16. Nfe5 { [%clk 0:09:07] } Ne4 { [%clk 0:09:07] } 17. Rac1 { [%clk 0:09:07] } f5 { [%clk 0:09:07] } 18. Qh3 { [%clk 0:09:07] }) 13. Nce5? { Mistake. Nxa5 was best. [%eval 0.08] [%clk 0:08:58] } (13. Nxa5 { [%clk 0:08:58] } Nxa5 { [%clk 0:08:58] } 14. b4 { [%clk 0:08:58] } c6 { [%clk 0:08:58] } 15. Qc3 { [%clk 0:08:58] } Qd6 { [%clk 0:08:58] } 16. Ne5 { [%clk 0:08:58] } Ne7 { [%clk 0:08:58] } 17. Rxa5 { [%clk 0:08:58] } Rxa5 { [%clk 0:08:58] } 18. bxa5 { [%clk 0:08:58] } Ba6 { [%clk 0:08:58] }) 13... Nxe5?! { Inaccuracy. Nb4 was best. [%eval 1.04] [%clk 0:09:04] } (13... Nb4 { [%clk 0:09:04] } 14. Qc5 { [%clk 0:09:04] } Nd6 { [%clk 0:09:04] } 15. Rfc1 { [%clk 0:09:04] } c6 { [%clk 0:09:04] } 16. Qc3 { [%clk 0:09:04] } Bb7 { [%clk 0:09:04] } 17. Nd3 { [%clk 0:09:04] } Ne4 { [%clk 0:09:04] } 18. Qe1 { [%clk 0:09:04] } Nxd3 { [%clk 0:09:04] } 19. Bxd3 { [%clk 0:09:04] }) 14. Nxe5 { [%eval 0.95] [%clk 0:08:55] } Qg5?? { Blunder. Bb7 was best. [%eval 2.98] [%clk 0:08:53] } (14... Bb7 { [%clk 0:08:53] } 15. Bxb5 { [%clk 0:08:53] } Qd5 { [%clk 0:08:53] } 16. Bc6 { [%clk 0:08:53] } Bxc6 { [%clk 0:08:53] } 17. Nxc6 { [%clk 0:08:53] } Rfe8 { [%clk 0:08:53] } 18. Ra4 { [%clk 0:08:53] } Ne7 { [%clk 0:08:53] } 19. Nxe7+ { [%clk 0:08:53] } Rxe7 { [%clk 0:08:53] } 20. Rfa1 { [%clk 0:08:53] }) 15. Bxb5? { Mistake. Qxc7 was best. [%eval 1.4] [%clk 0:08:26] } (15. Qxc7 { [%clk 0:08:26] } Nh4 { [%clk 0:08:26] } 16. g3 { [%clk 0:08:26] } Ng6 { [%clk 0:08:26] } 17. Rfd1 { [%clk 0:08:26] } h5 { [%clk 0:08:26] } 18. Bd3 { [%clk 0:08:26] } a4 { [%clk 0:08:26] } 19. Bxb5 { [%clk 0:08:26] } Nxe5 { [%clk 0:08:26] } 20. dxe5 { [%clk 0:08:26] } Ba6 { [%clk 0:08:26] }) 15... Bb7 { [%eval 1.48] [%clk 0:08:46] } 16. g3?! { Inaccuracy. Bc6 was best. [%eval 0.39] [%clk 0:08:06] } (16. Bc6 { [%clk 0:08:06] } Bxc6 { [%clk 0:08:06] } 17. Qxc6 { [%clk 0:08:06] } Nh4 { [%clk 0:08:06] } 18. Rfc1 { [%clk 0:08:06] } Ra6 { [%clk 0:08:06] } 19. Qe4 { [%clk 0:08:06] } f5 { [%clk 0:08:06] } 20. f4 { [%clk 0:08:06] } fxe4 { [%clk 0:08:06] } 21. fxg5 { [%clk 0:08:06] } Raa8 { [%clk 0:08:06] }) 16... f6 { [%eval 0.5] [%clk 0:08:37] } 17. Nd7? { Mistake. Bc6 was best. [%eval -0.64] [%clk 0:07:56] } (17. Bc6 { [%clk 0:07:56] } fxe5 { [%clk 0:07:56] } 18. Bxb7 { [%clk 0:07:56] } Rab8 { [%clk 0:07:56] } 19. Ba6 { [%clk 0:07:56] } exd4 { [%clk 0:07:56] } 20. e4 { [%clk 0:07:56] } Nh6 { [%clk 0:07:56] } 21. Qxc7 { [%clk 0:07:56] } Ng4 { [%clk 0:07:56] } 22. Bc4 { [%clk 0:07:56] } Kh8 { [%clk 0:07:56] }) 17... Rfd8?? { Blunder. Nxe3 was best. [%eval 1.93] [%clk 0:08:31] } (17... Nxe3 { [%clk 0:08:31] } 18. fxe3 { [%clk 0:08:31] } Qxb5 { [%clk 0:08:31] } 19. Nc5 { [%clk 0:08:31] } Bc6 { [%clk 0:08:31] } 20. Rfc1 { [%clk 0:08:31] } Rfe8 { [%clk 0:08:31] } 21. Qd3 { [%clk 0:08:31] } Qb8 { [%clk 0:08:31] } 22. Qc3 { [%clk 0:08:31] } Qd8 { [%clk 0:08:31] } 23. Nd3 { [%clk 0:08:31] }) 18. Qxc7?? { Blunder. Bc6 was best. [%eval 0.22] [%clk 0:07:38] } (18. Bc6 { [%clk 0:07:38] } Bxc6 { [%clk 0:07:38] } 19. Qxc6 { [%clk 0:07:38] } Nd6 { [%clk 0:07:38] } 20. Qxc7 { [%clk 0:07:38] } Nf7 { [%clk 0:07:38] } 21. Rfc1 { [%clk 0:07:38] } h5 { [%clk 0:07:38] } 22. h4 { [%clk 0:07:38] } Qb5 { [%clk 0:07:38] } 23. Rc6 { [%clk 0:07:38] } Qxb3 { [%clk 0:07:38] }) 18... Be4?? { Blunder. Nxd4 was best. [%eval 3.17] [%clk 0:08:10] } (18... Nxd4 { [%clk 0:08:10] } 19. Qxb7 { [%clk 0:08:10] } Qxb5 { [%clk 0:08:10] } 20. Qxb5 { [%clk 0:08:10] } Nxb5 { [%clk 0:08:10] } 21. Nc5 { [%clk 0:08:10] } e5 { [%clk 0:08:10] } 22. Nb7 { [%clk 0:08:10] } Rdb8 { [%clk 0:08:10] } 23. Rxa5 { [%clk 0:08:10] } Nc3 { [%clk 0:08:10] } 24. Rfa1 { [%clk 0:08:10] }) 19. Bc4? { Mistake. Nc5 was best. [%eval 1.63] [%clk 0:07:17] } (19. Nc5 { [%clk 0:07:17] } Bd5 { [%clk 0:07:17] } 20. Bc4 { [%clk 0:07:17] } Nh4 { [%clk 0:07:17] } 21. Bxd5 { [%clk 0:07:17] } exd5 { [%clk 0:07:17] } 22. Ne6 { [%clk 0:07:17] } Nf3+ { [%clk 0:07:17] } 23. Kg2 { [%clk 0:07:17] } Nh4+ { [%clk 0:07:17] } 24. Kh1 { [%clk 0:07:17] } Qg4 { [%clk 0:07:17] }) 19... Rdc8?? { Blunder. Nh4 was best. [%eval 3.87] [%clk 0:06:28] } (19... Nh4 { [%clk 0:06:28] } 20. Bxe6+ { [%clk 0:06:28] } Kh8 { [%clk 0:06:28] } 21. Nc5 { [%clk 0:06:28] } Nf3+ { [%clk 0:06:28] } 22. Kh1 { [%clk 0:06:28] } Qg6 { [%clk 0:06:28] } 23. Qf4 { [%clk 0:06:28] } Nxd4+ { [%clk 0:06:28] } 24. f3 { [%clk 0:06:28] } Nxe6 { [%clk 0:06:28] } 25. Nxe6 { [%clk 0:06:28] }) 20. Bxe6+ { [%eval 3.44] [%clk 0:06:56] } Kh8 { [%eval 3.59] [%clk 0:06:18] } 21. Qb7?? { Blunder. Qf4 was best. [%eval -7.57] [%clk 0:06:32] } (21. Qf4 { [%clk 0:06:32] } Qxf4 { [%clk 0:06:32] } 22. gxf4 { [%clk 0:06:32] } Nh4 { [%clk 0:06:32] } 23. Rfc1 { [%clk 0:06:32] } Nf3+ { [%clk 0:06:32] } 24. Kf1 { [%clk 0:06:32] } Nxh2+ { [%clk 0:06:32] } 25. Ke2 { [%clk 0:06:32] } Rxc1 { [%clk 0:06:32] } 26. Rxc1 { [%clk 0:06:32] } h5 { [%clk 0:06:32] }) 21... h6?? { Blunder. Bxb7 was best. [%eval 9.02] [%clk 0:06:14] } (21... Bxb7 { [%clk 0:06:14] } 22. d5 { [%clk 0:06:14] } Nh4 { [%clk 0:06:14] } 23. f4 { [%clk 0:06:14] } Qg6 { [%clk 0:06:14] } 24. Rf2 { [%clk 0:06:14] } Re8 { [%clk 0:06:14] } 25. Nc5 { [%clk 0:06:14] } Nf3+ { [%clk 0:06:14] } 26. Kg2 { [%clk 0:06:14] }) 22. Qxe4 { [%eval 8.67] [%clk 0:06:28] } Ne7 { [%eval 9.15] [%clk 0:06:00] } 23. b4 { [%eval 9.07] [%clk 0:05:50] } a4 { [%eval 9.26] [%clk 0:05:52] } 24. b5 { [%eval 9.3] [%clk 0:05:42] } Qxb5 { [%eval 8.85] [%clk 0:05:41] } 25. Rfb1 { [%eval 8.16] [%clk 0:05:20] } Qc6 { [%eval 8.13] [%clk 0:05:04] } 26. Qxc6 { [%eval 8.07] [%clk 0:05:02] } Nxc6 { [%eval 9.18] [%clk 0:05:01] } 27. Bd5 { [%eval 7.94] [%clk 0:04:53] } a3 { [%eval 8.61] [%clk 0:04:54] } 28. Be4 { [%eval 7.86] [%clk 0:04:35] } a2 { [%eval 8.31] [%clk 0:04:49] } 29. Rb6 { [%eval 8.05] [%clk 0:04:23] } Rc7 { [%eval 9.27] [%clk 0:04:20] } 30. Bxc6 { [%eval 9.12] [%clk 0:04:08] } Ra3? { Checkmate is now unavoidable. Rd8 was best. [%eval #9] [%clk 0:04:13] } (30... Rd8 { [%clk 0:04:13] } 31. Nb8 { [%clk 0:04:13] } Rcc8 { [%clk 0:04:13] } 32. Na6 { [%clk 0:04:13] } f5 { [%clk 0:04:13] } 33. Rxa2 { [%clk 0:04:13] } Rd6 { [%clk 0:04:13] } 34. d5 { [%clk 0:04:13] } Rf6 { [%clk 0:04:13] } 35. Rb1 { [%clk 0:04:13] } g5 { [%clk 0:04:13] } 36. Ra5 { [%clk 0:04:13] }) 31. Nc5? { Lost forced checkmate sequence. Rb8+ was best. [%eval 8.95] [%clk 0:03:46] } (31. Rb8+ { [%clk 0:03:46] } Kh7 { [%clk 0:03:46] } 32. Nf8+ { [%clk 0:03:46] } Kg8 { [%clk 0:03:46] } 33. Bd5+ { [%clk 0:03:46] } Kh8 { [%clk 0:03:46] } 34. Ng6+ { [%clk 0:03:46] } Kh7 { [%clk 0:03:46] } 35. Be4 { [%clk 0:03:46] } Ra8 { [%clk 0:03:46] } 36. Rxa8 { [%clk 0:03:46] } Rc8 { [%clk 0:03:46] }) 31... Kh7 { [%eval 9.63] [%clk 0:04:05] } 32. Be4+ { [%eval 9.62] [%clk 0:03:38] } Kg8 { [%eval 9.66] [%clk 0:04:04] } 33. Rb8+ { [%eval 9.7] [%clk 0:03:27] } Kf7 { [%eval 9.61] [%clk 0:04:02] } 34. Nd3 { [%eval 9.02] [%clk 0:03:02] } Ke6 { [%eval 9.97] [%clk 0:03:49] } 35. Nb4 { [%eval 9.7] [%clk 0:02:36] } f5 { [%eval 9.59] [%clk 0:03:36] } 36. Bd5+ { [%eval 9.55] [%clk 0:02:22] } Kd6 { [%eval 9.58] [%clk 0:03:32] } 37. Bxa2 { [%eval 9.56] [%clk 0:02:04] } g5 { [%eval 11.15] [%clk 0:03:08] } 38. Rb6+ { [%eval 11.24] [%clk 0:01:57] } Kd7?! { Checkmate is now unavoidable. Ke7 was best. [%eval #8] [%clk 0:03:03] } (38... Ke7 { [%clk 0:03:03] } 39. Nd5+ { [%clk 0:03:03] } Kd7 { [%clk 0:03:03] } 40. Nxc7 { [%clk 0:03:03] } h5 { [%clk 0:03:03] } 41. Ne6 { [%clk 0:03:03] } Ra5 { [%clk 0:03:03] } 42. Rc1 { [%clk 0:03:03] } Ra7 { [%clk 0:03:03] } 43. d5 { [%clk 0:03:03] } h4 { [%clk 0:03:03] } 44. Nc5+ { [%clk 0:03:03] }) 39. Rxh6? { Lost forced checkmate sequence. Be6+ was best. [%eval 9.83] [%clk 0:01:56] } (39. Be6+ { [%clk 0:01:56] } Ke8 { [%clk 0:01:56] } 40. Rxa3 { [%clk 0:01:56] } Kf8 { [%clk 0:01:56] } 41. Nd5 { [%clk 0:01:56] } Kg7 { [%clk 0:01:56] } 42. Nxc7 { [%clk 0:01:56] } Kg6 { [%clk 0:01:56] } 43. Bc4+ { [%clk 0:01:56] } Kg7 { [%clk 0:01:56] } 44. Nd5 { [%clk 0:01:56] } g4 { [%clk 0:01:56] }) 39... Kc8? { Checkmate is now unavoidable. Ke8 was best. [%eval #8] [%clk 0:02:56] } (39... Ke8 { [%clk 0:02:56] } 40. Ra6 { [%clk 0:02:56] } Rxa6 { [%clk 0:02:56] } 41. Nxa6 { [%clk 0:02:56] } Ra7 { [%clk 0:02:56] } 42. Bc4 { [%clk 0:02:56] } Kf8 { [%clk 0:02:56] }) 40. Nd5?! { Lost forced checkmate sequence. Be6+ was best. [%eval 10.59] [%clk 0:01:53] } (40. Be6+ { [%clk 0:01:53] } Kb7 { [%clk 0:01:53] } 41. Rxa3 { [%clk 0:01:53] } Rc1+ { [%clk 0:01:53] } 42. Kg2 { [%clk 0:01:53] } Kb8 { [%clk 0:01:53] } 43. Bd5 { [%clk 0:01:53] } Ra1 { [%clk 0:01:53] } 44. Rxa1 { [%clk 0:01:53] } f4 { [%clk 0:01:53] } 45. Ra8+ { [%clk 0:01:53] } Kc7 { [%clk 0:01:53] }) 40... Rc2 { [%eval 10.15] [%clk 0:02:52] } 41. Ne7+ { [%eval 9.31] [%clk 0:01:42] } Kd7 { [%eval 10.92] [%clk 0:02:51] } 42. Nxf5 { [%eval 9.83] [%clk 0:01:40] } Rcxa2 { [%eval 10.48] [%clk 0:02:50] } 43. Rxa2 { [%eval 9.53] [%clk 0:01:36] } Rxa2 { [%eval 9.48] [%clk 0:02:49] } 44. h4 { [%eval 8.96] [%clk 0:01:33] } gxh4 { [%eval 9.83] [%clk 0:02:48] } 45. gxh4 { [%eval 9.15] [%clk 0:01:32] } Ra1+ { [%eval 10.64] [%clk 0:02:46] } 46. Kg2 { [%eval 10.06] [%clk 0:01:31] } Ra5 { [%eval 9.99] [%clk 0:02:45] } 47. Ng3 { [%eval 9.56] [%clk 0:01:26] } Ke7 { [%eval 9.76] [%clk 0:02:44] } 48. Rg6 { [%eval 8.52] [%clk 0:01:23] } Kf7 { [%eval 9.22] [%clk 0:02:41] } 49. h5 { [%eval 9.02] [%clk 0:01:23] } Kf8 { [%eval 16.67] [%clk 0:02:32] } 50. h6 { [%eval 8.77] [%clk 0:01:20] } Ra7 { [%eval 16.98] [%clk 0:02:27] } 51. Nf5 { [%eval 15.36] [%clk 0:01:15] } Rh7 { [%eval 22.99] [%clk 0:02:24] } 52. d5 { [%eval 9.59] [%clk 0:01:04] } Kf7 { [%eval 13.33] [%clk 0:02:22] } 53. Rc6 { [%eval 10.18] [%clk 0:00:58] } Ke8?! { Checkmate is now unavoidable. Rh8 was best. [%eval #12] [%clk 0:02:14] } (53... Rh8 { [%clk 0:02:14] } 54. e4 { [%clk 0:02:14] } Rg8+ { [%clk 0:02:14] } 55. Kf3 { [%clk 0:02:14] } Rg5 { [%clk 0:02:14] } 56. Rc7+ { [%clk 0:02:14] } Ke8 { [%clk 0:02:14] } 57. h7 { [%clk 0:02:14] } Rh5 { [%clk 0:02:14] } 58. d6 { [%clk 0:02:14] } Kd8 { [%clk 0:02:14] } 59. Rf7 { [%clk 0:02:14] }) 54. d6 { [%eval 16.56] [%clk 0:00:57] } Kd7?! { Checkmate is now unavoidable. Rd7 was best. [%eval #7] [%clk 0:02:13] } (54... Rd7 { [%clk 0:02:13] } 55. Rc8+ { [%clk 0:02:13] } Kf7 { [%clk 0:02:13] } 56. h7 { [%clk 0:02:13] } Ke6 { [%clk 0:02:13] } 57. h8=Q { [%clk 0:02:13] } Rb7 { [%clk 0:02:13] } 58. e4 { [%clk 0:02:13] } Rg7+ { [%clk 0:02:13] } 59. Nxg7+ { [%clk 0:02:13] } Kf6 { [%clk 0:02:13] } 60. d7 { [%clk 0:02:13] }) 55. Ra6? { Lost forced checkmate sequence. Rc7+ was best. [%eval 8.97] [%clk 0:00:54] } (55. Rc7+ { [%clk 0:00:54] } Ke6 { [%clk 0:00:54] } 56. Rxh7 { [%clk 0:00:54] } Kxf5 { [%clk 0:00:54] } 57. d7 { [%clk 0:00:54] } Kg5 { [%clk 0:00:54] } 58. d8=Q+ { [%clk 0:00:54] } Kg6 { [%clk 0:00:54] } 59. f4 { [%clk 0:00:54] } Kf5 { [%clk 0:00:54] } 60. Qd7+ { [%clk 0:00:54] } Kf6 { [%clk 0:00:54] }) 55... Kd8 { [%eval 19.62] [%clk 0:02:08] } 56. e4 { [%eval 8.33] [%clk 0:00:52] } Ke8? { Checkmate is now unavoidable. Kc8 was best. [%eval #8] [%clk 0:02:05] } (56... Kc8 { [%clk 0:02:05] } 57. Rc6+ { [%clk 0:02:05] } Kb7 { [%clk 0:02:05] } 58. Rc7+ { [%clk 0:02:05] } Rxc7 { [%clk 0:02:05] } 59. dxc7 { [%clk 0:02:05] } Kxc7 { [%clk 0:02:05] }) 57. e5 { [%eval #9] [%clk 0:00:50] } Kd8 { [%eval #9] [%clk 0:02:04] } 58. e6 { [%eval #8] [%clk 0:00:48] } Kc8 { [%eval #8] [%clk 0:01:58] } 59. e7 { [%eval #7] [%clk 0:00:44] } Kd7 { [%eval #7] [%clk 0:01:56] } 60. Ra8 { [%eval #6] [%clk 0:00:37] } Rxe7 { [%eval #6] [%clk 0:01:39] } 61. Nxe7 { [%eval #6] [%clk 0:00:35] } Kxd6 { [%eval #6] [%clk 0:01:38] } 62. h7 { [%eval #5] [%clk 0:00:34] } Kxe7 { [%eval #5] [%clk 0:01:37] } 63. h8=Q { [%eval #5] [%clk 0:00:32] } Ke6 { [%eval #4] [%clk 0:01:36] } 64. Qh5 { [%eval #4] [%clk 0:00:29] } Kd6 { [%eval #4] [%clk 0:01:35] } 65. Ra6+ { [%eval #3] [%clk 0:00:28] } Ke7 { [%eval #2] [%clk 0:01:34] } 66. Qh7+ { [%eval #1] [%clk 0:00:27] } Kf8 { [%eval #1] [%clk 0:01:32] } 67. Ra8# { [%clk 0:00:26] } 1-0

[White "mitchweksler"]
[Black "Crescythe"]
[Result "0-1"]
[TimeControl "180+2"]
[ECO "C02"]

1. e4 { [%eval 0.29] [%clk 0:03:00] } e6 { [%eval 0.42] [%clk 0:03:01] } 2. d4 { [%eval 0.42] [%clk 0:03:01] } d5 { [%eval 0.46] [%clk 0:03:02] } 3. e5 { [%eval 0.18] [%clk 0:03:00] } Ne7 { [%eval 0.37] [%clk 0:03:04] } 4. Nf3 { [%eval 0.36] [%clk 0:03:00] } Nf5 { [%eval 0.52] [%clk 0:03:05] } 5. Nc3 { [%eval 0.31] [%clk 0:02:54] } c5 { [%eval 0.39] [%clk 0:03:06] } 6. Bb5+?! { Inaccuracy. dxc5 was best. [%eval -0.27] [%clk 0:02:50] } (6. dxc5 { [%clk 0:02:50] } Bxc5 { [%clk 0:02:50] } 7. Bd3 { [%clk 0:02:50] } Nc6 { [%clk 0:02:50] } 8. Bg5 { [%clk 0:02:50] } Be7 { [%clk 0:02:50] } 9. h4 { [%clk 0:02:50] } h6 { [%clk 0:02:50] } 10. Bf4 { [%clk 0:02:50] } O-O { [%clk 0:02:50] } 11. Bxf5 { [%clk 0:02:50] } exf5 { [%clk 0:02:50] }) 6... Bd7 { [%eval -0.32] [%clk 0:03:05] } 7. dxc5 { [%eval -0.7] [%clk 0:02:47] } Bxc5 { [%eval -0.22] [%clk 0:03:05] } 8. Bg5? { Mistake. Bd3 was best. [%eval -1.65] [%clk 0:02:40] } (8. Bd3 { [%clk 0:02:40] } Nd4 { [%clk 0:02:40] } 9. O-O { [%clk 0:02:40] } Nbc6 { [%clk 0:02:40] } 10. Re1 { [%clk 0:02:40] } Nxf3+ { [%clk 0:02:40] } 11. Qxf3 { [%clk 0:02:40] } Qh4 { [%clk 0:02:40] } 12. Bf4 { [%clk 0:02:40] } Nd4 { [%clk 0:02:40] } 13. Qg3 { [%clk 0:02:40] } Qxg3 { [%clk 0:02:40] }) 8... Qb6?! { Inaccuracy. Bxf2+ was best. [%eval -1.04] [%clk 0:02:55] } (8... Bxf2+ { [%clk 0:02:55] } 9. Kxf2 { [%clk 0:02:55] } Qb6+ { [%clk 0:02:55] } 10. Nd4 { [%clk 0:02:55] } Qxd4+ { [%clk 0:02:55] } 11. Qxd4 { [%clk 0:02:55] } Nxd4 { [%clk 0:02:55] } 12. Bd3 { [%clk 0:02:55] } Na6 { [%clk 0:02:55] } 13. Rhe1 { [%clk 0:02:55] } h6 { [%clk 0:02:55] } 14. Bd2 { [%clk 0:02:55] }) 9. Bxd7+ { [%eval -1.02] [%clk 0:02:37] } Nxd7 { [%eval -1.09] [%clk 0:02:53] } 10. O-O { [%eval -1.18] [%clk 0:02:20] } O-O?! { Inaccuracy. Qxb2 was best. [%eval -0.29] [%clk 0:02:51] } (10... Qxb2 { [%clk 0:02:51] } 11. Qd3 { [%clk 0:02:51] } h6 { [%clk 0:02:51] } 12. Bd2 { [%clk 0:02:51] } Qa3 { [%clk 0:02:51] } 13. Nb5 { [%clk 0:02:51] } Qxd3 { [%clk 0:02:51] } 14. cxd3 { [%clk 0:02:51] } O-O { [%clk 0:02:51] } 15. g4 { [%clk 0:02:51] } Ne7 { [%clk 0:02:51] } 16. d4 { [%clk 0:02:51] }) 11. Na4 { [%eval -0.27] [%clk 0:02:15] } Qa5?! { Inaccuracy. Qc7 was best. [%eval 0.3] [%clk 0:02:37] } (11... Qc7 { [%clk 0:02:37] } 12. Nxc5 { [%clk 0:02:37] } Qxc5 { [%clk 0:02:37] } 13. Re1 { [%clk 0:02:37] } a5 { [%clk 0:02:37] } 14. c3 { [%clk 0:02:37] } Rfc8 { [%clk 0:02:37] } 15. Nd4 { [%clk 0:02:37] } Nxd4 { [%clk 0:02:37] } 16. cxd4 { [%clk 0:02:37] } Qc2 { [%clk 0:02:37] } 17. Rc1 { [%clk 0:02:37] }) 12. b3?! { Inaccuracy. c4 was best. [%eval -0.71] [%clk 0:02:12] } (12. c4 { [%clk 0:02:12] } Be7 { [%clk 0:02:12] } 13. cxd5 { [%clk 0:02:12] } Qxd5 { [%clk 0:02:12] } 14. Qxd5 { [%clk 0:02:12] } exd5 { [%clk 0:02:12] } 15. Bxe7 { [%clk 0:02:12] } Nxe7 { [%clk 0:02:12] } 16. Nc3 { [%clk 0:02:12] } Rfd8 { [%clk 0:02:12] } 17. Rad1 { [%clk 0:02:12] } Nc5 { [%clk 0:02:12] }) 12... h6 { [%eval -0.51] [%clk 0:02:24] } 13. Bd2 { [%eval -0.5] [%clk 0:02:05] } Qb5 { [%eval -0.34] [%clk 0:02:20] } 14. Nxc5 { [%eval -0.32] [%clk 0:01:53] } Nxc5 { [%eval 0] [%clk 0:02:20] } 15. a4 { [%eval -0.27] [%clk 0:01:49] } Qb6 { [%eval -0.2] [%clk 0:02:10] } 16. Be3? { Mistake. a5 was best. [%eval -1.37] [%clk 0:01:35] } (16. a5 { [%clk 0:01:35] } Qc7 { [%clk 0:01:35] } 17. Qe2 { [%clk 0:01:35] } Rfc8 { [%clk 0:01:35] } 18. Rfc1 { [%clk 0:01:35] } b6 { [%clk 0:01:35] } 19. h3 { [%clk 0:01:35] } a6 { [%clk 0:01:35] } 20. axb6 { [%clk 0:01:35] } Qxb6 { [%clk 0:01:35] } 21. Ba5 { [%clk 0:01:35] } Qb7 { [%clk 0:01:35] }) 16... Qc6? { Mistake. Nxe3 was best. [%eval 0] [%clk 0:02:03] } (16... Nxe3 { [%clk 0:02:03] } 17. fxe3 { [%clk 0:02:03] } Ne4 { [%clk 0:02:03] } 18. Qd4 { [%clk 0:02:03] } Qxd4 { [%clk 0:02:03] } 19. exd4 { [%clk 0:02:03] } Rac8 { [%clk 0:02:03] } 20. Ne1 { [%clk 0:02:03] } Nc3 { [%clk 0:02:03] } 21. Rf2 { [%clk 0:02:03] } h5 { [%clk 0:02:03] } 22. Kf1 { [%clk 0:02:03] }) 17. Bxc5?! { Inaccuracy. Nd4 was best. [%eval -0.62] [%clk 0:01:29] } (17. Nd4 { [%clk 0:01:29] } Nxd4 { [%clk 0:01:29] } 18. Bxd4 { [%clk 0:01:29] } Rfc8 { [%clk 0:01:29] } 19. Re1 { [%clk 0:01:29] } b5 { [%clk 0:01:29] } 20. axb5 { [%clk 0:01:29] } Qxb5 { [%clk 0:01:29] } 21. Re3 { [%clk 0:01:29] } a5 { [%clk 0:01:29] } 22. h4 { [%clk 0:01:29] } Qb4 { [%clk 0:01:29] }) 17... Qxc5 { [%eval -0.58] [%clk 0:02:03] } 18. Qd3 { [%eval -0.81] [%clk 0:01:24] } Rac8 { [%eval -0.87] [%clk 0:02:01] } 19. Rac1 { [%eval -0.85] [%clk 0:01:18] } a5 { [%eval -0.35] [%clk 0:01:44] } 20. Rfd1 { [%eval -0.35] [%clk 0:01:02] } b6 { [%eval 0] [%clk 0:01:38] } 21. Nd4 { [%eval -0.35] [%clk 0:01:00] } Nxd4 { [%eval -0.17] [%clk 0:01:33] } 22. Qxd4 { [%eval -0.38] [%clk 0:01:00] } Qa3 { [%eval 0.01] [%clk 0:01:24] } 23. Qxb6 { [%eval 0.04] [%clk 0:00:50] } f6?? { Blunder. Qc5 was best. [%eval 7.45] [%clk 0:01:14] } (23... Qc5 { [%clk 0:01:14] } 24. Qxc5 { [%clk 0:01:14] } Rxc5 { [%clk 0:01:14] } 25. Rd3 { [%clk 0:01:14] } Rfc8 { [%clk 0:01:14] } 26. c4 { [%clk 0:01:14] } dxc4 { [%clk 0:01:14] } 27. Rdc3 { [%clk 0:01:14] } Rxe5 { [%clk 0:01:14] } 28. Rxc4 { [%clk 0:01:14] } Rxc4 { [%clk 0:01:14] } 29. bxc4 { [%clk 0:01:14] }) 24. Qxe6+ { [%eval 7.56] [%clk 0:00:47] } Kh8 { [%eval 7.45] [%clk 0:01:11] } 25. exf6 { [%eval 7.25] [%clk 0:00:40] } Rxf6 { [%eval 8.88] [%clk 0:01:11] } 26. Qxc8+ { [%eval 8.94] [%clk 0:00:40] } Kh7 { [%eval 8.89] [%clk 0:01:10] } 27. Qg4 { [%eval 8.93] [%clk 0:00:25] } Qc5 { [%eval 8.96] [%clk 0:01:07] } 28. h3 { [%eval 8.2] [%clk 0:00:19] } Qxf2+ { [%eval 8.2] [%clk 0:01:06] } 29. Kh2 { [%eval 7.89] [%clk 0:00:18] } g6 { [%eval 9.92] [%clk 0:01:00] } 30. Rxd5 { [%eval 9.66] [%clk 0:00:16] } h5 { [%eval 9.97] [%clk 0:00:59] } 31. Rd7+ { [%eval 9.54] [%clk 0:00:10] } Kh6 { [%eval 9.81] [%clk 0:00:58] } 32. Qg3 { [%eval 9.35] [%clk 0:00:08] } Qf5 { [%eval 9.49] [%clk 0:00:47] } 33. Rd8 { [%eval 9.42] [%clk 0:00:05] } g5 { [%eval 10.5] [%clk 0:00:42] } 34. Rh8+ { [%eval 10.21] [%clk 0:00:05] } Kg6 { [%eval 10.81] [%clk 0:00:43] } 35. Rg8+ { [%eval 10.34] [%clk 0:00:05] } Kh6?! { Checkmate is now unavoidable. Kf7 was best. [%eval #11] [%clk 0:00:44] } (35... Kf7 { [%clk 0:00:44] } 36. Rxg5 { [%clk 0:00:44] } Qf4 { [%clk 0:00:44] } 37. Qxf4 { [%clk 0:00:44] } Rxf4 { [%clk 0:00:44] } 38. Rxh5 { [%clk 0:00:44] } Kg6 { [%clk 0:00:44] } 39. Rb5 { [%clk 0:00:44] } Rf5 { [%clk 0:00:44] } 40. c4 { [%clk 0:00:44] } Rf4 { [%clk 0:00:44] } 41. Rd1 { [%clk 0:00:44] }) 36. Qc7? { Lost forced checkmate sequence. Rf1 was best. [%eval 9.1] [%clk 0:00:02] } (36. Rf1 { [%clk 0:00:02] } Kh7 { [%clk 0:00:02] } 37. Rxf5 { [%clk 0:00:02] } Rxf5 { [%clk 0:00:02] } 38. Rxg5 { [%clk 0:00:02] } Rxg5 { [%clk 0:00:02] } 39. Qxg5 { [%clk 0:00:02] } Kh8 { [%clk 0:00:02] } 40. c4 { [%clk 0:00:02] } Kh7 { [%clk 0:00:02] } 41. Qf6 { [%clk 0:00:02] } Kg8 { [%clk 0:00:02] }) 36... Qf4+ { [%eval 9.36] [%clk 0:00:40] } 37. g3?? { Checkmate is now unavoidable. Qxf4 was best. [%eval #-4] [%clk 0:00:02] } (37. Qxf4 { [%clk 0:00:02] } Rxf4 { [%clk 0:00:02] } 38. Rd1 { [%clk 0:00:02] } Rf5 { [%clk 0:00:02] } 39. Rd6+ { [%clk 0:00:02] } Kh7 { [%clk 0:00:02] } 40. Ra8 { [%clk 0:00:02] } h4 { [%clk 0:00:02] } 41. Ra7+ { [%clk 0:00:02] } Kg8 { [%clk 0:00:02] } 42. Rd8+ { [%clk 0:00:02] } Rf8 { [%clk 0:00:02] }) 37... Qxc7? { Lost forced checkmate sequence. Qd2+ was best. [%eval -9.28] [%clk 0:00:40] } (37... Qd2+ { [%clk 0:00:40] } 38. Kh1 { [%clk 0:00:40] } Qxc1+ { [%clk 0:00:40] } 39. Kg2 { [%clk 0:00:40] } Qf1+ { [%clk 0:00:40] } 40. Kh2 { [%clk 0:00:40] } Rf2# { [%clk 0:00:40] }) 0-1

[White "Crescythe"]
[Black "jaranbhall"]
[Result "1-0"]
[TimeControl "180+2"]
[ECO "D11"]

1. d4 { [%clk 0:03:02] } 1... d5 { [%clk 0:02:59] } 2. c4 { [%clk 0:03:03] } 2... c6 { [%clk 0:02:57] } 3. Nf3 { [%clk 0:03:04] } { D11 Slav Defense: Modern Line } 3... Bf5 { [%clk 0:02:57] } 4. Bf4 { [%clk 0:03:03] } 4... e6 { [%clk 0:02:57] } 5. Nc3 { [%clk 0:03:03] } 5... Nf6 { [%clk 0:02:55] } 6. e3 { [%clk 0:03:03] } 6... Bd6 { [%clk 0:02:50] } 7. Bxd6 { [%clk 0:03:01] } 7... Qxd6 { [%clk 0:02:51] } 8. c5 { [%clk 0:02:58] } 8... Qc7 { [%clk 0:02:51] } 9. Be2 { [%clk 0:02:46] } 9... O-O { [%clk 0:02:50] } 10. O-O { [%clk 0:02:47] } 10... b6 { [%clk 0:02:48] } 11. cxb6 { [%clk 0:02:45] } 11... Qxb6 { [%clk 0:02:48] } 12. Na4 { [%clk 0:02:36] } 12... Qxb2 { [%clk 0:02:47] } 13. Nxb2 { [%clk 0:02:36] } 13... Nbd7 { [%clk 0:02:47] } 14. Rc1 { [%clk 0:02:28] } 14... Rac8 { [%clk 0:02:47] } 15. Na4 { [%clk 0:02:22] } 15... Nb6 { [%clk 0:02:31] } 16. Nxb6 { [%clk 0:02:23] } 16... axb6 { [%clk 0:02:29] } 17. Ne5 { [%clk 0:02:22] } 17... Rc7 { [%clk 0:02:22] } 18. Nxc6 { [%clk 0:02:19] } 18... Re8 { [%clk 0:02:16] } 19. Bd3 { [%clk 0:02:03] } 19... Bxd3 { [%clk 0:02:14] } 20. Qxd3 { [%clk 0:02:05] } 20... Rec8 { [%clk 0:01:44] } 21. Ne7+ { [%clk 0:02:01] } 21... Rxe7 { [%clk 0:01:44] } 22. Rxc8+ { [%clk 0:02:01] } { White wins. } 1-0
"""

# Interface Streamlit
theme = st.context.theme.type
is_dark = (theme == "dark")
piece = "♘" if theme == "dark" else "♞"
st.title(f"{piece} Prédiction du classement Elo aux échecs")

st.markdown(
    "Modèle CatBoost entraîné sur 120 000 parties, couplé au moteur Stockfish pour évaluer chaque coup.   \n"
    "Compatible Lichess et Chess.com (résultats exprimés en équivalent Elo Lichess)."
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
        "**ACPL** : perte moyenne en centipions par rapport au meilleur coup (100 cp = 1 pion ; plus bas = meilleur).  \n\n"
        "**Zeitnot** : proportion de coups joués avec très peu de temps restant (< 10 s ou < 10 % du temps initial)."
    )


# Zone d'importation
has_results = isinstance(st.session_state.get("results"), dict)
run_id = st.session_state.get("run_id", 0)
expander_label = "Importer ou coller des parties PGN" + ("\u200b" * run_id)

with st.expander(expander_label, expanded=not has_results):
    tab_upload, tab_paste = st.tabs(["Importer des fichiers", "Coller un texte PGN"])
    pgn_input = ""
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
        if pasted.strip():
            pgn_input = pasted

    col_run, col_demo = st.columns([2, 1])
    with col_run:
        run_clicked = st.button("Prédire le classement Elo", type="primary", use_container_width=True, disabled=not pgn_input.strip())
    with col_demo:
        demo_clicked = st.button("Tester avec un exemple", icon=":material/auto_awesome:", use_container_width=True)

# Prédiction du classement Elo
if run_clicked or demo_clicked:
    source_pgn = DEMO_PGN if demo_clicked else pgn_input
    progress = st.progress(0, text="Analyse des parties en cours...")
    analysis_ok = False

    try:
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
        st.session_state["sel_profil"] = 0
        st.session_state["sel_shap"] = 0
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
        for key in ("sel_profil", "sel_shap"):
            val = st.session_state.get(key, 0)
            if not isinstance(val, int) or not (0 <= val < n_profiles):
                st.session_state[key] = 0
        st.session_state.setdefault("sel_profil", 0)
        st.session_state.setdefault("sel_shap", 0)

    analyzed_txt = "1 partie analysée" if n_analyzed == 1 else f"{n_analyzed} parties analysées"
    if n_skipped > 0:
        skip_txt = "1 partie ignorée" if n_skipped == 1 else f"{n_skipped} parties ignorées"
        st.caption(f"{analyzed_txt}.  \n {skip_txt} (moins de 10 coups, variante non standard ou cadence non reconnue).")
    else:
        st.caption(f"{analyzed_txt}.")

    tab_rank, tab_profile, tab_shap = st.tabs(["Classement prédit", "Qualité des coups", "Facteurs clés (SHAP)"])

    # Onglet Classement prédit
    with tab_rank:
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
                styled_sub = (
                    sub.round({"Précision moy. (%)": 1, "ACPL moyen": 1})
                    .style.set_properties(subset=["Elo prédit"], **{"font-weight": "bold"})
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
            grouped_games = list(games_summary.groupby("Partie", sort=False))
            n_cols = 2

            for start in range(0, len(grouped_games), n_cols):
                cols = st.columns(n_cols)
                for col, (game_id, grp) in zip(cols, grouped_games[start : start + n_cols]):
                    cadence = grp["Cadence"].iloc[0]
                    tbl = grp[["Camp", "Joueur", "Résultat", "Précision (%)", "ACPL"]]
                    with col:
                        st.markdown(f"**Partie #{game_id} - {format_cadence(cadence)}**")
                        st.dataframe(
                            tbl,
                            hide_index=True,
                            use_container_width=True,
                            column_config={
                                "Précision (%)": st.column_config.NumberColumn(format="%.1f"),
                                "ACPL": st.column_config.NumberColumn(format="%.1f"),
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
                    ("Ouverture\n(coups 1-10)", row_sel["acpl_opening_mean"], "#4C72B0"),
                    ("Milieu de jeu\n(coups 11-30)", row_sel["acpl_middlegame_mean"], "#DD8452"),
                    ("Finale\n(coups 31+)", row_sel["acpl_endgame_mean"], "#55A868"),
                ]
                labels1 = [p[0] for p in phases]
                vals1 = [p[1] if pd.notna(p[1]) else 0.0 for p in phases]
                colors1 = [p[2] if pd.notna(p[1]) else "#4B5563" for p in phases]
                ymax1 = max(max(vals1, default=0.0) * 1.25, 20.0)

                fig1, ax1 = plt.subplots(figsize=(5.5, 3.8))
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

                fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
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
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                st.image(png1, use_container_width=True)
            with col_g2:
                st.image(png2, use_container_width=True)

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
                shap_exp = shap.Explanation(
                    values=sv.values[0],
                    base_values=float(sv.base_values[0]),
                    data=X_arr[0],
                    display_data=display_vals,
                    feature_names=fr_names,
                )

                base_elo = round(float(sv.base_values[0]))
                pred_elo = round(float(sv.base_values[0] + sv.values[0].sum()))

                fig = plt.figure(figsize=(8, 4.5))
                shap.plots.waterfall(shap_exp, max_display=10, show=False)
                style_dark_shap(fig)
                plot_cache[cache_key] = (fig_to_png(fig), base_elo, pred_elo)

            shap_png, base_elo, pred_elo = plot_cache[cache_key]
            st.caption(
                f"En partant de l'Elo moyen de référence ($E[f(X)] \\approx {base_elo}$), "
                f"les barres rouges tirent l'Elo prédit vers le haut et les barres bleues le tirent vers le bas, "
                f"jusqu'à la prédiction finale ($f(x) \\approx {pred_elo}$)."
            )

            col_shap, _ = st.columns([1.6, 0.4])
            with col_shap:
                st.image(shap_png, use_container_width=True)