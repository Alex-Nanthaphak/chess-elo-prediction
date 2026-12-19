import base64
import io
import re
import os
import streamlit.components.v1 as components
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import chess
import chess.engine
import chess.pgn
import chess.svg

from src.features import cp_to_win_pct, parse_time_control

CADENCE_ICONS = {
    "Bullet": "🚀",
    "Blitz": "⚡",
    "Rapide": "🕒",
    "Classique": "⏳",
}

CHART_BG = "#1B1E23"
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
    "cpl_std_mean":           ("Écart-type CPL / partie", "{:.1f}"),
    "avg_win_pct_loss_mean":  ("Perte chances de gain", "{:.1f} %"),
    "blunder_rate_mean":      ("Taux de gaffes", "{:.1%}"),
    "mistake_rate_mean":      ("Taux d'erreurs", "{:.1%}"),
    "inaccuracy_rate_mean":   ("Taux d'imprécisions", "{:.1%}"),
    "eval_volatility_mean":   ("Volatilité de la position", "{:.1f} %/coup"),
    "did_castle_mean":        ("Taux de roque", "{:.0%}"),
    "base_time_mean":         ("Temps initial", "{:.0f} s"),
    "increment_mean":         ("Incrément par coup", "{:.0f} s"),
    "avg_time_per_move_mean": ("Temps moyen par coup", "{:.1f} s"),
    "std_time_per_move_mean": ("Variabilité temps intra-partie", "{:.1f} s"),
    "opening_time_avg_mean":  ("Temps moyen en ouverture", "{:.1f} s"),
    "recapture_time_ratio_mean": ("Vitesse de recapture", "{:.2f}x"),
    "time_trouble_rate_mean": ("Coups avec peu de temps restant", "{:.1%}"),
    "final_clock_ratio_mean": ("Temps restant final", "{:.1%}"),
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
def img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_app_title(logo_path: Path, title: str) -> None:
    b64 = img_to_b64(logo_path)
    st.markdown(
        f'<div class="app-title"><img src="data:image/png;base64,{b64}" alt="Logo" /><h1>{title}</h1></div>',
        unsafe_allow_html=True,
    )


def render_stockfish_badge() -> None:
    st.markdown(
        '<div class="sf-badge"><span class="sf-badge-dot"></span><span>Moteur Stockfish prêt</span></div>',
        unsafe_allow_html=True,
    )


def format_cadence(cat: str) -> str:
    cat_str = str(cat).strip()
    low = cat_str.lower()
    for key, icon in CADENCE_ICONS.items():
        if key.lower()[:5] in low:
            return f"{icon} {cat_str}"
    return cat_str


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


def highlight_main_player(row: pd.Series, main_player: str | None) -> list[str]:
    if main_player and row["Joueur"] == main_player:
        return ["background-color: rgba(129, 182, 76, 0.18); font-weight: 600;"] * len(row)
    return [""] * len(row)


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


def estimate_reliability(row_sel: pd.Series) -> tuple[str, int, str]:
    # Marges calibrées sur la MAE observée en validation croisée par tranche de parties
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


def render_tooltip_label(label: str, tooltip: str) -> None:
    st.markdown(
        f'<div class="tip-wrap slider-label">'
        f'  <span>{label}</span>'
        f'  <span class="tip-icon" data-tip="{tooltip}">?</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    tooltip: str | None = None,
    subtext: str | None = None,
    highlight: bool = False,
) -> None:
    tip_html = f'<span class="metric-tip" title="{tooltip}">?</span>' if tooltip else ""
    sub_html = f'<div class="metric-sub">{subtext}</div>' if subtext else ""
    cls = "metric-card metric-card-hero" if highlight else "metric-card"
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="metric-card-head"><span>{label}</span>{tip_html}</div>'
        f'<div class="metric-card-val">{value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_profile_metrics(
    row_sel: pd.Series,
    show_cards: bool = True,
    df_games: pd.DataFrame | None = None,
) -> None:
    rel_label, margin, rel_color = estimate_reliability(row_sel)
    elo = int(row_sel["Elo prédit"])

    st.markdown(
        f'<div class="profile-header">'
        f'<h3>{row_sel["player_name"]}</h3>'
        f'<span class="rel-badge" style="color:{rel_color}; border-color:{rel_color}55;">'
        f'● {rel_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not show_cards:
        return

    n_g = int(row_sel["n_games"])
    acpl_mean = float(row_sel["acpl_mean"])
    pions = round(acpl_mean / 100.0, 2)
    pion_lbl = "pions perdus" if pions >= 2.0 else "pion perdu"
    acpl_sub = f"≈ {pions:.2f} {pion_lbl} par coup"

    player_games = None
    if df_games is not None and not df_games.empty:
        player_games = df_games[
            (df_games["player_name"] == row_sel["player_name"])
            & (df_games["time_category"] == row_sel["time_category"])
        ]

    acc_sub = None
    if player_games is not None and not player_games.empty:
        if acc_sub is None and "total_plies" in player_games.columns:
            # Les Blancs jouent (ply + 1) // 2 coups, les Noirs ply // 2 coups
            is_white = (player_games["color"] == "Blancs").astype(int) if "color" in player_games.columns else 0
            n_moves = int(((player_games["total_plies"] + is_white) // 2).sum())
            coup_lbl = "coups joués" if n_moves > 1 else "coup joué"
            acc_sub = f"Sur {n_moves} {coup_lbl}"

    if acc_sub is None:
        part_lbl = "parties analysées" if n_g > 1 else "partie analysée"
        acc_sub = f"Sur {n_g} {part_lbl}"

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card(
            "Elo prédit",
            f"{elo}",
            subtext=f"Fourchette indicative : {elo - margin} – {elo + margin}",
            highlight=True,
        )
    with m2:
        render_metric_card(
            "Précision moyenne",
            f"{row_sel['accuracy_pct_mean']:.1f} %",
            subtext=acc_sub,
        )
    with m3:
        render_metric_card(
            "ACPL moyen",
            f"{acpl_mean:.1f}",
            subtext=acpl_sub,
        )

    st.markdown('<div class="metrics-spacer"></div>', unsafe_allow_html=True)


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
    weighted_err = 3.0 * float(b) + 1.5 * float(m) + 0.5 * float(i)
    return _exp_score(weighted_err, k=2.0)


def compute_time_management_score(row_sel: pd.Series) -> int | None:
    avg_t = row_sel.get("avg_time_per_move_mean")
    base_t = row_sel.get("base_time_mean")
    inc_t = row_sel.get("increment_mean")
    acpl = row_sel.get("acpl_mean")
    zt = row_sel.get("time_trouble_rate_mean")
    final_clk = row_sel.get("final_clock_ratio_mean")

    if pd.isna(avg_t) or pd.isna(base_t):
        return None

    # Budget théorique par coup sur une partie standard de 40 coups (base/40 + incrément)
    budget_per_move = max(float(base_t) / 40.0 + (0.0 if pd.isna(inc_t) else float(inc_t)), 1.0)
    pace = float(avg_t) / budget_per_move
    zt = 0.0 if pd.isna(zt) else float(np.clip(zt, 0.0, 1.0))
    acpl_val = 50.0 if pd.isna(acpl) else max(float(acpl), 0.0)
    final_clk_val = 0.2 if pd.isna(final_clk) else float(np.clip(final_clk, 0.0, 1.0))

    # Lenteur pénalisée uniquement si la pendule finit réellement basse (< 40 % restant)
    clock_pressure = max(0.0, 1.0 - 2.5 * final_clk_val)
    slow_penalty = 1.4 * max(0.0, pace - 0.95) ** 2 * clock_pressure
    # Précipitation pénalisée si elle s'accompagne d'erreurs
    rush_penalty = 2.0 * max(0.0, 0.65 - pace) * (acpl_val / 100.0)
    # Zeitnot pénalisé proportionnellement à la dégradation de la précision
    zt_penalty = 2.0 * zt * (acpl_val / 100.0)

    score = 99.0 * np.exp(-(slow_penalty + rush_penalty + zt_penalty))
    return int(np.clip(round(score), 1, 99))


def compute_regularity_score(row_sel: pd.Series) -> int | None:
    return _exp_score(row_sel.get("cpl_std_mean"), k=0.0045)


def _bar_color_99(score: int) -> str:
    if score >= 75:
        return "#81B64C"
    if score >= 50:
        return "#4D8CC4"
    return "#E6B800"


def render_profile_card_99(row_sel: pd.Series) -> None:
    stats = [
        (
            "Ouverture",
            _exp_score(row_sel.get("acpl_opening_mean"), k=0.0125),
            "Non atteinte",
            "Qualité des coups sur les 10 premiers coups (basée sur l'ACPL).",
        ),
        (
            "Milieu de jeu",
            _exp_score(row_sel.get("acpl_middlegame_mean"), k=0.010),
            "Non atteinte",
            "Qualité des coups à partir du 11e coup jusqu'à la finale (basée sur l'ACPL).",
        ),
        (
            "Finale",
            _exp_score(row_sel.get("acpl_endgame_mean"), k=0.009),
            "Non atteinte",
            "Qualité des coups avec peu de pièces (basée sur l'ACPL).",
        ),
        (
            "Solidité",
            compute_solidity_score(row_sel),
            "Indisponible",
            "Capacité à éviter les imprécisions, les erreurs et surtout les gaffes.",
        ),
        (
            "Régularité",
            compute_regularity_score(row_sel),
            "Partie courte",
            "Constance de la qualité des coups au cours d'une même partie.",
        ),
        (
            "Gestion du temps",
            compute_time_management_score(row_sel),
            "Sans pendules",
            "Équilibre entre rythme de jeu, précision et coups avec peu de temps restant.",
        ),
    ]

    weights = [0.15, 0.30, 0.15, 0.15, 0.10, 0.15]
    valid = [(s, w) for (_, s, _, _), w in zip(stats, weights) if s is not None]
    overall = int(round(sum(s * w for s, w in valid) / sum(w for _, w in valid))) if valid else 50

    rows_html = []
    for label, score, empty_txt, tip in stats:
        if score is None:
            rows_html.append(
                f'<div class="fut-stat">'
                f'<div class="fut-stat-row">'
                f'<span class="fut-label-muted fut-tip" data-tip="{tip}">{label}</span>'
                f'<span class="fut-empty">{empty_txt}</span></div>'
                f'<div class="fut-bar-empty"></div>'
                f'</div>'
            )
        else:
            color = _bar_color_99(score)
            rows_html.append(
                f'<div class="fut-stat">'
                f'<div class="fut-stat-row">'
                f'<span class="fut-label fut-tip" data-tip="{tip}">{label}</span>'
                f'<strong>{score}</strong></div>'
                f'<div class="fut-bar-track">'
                f'<div class="fut-bar-fill" style="width:{score}%; background:{color};"></div>'
                f'</div></div>'
            )

    st.markdown(
        f'<div class="fut-card">'
        f'<div class="fut-header">'
        f'<div><div class="fut-subtitle">Note globale</div>'
        f'<div class="fut-overall">{overall} <span>/ 99</span></div></div>'
        f'<span class="fut-cadence">{format_cadence(row_sel["time_category"])}</span>'
        f'</div>'
        f'<div>{"".join(rows_html)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_chart_card(png_bytes: bytes) -> None:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    st.markdown(
        f'<div class="chart-card"><img src="data:image/png;base64,{b64}" /></div>',
        unsafe_allow_html=True,
    )


def fig_to_png(fig, dpi: int = 300, bg_color: str | None = CHART_BG) -> bytes:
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


def style_dark_ax(ax, hide_y_axis: bool = False) -> None:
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


def plot_quality_charts(row_sel: pd.Series) -> tuple[bytes, bytes]:
    err_rates = {
        "Imprécisions\n(50-99 cp)": row_sel["inaccuracy_rate_mean"],
        "Erreurs\n(100-199 cp)": row_sel["mistake_rate_mean"],
        "Gaffes\n(≥ 200 cp)": row_sel["blunder_rate_mean"],
    }
    scale = 100.0 if max(err_rates.values(), default=0) <= 1.0 else 1.0
    err_pct = {k: v * scale for k, v in err_rates.items()}
    ymax_err = max(max(err_pct.values(), default=10.0) * 1.25, 5.0)

    fig_err, ax_err = plt.subplots(figsize=(5.0, 4.0))
    bars_err = ax_err.bar(
        err_pct.keys(),
        err_pct.values(),
        color=["#E6B800", "#E67E22", "#C0392B"],
        width=0.58,
    )
    ax_err.bar_label(bars_err, fmt="%.1f %%", padding=4, color=TEXT_COLOR, fontweight="bold")
    ax_err.set_title("Répartition des erreurs par coup", pad=12, fontweight="bold")
    ax_err.set_ylim(0, ymax_err)
    style_dark_ax(ax_err, hide_y_axis=True)
    plt.tight_layout()
    png_errors = fig_to_png(fig_err)

    phases = [
        ("Ouverture\n(coups 1-10)", row_sel["acpl_opening_mean"], "#4D8CC4"),
        ("Milieu de jeu\n(coups 11+)", row_sel["acpl_middlegame_mean"], "#4D8CC4"),
        ("Finale\n(peu de pièces)", row_sel["acpl_endgame_mean"], "#4D8CC4"),
    ]
    labels = [p[0] for p in phases]
    vals = [p[1] if pd.notna(p[1]) else 0.0 for p in phases]
    colors = [p[2] if pd.notna(p[1]) else "#4B5563" for p in phases]
    ymax_ph = max(max(vals, default=0.0) * 1.25, 20.0)

    fig_ph, ax_ph = plt.subplots(figsize=(5.0, 4.0))
    bars_ph = ax_ph.bar(labels, vals, color=colors, width=0.58)
    for bar, (_, raw_val, _) in zip(bars_ph, phases):
        x_center = bar.get_x() + bar.get_width() / 2
        if pd.notna(raw_val):
            ax_ph.text(
                x_center, raw_val + ymax_ph * 0.025, f"{raw_val:.1f}",
                ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold",
            )
        else:
            ax_ph.text(
                x_center, ymax_ph * 0.08, "Non atteinte",
                ha="center", va="bottom", color=MUTED_COLOR, fontsize=9, style="italic",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="none", edgecolor=MUTED_COLOR, linestyle="--"),
            )

    ax_ph.set_title("ACPL moyen par phase de jeu", pad=12, fontweight="bold")
    ax_ph.set_ylim(0, ymax_ph)
    style_dark_ax(ax_ph, hide_y_axis=True)
    for tick_lbl, (_, raw_val, _) in zip(ax_ph.get_xticklabels(), phases):
        if pd.isna(raw_val):
            tick_lbl.set_color(MUTED_COLOR)
    plt.tight_layout()
    png_phases = fig_to_png(fig_ph)

    return png_errors, png_phases


def format_shap_value(fmt: str, val: float) -> str:
    if fmt == "bool":
        return "Oui" if val >= 0.5 else "Non"
    # Les demi-coups du modèle sont convertis en coups complets à l'affichage
    if fmt == "moves":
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
    # Waterfall tracé directement en Matplotlib pour garder les libellés FR et le thème sombre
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
        ax.plot(
            [x_conn, x_conn], [y_pos[i] + 0.31, y_pos[i + 1] - 0.31],
            color=MUTED_COLOR, linestyle=":", linewidth=1.0, zorder=2,
        )

    ax.axvline(base_value, color=MUTED_COLOR, linestyle="--", linewidth=1.0, zorder=1)
    ax.axvline(pred_value, color=TEXT_COLOR, linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)

    all_x = starts + [s + v for s, v in zip(starts, vals)] + [base_value, pred_value]
    span = max(max(all_x) - min(all_x), 60.0)
    ax.set_xlim(min(all_x) - span * 0.16, max(all_x) + span * 0.16)
    ax.set_ylim(-1.05, len(vals) + 0.15)

    for y, s, v in zip(y_pos, starts, vals):
        txt = f"{v:+.0f}"
        if abs(v) >= span * 0.09:
            ax.text(
                s + v / 2, y, txt, ha="center", va="center",
                color="#FFFFFF", fontsize=9.5, fontweight="bold", zorder=4,
            )
        else:
            offset = span * 0.015 if v >= 0 else -span * 0.015
            ax.text(
                s + v + offset, y, txt, ha="left" if v >= 0 else "right", va="center",
                color="#FF4B7D" if v >= 0 else "#4DA6FF", fontsize=9.5, fontweight="bold", zorder=4,
            )

    ax.text(
        base_value, -0.72, f"E[f(X)] = {round(base_value)}",
        ha="center", va="center", color=MUTED_COLOR, fontsize=10, fontweight="bold",
    )
    ax.text(
        pred_value, len(vals) - 0.45, f"f(x) = {round(pred_value)}",
        ha="center", va="bottom", color=TEXT_COLOR, fontsize=10.5, fontweight="bold",
    )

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


def describe_game_outcome(game: chess.pgn.Game, final_board: chess.Board) -> str:
    h = game.headers
    res = h.get("Result", "*")
    raw_term = h.get("Termination", "").lower()
    winner = "Blancs" if res == "1-0" else ("Noirs" if res == "0-1" else None)

    if final_board.is_checkmate() and winner:
        return f"Échec et mat – Victoire des {winner}"
    if any(k in raw_term for k in ("time forfeit", "on time", "au temps", "temps écoulé")) and winner:
        return f"Temps écoulé – Victoire des {winner}"
    if res == "1/2-1/2":
        if final_board.is_stalemate():
            return "Partie nulle par pat"
        if final_board.is_repetition(3):
            return "Partie nulle par répétition"
        if final_board.is_insufficient_material():
            return "Partie nulle (matériel insuffisant)"
        return "Partie nulle"
    if winner:
        return f"Abandon – Victoire des {winner}"
    return "Fin de partie"


def format_eval_and_desc(cp: float, mate_in: int | None, checkmate_side: str | None = None) -> tuple[str, str]:
    if checkmate_side:
        score_txt = "1-0" if checkmate_side == "Blancs" else "0-1"
        return score_txt, f"échec et mat ({checkmate_side})"
    if mate_in is not None and mate_in != 0:
        side = "Blancs" if mate_in > 0 else "Noirs"
        sign = "" if mate_in > 0 else "-"
        return f"{sign}M{abs(mate_in)}", f"mat en {abs(mate_in)} pour les {side}"
    return f"{cp / 100:+.2f}", describe_eval(cp)


def extract_game_moves(pgn_text: str) -> list[dict]:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return []

    nodes = list(game.mainline())
    has_clocks = any(n.clock() is not None for n in nodes)
    base_t, _, _, _ = parse_time_control(game.headers.get("TimeControl", ""), default_classical=False)
    init_clk = float(base_t) if (has_clocks and pd.notna(base_t)) else None
    last_clk = {chess.WHITE: init_clk, chess.BLACK: init_clk}

    board = game.board()
    moves = []
    prev_eval = 20.0
    prev_eval_cpl = 20.0
    prev_mate: int | None = None

    for ply, node in enumerate(nodes, start=1):
        move = node.move
        turn = board.turn
        side_lbl = "Blancs" if turn == chess.WHITE else "Noirs"
        fen_before = board.fen()
        san = board.san(move)
        board.push(move)
        fen_after = board.fen()

        clk = node.clock()
        if clk is not None:
            last_clk[turn] = float(clk)

        checkmate_side = side_lbl if board.is_checkmate() else None
        ev = node.eval()

        if checkmate_side:
            curr_eval = 1000.0 if turn == chess.WHITE else -1000.0
            curr_eval_cpl = curr_eval
            curr_mate = 0
        elif ev is not None:
            curr_eval_cpl = float(np.clip(ev.white().score(mate_score=1000), -1000, 1000))
            curr_mate = ev.white().mate()
            if curr_mate is not None and curr_mate != 0:
                curr_eval = 1000.0 if curr_mate > 0 else -1000.0
            else:
                curr_eval = float(np.clip(ev.white().score(mate_score=1000), -5000, 5000))
        else:
            curr_mate = None
            curr_eval = prev_eval
            curr_eval_cpl = prev_eval_cpl

        sign = 1.0 if turn == chess.WHITE else -1.0
        cpl = 0.0 if checkmate_side else max(0.0, sign * (prev_eval_cpl - curr_eval_cpl))

        moves.append({
            "ply": ply,
            "move_num": (ply + 1) // 2,
            "turn": turn,
            "side_lbl": side_lbl,
            "san": san,
            "uci": move.uci(),
            "fen_before": fen_before,
            "fen_after": fen_after,
            "eval_before": prev_eval,
            "eval_after": curr_eval,
            "mate_before": prev_mate,
            "mate_after": curr_mate,
            "checkmate_side": checkmate_side,
            "white_clk": last_clk[chess.WHITE] if has_clocks else None,
            "black_clk": last_clk[chess.BLACK] if has_clocks else None,
            "base_time": init_clk,
            "cpl": cpl,
            "outcome": None,
        })
        prev_eval = curr_eval
        prev_eval_cpl = curr_eval_cpl
        prev_mate = curr_mate

    if moves:
        moves[-1]["outcome"] = describe_game_outcome(game, board)
    return moves


def describe_eval(cp: float) -> str:
    if abs(cp) < 30:
        return "égalité"
    side = "Blancs" if cp > 0 else "Noirs"
    val = abs(cp)
    if val < 100:
        return f"léger avantage {side}"
    if val < 250:
        return f"avantage {side}"
    if val < 600:
        return f"net avantage {side}"
    return f"avantage décisif {side}"


def classify_move(cpl: float, is_best: bool) -> tuple[str, str, str, str]:
    if cpl >= 200:
        return "Gaffe", f"-{cpl:.0f} cp", "#C0392B", "flèche rouge"
    if cpl >= 100:
        return "Erreur", f"-{cpl:.0f} cp", "#E67E22", "flèche orange"
    if cpl >= 50:
        return "Imprécision", f"-{cpl:.0f} cp", "#E6B800", "flèche jaune"
    if is_best:
        return "Meilleur coup joué", "", "#81B64C", "flèche verte"
    return "Bon coup", "", "#4D8CC4", "flèche bleue"


@st.cache_data
def _get_piece_svg_data_uris() -> dict[str, str]:
    """Encode les 12 pièces vectorielles de python-chess (fonctionne hors ligne / Docker)."""
    return {
        sym: "data:image/svg+xml;base64,"
        + base64.b64encode(
            chess.svg.piece(chess.Piece.from_symbol(sym)).encode("utf-8")
        ).decode("ascii")
        for sym in "PNBRQKpnbrqk"
    }

@st.cache_data
def _get_sound_data_uris() -> dict[str, str]:
    """Encode en base64 les fichiers .mp3 présents dans assets/sounds/."""
    sounds_dir = Path(__file__).resolve().parent.parent / "assets" / "sounds"
    if not sounds_dir.exists():
        return {}
    return {
        p.stem.lower(): f"data:audio/mpeg;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
        for p in sounds_dir.glob("*.mp3")
    }


def prepare_interactive_moves(
    pgn_text: str,
    white_name: str,
    black_name: str,
    best_moves: list[str | None] | None = None,
    stockfish_path: str | None = None,
    time_limit: float = 0.05,
) -> list[dict]:
    moves = extract_game_moves(pgn_text)
    if not moves:
        return []

    need_engine = (
        best_moves is None
        and bool(stockfish_path and os.path.exists(stockfish_path))
    )
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path) if need_engine else None

    try:
        for idx, m in enumerate(moves):
            best_uci, best_san = None, None
            board = chess.Board(m["fen_before"])

            if best_moves is not None and idx < len(best_moves) and best_moves[idx]:
                cand = chess.Move.from_uci(best_moves[idx])
                if cand in board.legal_moves:
                    best_uci = best_moves[idx]
                    best_san = board.san(cand)
            elif engine is not None and not board.is_game_over():
                info = engine.analyse(board, chess.engine.Limit(time=time_limit))
                pv = info.get("pv")
                if pv:
                    best_uci = pv[0].uci()
                    best_san = board.san(pv[0])

            engine_agrees_best = bool(best_uci and best_uci == m["uci"])
            mate_before_against = (
                m["mate_before"] is not None
                and m["mate_before"] != 0
                and (
                    (m["turn"] == chess.WHITE and m["mate_before"] < 0)
                    or (m["turn"] == chess.BLACK and m["mate_before"] > 0)
                )
            )
            blunders_into_mate = (
                m["mate_after"] is not None
                and m["mate_after"] != 0
                and not mate_before_against
                and (
                    (m["turn"] == chess.WHITE and m["mate_after"] < 0)
                    or (m["turn"] == chess.BLACK and m["mate_after"] > 0)
                )
            )

            if engine_agrees_best and not blunders_into_mate:
                m["cpl"] = 0.0

            if m["cpl"] >= 50 and best_uci == m["uci"]:
                best_uci, best_san = None, None

            is_best = (m["cpl"] < 50) and (
                best_uci == m["uci"]
                or (best_uci is None and m["cpl"] == 0 and not blunders_into_mate)
            )
            label, detail, color, arrow_name = classify_move(m["cpl"], is_best)

            is_decided = (
                abs(m["eval_before"]) >= 1000.0
                and abs(m["eval_after"]) >= 1000.0
                and (m["eval_before"] * m["eval_after"] > 0)
            )
            if is_decided and not m["checkmate_side"] and best_uci != m["uci"]:
                is_best = False
                label, detail, color, arrow_name = "Position décisive", "", "#9CA3AF", "flèche grise"

            if blunders_into_mate and not engine_agrees_best:
                m["cpl"] = max(m["cpl"], 200.0)
                label, detail, color, arrow_name = "Gaffe", "Mat concédé", "#C0392B", "flèche rouge"
                is_best = False

            dots = "." if m["side_lbl"] == "Blancs" else "..."

            if label == "Meilleur coup joué":
                is_best = True
                best_uci = m["uci"]
                best_san = m["san"]

            eb_txt, eb_desc = format_eval_and_desc(m["eval_before"], m["mate_before"])
            ea_txt, ea_desc = format_eval_and_desc(m["eval_after"], m["mate_after"], m["checkmate_side"])

            if m["checkmate_side"]:
                white_pct = 100.0 if m["checkmate_side"] == "Blancs" else 0.0
            elif m["mate_after"] is not None and m["mate_after"] != 0:
                white_pct = 100.0 if m["mate_after"] > 0 else 0.0
            else:
                white_pct = float(np.clip(cp_to_win_pct(m["eval_after"]), 5.0, 95.0))

            m.update({
                "best_uci": best_uci,
                "best_san": best_san or "—",
                "is_best": is_best,
                "label": label,
                "detail": detail,
                "color": color,
                "arrow_name": arrow_name,
                "player": white_name if m["side_lbl"] == "Blancs" else black_name,
                "slider_lbl": f"{m['move_num']}{dots} {m['san']}",
                "white_pct": white_pct,
                "eval_before_txt": eb_txt,
                "eval_after_txt": ea_txt,
                "eval_before_desc": eb_desc,
                "eval_after_desc": ea_desc,
            })
    finally:
        if engine is not None:
            engine.quit()

    return moves


_CHESS_BOARD_COMPONENT = components.declare_component(
    "chess_board",
    path=str(Path(__file__).resolve().parent / "chess_board"),
)


def render_sliding_board_viewer(
    moves: list[dict],
    board_size: int = 420,
    default_flip: bool = False,
    players_meta: dict | None = None,
    key: str = "analysis_board",
) -> None:
    """Affiche l'échiquier d'analyse interactif (barre d'évaluation, flèches et variantes Stockfish)."""
    game_sig = (
        f"{len(moves)}|{moves[0]['uci'] if moves else ''}|{moves[-1]['uci'] if moves else ''}"
        f"|{(players_meta or {}).get('white', {}).get('name', '')}"
        f"|{(players_meta or {}).get('black', {}).get('name', '')}"
        f"|{default_flip}"
    )
    _CHESS_BOARD_COMPONENT(
        mode="analysis",
        pieces=_get_piece_svg_data_uris(),
        sounds=_get_sound_data_uris(),
        moves=moves,
        players_meta=players_meta or {},
        default_flip=default_flip,
        board_size=board_size,
        game_sig=game_sig,
        key=key,
        default=None,
    )


def render_play_board(
    board_size: int = 420,
    key: str = "play_board",
) -> dict | None:
    """Affiche l'échiquier de jeu interactif (vs Ordinateur ou 2 joueurs) et renvoie le PGN."""
    return _CHESS_BOARD_COMPONENT(
        mode="play",
        pieces=_get_piece_svg_data_uris(),
        sounds=_get_sound_data_uris(),
        board_size=board_size,
        key=key,
        default=None,
    )