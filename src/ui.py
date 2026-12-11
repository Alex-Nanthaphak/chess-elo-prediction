import base64
import io
import re
import json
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

CHART_BG = "#222222"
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
    "cpl_std_mean":           ("Régularité intra-partie (écart-type CPL)", "{:.1f}"),
    "avg_win_pct_loss_mean":  ("Perte moy. chances de gain / coup", "{:.1f} %"),
    "blunder_rate_mean":      ("Taux de gaffes", "{:.1%}"),
    "blunder_rate_std":       ("Variabilité taux de gaffes", "pts_pct"),
    "mistake_rate_mean":      ("Taux d'erreurs", "{:.1%}"),
    "inaccuracy_rate_mean":   ("Taux d'imprécisions", "{:.1%}"),
    "eval_volatility_mean":   ("Volatilité de la position", "{:.0f} cp"),
    "result_score_mean":      ("Score moyen", "{:.2f}"),
    "mat_end_diff_mean":      ("Écart matériel final", "{:+.1f}"),
    "did_castle_mean":        ("Taux de roque", "{:.0%}"),
    "castle_ply_mean":        ("Coup moyen du roque", "moves"),
    "total_plies_mean":       ("Coups moyens / partie", "moves"),
    "total_plies_std":        ("Variabilité coups moyens / partie", "moves"),
    "base_time_mean":         ("Temps initial", "{:.0f} s"),
    "increment_mean":         ("Incrément par coup", "{:.0f} s"),
    "avg_time_per_move_mean": ("Temps moyen par coup", "{:.1f} s"),
    "avg_time_per_move_std":  ("Variabilité temps par coup", "{:.1f} s"),
    "std_time_per_move_mean": ("Variabilité temps intra-partie", "{:.1f} s"),
    "opening_time_avg_mean":  ("Temps moyen en ouverture", "{:.1f} s"),
    "time_trouble_rate_mean": ("Coups en manque de temps", "{:.1%}"),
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


def render_metric_card(label: str, value: str, tooltip: str | None = None) -> None:
    """Affiche un cadre métrique compact avec infobulle CSS instantanée optionnelle."""
    tip_html = f'<span class="tip-icon" data-tip="{tooltip}">?</span>' if tooltip else ""
    st.markdown(
        f'<div class="metric-card">'
        f'  <div class="tip-wrap metric-card-label">'
        f'    <span>{label}</span>{tip_html}'
        f'  </div>'
        f'  <div class="metric-card-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_profile_metrics(row_sel: pd.Series) -> None:
    rel_label, margin, rel_color = estimate_reliability(row_sel)
    elo = int(row_sel["Elo prédit"])

    st.markdown(
        f'<div class="profile-header">'
        f'<h3>{row_sel["player_name"]}</h3>'
        f'<span class="rel-badge" style="color:{rel_color}; border-color:{rel_color}55;">'
        f'● {rel_label} (± {margin} Elo)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card(
            "Elo prédit",
            f"{elo}",
            tooltip=f"Fourchette indicative : {elo - margin} – {elo + margin} Elo.",
        )
    with m2:
        render_metric_card("Précision moyenne", f"{row_sel['accuracy_pct_mean']:.1f} %")
    with m3:
        render_metric_card("ACPL moyen", f"{row_sel['acpl_mean']:.1f}")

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
            "Qualité des coups du 11e au 30e coup (basée sur l'ACPL).",
        ),
        (
            "Finale",
            _exp_score(row_sel.get("acpl_endgame_mean"), k=0.009),
            "Non atteinte",
            "Qualité des coups à partir du 31e coup (basée sur l'ACPL).",
        ),
        (
            "Solidité",
            compute_solidity_score(row_sel),
            "Indisponible",
            "Capacité à éviter les imprécisions, erreurs et surtout les gaffes.",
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
            "Équilibre entre rythme de jeu, précision et coups en manque de temps.",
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
        ("Milieu de jeu\n(coups 11-30)", row_sel["acpl_middlegame_mean"], "#4D8CC4"),
        ("Finale\n(coups 31+)", row_sel["acpl_endgame_mean"], "#4D8CC4"),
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
    if fmt == "pts_pct":
        return f"{val * 100:.1f} pts"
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
    winner = "les Blancs" if res == "1-0" else ("les Noirs" if res == "0-1" else None)

    if final_board.is_checkmate() and winner:
        return f"Fin de partie ({res}) · Victoire pour {winner} par échec et mat"
    if any(k in raw_term for k in ("time forfeit", "on time", "au temps", "temps écoulé")) and winner:
        return f"Fin de partie ({res}) · Victoire pour {winner} au temps"
    if res == "1/2-1/2":
        if final_board.is_stalemate():
            return "Fin de partie (½-½) · Partie nulle par pat"
        if final_board.is_insufficient_material():
            return "Fin de partie (½-½) · Partie nulle (matériel insuffisant)"
        return "Fin de partie (½-½) · Partie nulle"
    if winner:
        return f"Fin de partie ({res}) · Victoire pour {winner} par abandon"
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
            curr_mate = 0
        elif ev is not None:
            curr_mate = ev.white().mate()
            curr_eval = float(np.clip(ev.white().score(mate_score=1000), -1000, 1000))
        else:
            curr_mate = None
            curr_eval = prev_eval

        sign = 1.0 if turn == chess.WHITE else -1.0
        cpl = 0.0 if checkmate_side else max(0.0, sign * (prev_eval - curr_eval))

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
    if is_best or cpl == 0:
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

            if m["cpl"] >= 50 and best_uci == m["uci"]:
                best_uci, best_san = None, None

            is_best = (m["cpl"] < 50) and (best_uci == m["uci"])
            label, detail, color, arrow_name = classify_move(m["cpl"], is_best)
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


def render_sliding_board_viewer(
    moves: list[dict],
    board_size: int = 420,
    default_flip: bool = False,
    players_meta: dict | None = None,
) -> None:
    pieces_json = json.dumps(_get_piece_svg_data_uris())
    moves_json = json.dumps(moves, ensure_ascii=False).replace("</", "<\\/")
    players_json = json.dumps(players_meta or {}, ensure_ascii=False).replace("</", "<\\/")
    checked_attr = "checked" if default_flip else ""
    flipped_js = "true" if default_flip else "false"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, sans-serif; }}
      body {{ margin: 0; padding: 4px 0; background: transparent; color: #FAFAFA; overflow-x: hidden; }}
      .layout {{ display: flex; gap: 26px; align-items: flex-start; }}
      .board-zone {{ display: flex; gap: 10px; align-items: stretch; flex-shrink: 0; }}
      .eval-bar {{
        width: 34px; height: {board_size}px; border-radius: 6px; overflow: hidden;
        display: flex; flex-direction: column; position: relative;
        border: 1px solid rgba(255,255,255,0.16); flex-shrink: 0;
      }}
      .eval-black {{ background: #2B2F3A; transition: height 220ms ease; }}
      .eval-white {{ background: #ECECEC; transition: height 220ms ease; }}
      .eval-score {{
        position: absolute; left: 0; right: 0; text-align: center;
        font-size: 10px; font-weight: 700; pointer-events: none;
      }}
      .board {{
        position: relative; width: {board_size}px; height: {board_size}px;
        border-radius: 8px; overflow: hidden; user-select: none;
        box-shadow: 0 4px 18px rgba(0,0,0,0.35);
      }}
      .squares {{
        display: grid; grid-template-columns: repeat(8, 1fr);
        grid-template-rows: repeat(8, 1fr); width: 100%; height: 100%;
      }}
      .sq {{ position: relative; width: 100%; height: 100%; }}
      .sq.light {{ background: #F0D9B5; }}
      .sq.dark {{ background: #B58863; }}
      .sq.last::after {{
        content: ""; position: absolute; inset: 0; background: rgba(205, 210, 106, 0.50);
      }}
      .coord {{ position: absolute; font-size: 10px; font-weight: 700; z-index: 2; pointer-events: none; }}
      .coord-rank {{ top: 2px; left: 3px; }}
      .coord-file {{ bottom: 1px; right: 3px; }}
      .pieces, .arrows {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
      .piece {{ position: absolute; width: 12.5%; height: 12.5%; z-index: 3; will-change: transform; }}
      .arrows {{ z-index: 4; }}

      .ctrl {{ flex: 1; min-width: 260px; display: flex; flex-direction: column; gap: 11px; margin-top: 48px;}}
      .row {{ display: flex; gap: 8px; align-items: center; }}

      button {{
        position: relative;
        background: #2C2C2C;
        color: #E8E8E8;
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 8px;
        padding: 8px 12px;
        font-size: 14px;
        font-weight: 600;
        cursor: pointer;
        transition: background 0.15s, border-color 0.15s;
      }}
      button:hover:not(:disabled) {{
        background: #3A3A3A;
        border-color: rgba(255, 255, 255, 0.28);
      }}
      button:disabled {{
        background: #202020;
        color: #6B6B6B;
        border-color: rgba(255, 255, 255, 0.06);
        cursor: not-allowed;
      }}
      button[data-tip]::after {{
        content: attr(data-tip); position: absolute; bottom: calc(100% + 7px); left: 50%;
        transform: translateX(-50%); background: #181818; color: #F3F4F6;
        border: 1px solid rgba(255,255,255,0.18); border-radius: 6px; padding: 4px 9px;
        font-size: 12px; font-weight: 500; white-space: nowrap; pointer-events: none;
        opacity: 0; z-index: 999; transition: opacity 0ms;
      }}
      button[data-tip]:hover:not(:disabled)::after {{
        opacity: 1; transition: opacity 80ms ease 50ms;
      }}

      #btnInacc[data-tip]::after {{
        left: 0;
        transform: none;
      }}
      #btnBlunder[data-tip]::after {{
        left: auto;
        right: 0;
        transform: none;
      }}

      .btn-nav {{
        width: 100px;
        padding: 8px 6px;
        font-size: 15px;
        line-height: 1.1;
      }}
      .btn-jump {{
        flex: 1;
        min-height: 40px;
        font-size: 13.5px;
        padding: 10px 10px;
      }}
      #btnInacc:not(:disabled) {{
        color: #F2CC3D;
        background: rgba(230, 184, 0, 0.12);
        border-color: rgba(230, 184, 0, 0.42);
      }}
      #btnInacc:hover:not(:disabled) {{
        background: rgba(230, 184, 0, 0.22);
        border-color: rgba(230, 184, 0, 0.72);
      }}

      #btnMistake:not(:disabled) {{
        color: #F2994A;
        background: rgba(230, 126, 34, 0.12);
        border-color: rgba(230, 126, 34, 0.42);
      }}
      #btnMistake:hover:not(:disabled) {{
        background: rgba(230, 126, 34, 0.22);
        border-color: rgba(230, 126, 34, 0.72);
      }}

      #btnBlunder:not(:disabled) {{
        color: #EB6355;
        background: rgba(192, 57, 43, 0.14);
        border-color: rgba(192, 57, 43, 0.46);
      }}
      #btnBlunder:hover:not(:disabled) {{
        background: rgba(192, 57, 43, 0.24);
        border-color: rgba(192, 57, 43, 0.75);
      }}
      .flip-wrap {{
        margin-left: auto;
        flex-shrink: 0;
        white-space: nowrap;
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14px;
        cursor: pointer;
      }}
      .flip-wrap input {{ accent-color: #2E6F9E; width: 16px; height: 16px; cursor: pointer; }}

      .slider-head {{ display: flex; justify-content: space-between; font-size: 13px; color: #D1D5DB; margin-bottom: 4px; }}
      input[type="range"] {{ width: 100%; accent-color: #2E6F9E; cursor: pointer; margin: 0; }}
      .move-title {{
        font-size: 20px;
        font-weight: 700;
        margin: 22px 0 4px 0;
        padding-top: 22px;
        border-top: 1px solid rgba(255, 255, 255, 0.12);
      }}

      .metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
      .metric-box {{
        background: #222222;
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        padding: 10px 14px;
      }}
      .metric-lbl {{
        font-size: 13.5px;
        font-weight: 500;
        color: #D0D0D0;
        margin-bottom: 3px;
      }}
      .metric-val {{ font-size: 25px; font-weight: 700; color: #FAFAFA; line-height: 1.2; }}

      .banner {{
        display: flex; align-items: center; justify-content: space-between;
        min-height: 44px; padding: 8px 14px; border-radius: 8px;
        border: 1px solid transparent; font-size: 15px; font-weight: 600;
      }}
      .eval-line {{ font-size: 13px; color: #9CA3AF; line-height: 1.45; }}
      .eval-line strong {{ color: #E5E7EB; }}

      .board-col {{ display: flex; flex-direction: column; gap: 6px; }}
      .eval-bar {{ margin-top: 48px; }}
      .player-bar {{
        height: 42px; display: flex; align-items: center; gap: 8px;
        width: {board_size}px; overflow: hidden;
      }}
      .p-avatar {{
        width: 38px; height: 38px; border-radius: 5px; object-fit: cover;
        background: #2C2C2C; border: 1px solid rgba(255,255,255,0.14);
        display: flex; align-items: center; justify-content: center;
        font-size: 14px; font-weight: 700; color: #D1D5DB; flex-shrink: 0;
      }}
      .p-info {{ display: flex; flex-direction: column; flex: 1; min-width: 0; line-height: 1.15; }}
      .p-head {{ display: flex; align-items: baseline; gap: 6px; white-space: nowrap; }}
      .p-name {{ font-size: 13.5px; font-weight: 700; color: #FAFAFA; overflow: hidden; text-overflow: ellipsis; }}
      .p-elo {{ font-size: 12px; color: #9CA3AF; }}
      .p-cap {{ display: flex; align-items: center; height: 20px; margin-top: 2px; }}
      .p-cap img {{ width: 19px; height: 19px; margin-right: -5px; }}
      .p-cap img.cap-sep {{ margin-left: 7px; }}
      .p-cap img.cap-black {{
        filter: drop-shadow(0 0 0.9px rgba(255, 255, 255, 0.92))
                drop-shadow(0 0 1.4px rgba(255, 255, 255, 0.45));
      }}
      .p-adv {{ font-size: 12px; font-weight: 700; color: #D1D5DB; margin-left: 10px; }}
      .p-clock {{
        margin-left: auto; flex-shrink: 0;
        display: inline-flex; align-items: center; gap: 6px;
        min-width: 78px; justify-content: flex-end;
        padding: 5px 10px; border-radius: 6px;
        font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums;
        border: 1px solid transparent;
      }}
      .p-clock.side-white {{
        background: #8E8E8E; color: #262626;
      }}
      .p-clock.side-white.active {{
        background: #FFFFFF; color: #1A1D24;
      }}
      .p-clock.side-black {{
        background: #2B2B2B; color: #8B8B8B;
        border-color: rgba(255, 255, 255, 0.08);
      }}
      .p-clock.side-black.active {{
        background: #121212; color: #FFFFFF;
        border-color: rgba(255, 255, 255, 0.28);
      }}
      .p-clock.low {{
        background: #5C2323; color: #D9A3A3;
        border-color: rgba(231, 76, 60, 0.35);
      }}
      .p-clock.low.active {{
        background: #C0392B; color: #FFFFFF;
        border-color: transparent;
      }}
      .outcome-pill {{
        padding: 7px 12px; border-radius: 8px; font-size: 13px; font-weight: 600;
        color: #E5E7EB; background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.14);
      }}

      @media (max-width: 760px) {{
        .layout {{ flex-direction: column; gap: 16px; }}
        .board-zone {{ width: 100%; justify-content: center; }}
        .board {{ width: min({board_size}px, calc(100vw - 54px)); height: min({board_size}px, calc(100vw - 54px)); }}
        .eval-bar {{ height: min({board_size}px, calc(100vw - 54px)); }}
        .player-bar {{ width: min({board_size}px, calc(100vw - 54px)); }}
        .ctrl {{ width: 100%; }}
      }}
    </style>
    </head>
    <body>
    <div class="layout" tabindex="0" id="root">
      <div class="board-zone">
        <div class="eval-bar" id="evalBar">
          <div id="barTop"></div>
          <div id="barBot"></div>
          <span class="eval-score" id="evalScore"></span>
        </div>
        <div class="board-col">
          <div class="player-bar" id="playerTop"></div>
          <div class="board">
            <div class="squares" id="squares"></div>
            <div class="pieces" id="pieces"></div>
            <svg class="arrows" id="arrows" viewBox="0 0 800 800"></svg>
          </div>
          <div class="player-bar" id="playerBot"></div>
        </div>
      </div>

      <div class="ctrl">
        <div>
          <div class="slider-head">
            <span>Navigation dans la partie</span>
            <strong id="sliderLbl"></strong>
          </div>
          <input type="range" id="plySlider" min="0" max="0" value="0" />
        </div>

        <div class="row">
          <button class="btn-nav" id="btnFirst" data-tip="Position de départ">⏮</button>
          <button class="btn-nav" id="btnPrev" data-tip="Coup précédent">◀</button>
          <button class="btn-nav" id="btnNext" data-tip="Coup suivant">▶</button>
          <button class="btn-nav" id="btnLast" data-tip="Dernier coup">⏭</button>
          <label class="flip-wrap">
            <input type="checkbox" id="chkFlip" {checked_attr} />
            <span>Retourner l'échiquier</span>
          </label>
        </div>

        <div class="row">
          <button class="btn-jump" id="btnInacc"></button>
          <button class="btn-jump" id="btnMistake"></button>
          <button class="btn-jump" id="btnBlunder"></button>
        </div>

        <div class="move-title" id="moveTitle"></div>

        <div class="metrics">
          <div class="metric-box">
            <div class="metric-lbl" id="lblPlayed"></div>
            <div class="metric-val" id="valPlayed"></div>
          </div>
          <div class="metric-box">
            <div class="metric-lbl">Meilleur coup (flèche verte)</div>
            <div class="metric-val" id="valBest"></div>
          </div>
        </div>

        <div class="banner" id="banner">
          <span id="bannerLabel"></span>
          <span id="bannerDetail"></span>
        </div>

        <div class="eval-line" id="evalLine"></div>
        <div class="outcome-pill" id="outcomePill" style="display:none;"></div>
      </div>
    </div>

    <script>
      const PIECES = {pieces_json};
      const RAW_MOVES = {moves_json};
      const firstMove = RAW_MOVES[0];
      const hasClocks = Boolean(firstMove && firstMove.white_clk !== null && firstMove.white_clk !== undefined);
      const startState = firstMove ? {{
        is_start: true,
        fen_after: firstMove.fen_before,
        uci: null,
        best_uci: null,
        best_san: "—",
        is_best: false,
        side_lbl: null,
        first_side: firstMove.side_lbl === "Blancs" ? "white" : "black",
        label: "Position de départ",
        detail: "",
        color: "#9CA3AF",
        arrow_name: "",
        slider_lbl: "Position de départ",
        eval_after: firstMove.eval_before,
        white_pct: 51.8,
        mate_after: null,
        checkmate_side: null,
        white_clk: hasClocks ? firstMove.base_time : null,
        black_clk: hasClocks ? firstMove.base_time : null,
        base_time: firstMove.base_time,
        cpl: 0,
        outcome: null,
        eval_before_txt: firstMove.eval_before_txt,
        eval_before_desc: firstMove.eval_before_desc,
      }} : null;
      const MOVES = startState ? [startState, ...RAW_MOVES] : [];
      const PLAYERS = {players_json};
      const FILES = "abcdefgh";
      const START_COUNTS = {{ P: 8, N: 2, B: 2, R: 2, Q: 1, p: 8, n: 2, b: 2, r: 2, q: 1 }};
      const MAT_VALS = {{ p: 1, n: 3, b: 3, r: 5, q: 9 }};

      let curIdx = 0;
      let flipped = {flipped_js};

      const whitePlayer = (MOVES.find(m => m.side_lbl === "Blancs") || {{}}).player || "Blancs";
      const blackPlayer = (MOVES.find(m => m.side_lbl === "Noirs") || {{}}).player || "Noirs";

      const slider = document.getElementById("plySlider");
      slider.max = Math.max(0, MOVES.length - 1);

      function setupJumpBtn(id, label, tip, list) {{
        const btn = document.getElementById(id);
        btn.textContent = `${{label}} (${{list.length}})`;
        btn.dataset.tip = tip;
        btn.disabled = list.length === 0;
        btn.onclick = () => {{
          const nxt = list.find(i => i > curIdx);
          goTo(nxt !== undefined ? nxt : list[0], "forward");
        }};
      }}

      function updateJumpButtons() {{
        const targetSide = flipped ? "Noirs" : "Blancs";
        const targetPlayer = flipped ? blackPlayer : whitePlayer;

        const inaccIdx = MOVES
          .map((m, i) => (m.side_lbl === targetSide && m.cpl >= 50 && m.cpl < 100 ? i : -1))
          .filter(i => i >= 0);
        const mistakeIdx = MOVES
          .map((m, i) => (m.side_lbl === targetSide && m.cpl >= 100 && m.cpl < 200 ? i : -1))
          .filter(i => i >= 0);
        const blunderIdx = MOVES
          .map((m, i) => (m.side_lbl === targetSide && m.cpl >= 200 ? i : -1))
          .filter(i => i >= 0);

        setupJumpBtn("btnInacc", "Imprécision", `Aller à la prochaine imprécision de ${{targetPlayer}}`, inaccIdx);
        setupJumpBtn("btnMistake", "Erreur", `Aller à la prochaine erreur de ${{targetPlayer}}`, mistakeIdx);
        setupJumpBtn("btnBlunder", "Gaffe", `Aller à la prochaine gaffe de ${{targetPlayer}}`, blunderIdx);
      }}

      updateJumpButtons();

      function parseSq(sq) {{
        return {{ file: sq.charCodeAt(0) - 97, rank: parseInt(sq[1], 10) - 1 }};
      }}
      function toScreen(file, rank) {{
        return flipped ? {{ col: 7 - file, row: rank }} : {{ col: file, row: 7 - rank }};
      }}
      function parseFen(fen) {{
        const out = [];
        const rows = fen.split(" ")[0].split("/");
        for (let r = 0; r < 8; r++) {{
          let f = 0;
          for (const ch of rows[r]) {{
            if (ch >= "1" && ch <= "8") f += parseInt(ch, 10);
            else {{ out.push({{ sym: ch, file: f, rank: 7 - r }}); f++; }}
          }}
        }}
        return out;
      }}

      function drawArrow(svg, uci, color) {{
        const a = parseSq(uci.slice(0, 2));
        const b = parseSq(uci.slice(2, 4));
        const s1 = toScreen(a.file, a.rank);
        const s2 = toScreen(b.file, b.rank);
        const x1 = s1.col * 100 + 50, y1 = s1.row * 100 + 50;
        const x2 = s2.col * 100 + 50, y2 = s2.row * 100 + 50;
        const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
        if (len < 1) return;
        const ux = dx / len, uy = dy / len, px = -uy, py = ux;

        const ns = "http://www.w3.org/2000/svg";
        const line = document.createElementNS(ns, "line");
        line.setAttribute("x1", x1 + ux * 16);
        line.setAttribute("y1", y1 + uy * 16);
        line.setAttribute("x2", x2 - ux * 30);
        line.setAttribute("y2", y2 - uy * 30);
        line.setAttribute("stroke", color);
        line.setAttribute("stroke-width", "14");
        line.setAttribute("stroke-linecap", "round");
        line.setAttribute("opacity", "0.88");

        const head = document.createElementNS(ns, "polygon");
        const tip = `${{x2 - ux * 6}},${{y2 - uy * 6}}`;
        const p1 = `${{x2 - ux * 34 + px * 20}},${{y2 - uy * 34 + py * 20}}`;
        const p2 = `${{x2 - ux * 34 - px * 20}},${{y2 - uy * 34 - py * 20}}`;
        head.setAttribute("points", `${{tip}} ${{p1}} ${{p2}}`);
        head.setAttribute("fill", color);
        head.setAttribute("opacity", "0.88");

        svg.appendChild(line);
        svg.appendChild(head);
      }}

      function slidePiece(el, fFile, fRank, tFile, tRank) {{
        if (!el) return;
        const sFrom = toScreen(fFile, fRank);
        const sTo = toScreen(tFile, tRank);
        const dx = (sFrom.col - sTo.col) * 100;
        const dy = (sFrom.row - sTo.row) * 100;
        el.style.transition = "none";
        el.style.transform = `translate(${{dx}}%, ${{dy}}%)`;
        void el.offsetWidth;
        el.style.transition = "transform 180ms cubic-bezier(0.22, 1, 0.36, 1)";
        el.style.transform = "translate(0, 0)";
      }}

      const CLOCK_SVG = `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7"><circle cx="8" cy="8" r="6.5"/><path d="M8 4.5V8l2.5 1.5" stroke-linecap="round"/></svg>`;

      function formatClock(sec) {{
        if (sec === null || sec === undefined) return "";
        const s = Math.max(0, sec);
        const hrs = Math.floor(s / 3600);
        const mins = Math.floor((s % 3600) / 60);
        const rem = s % 60;
        if (hrs > 0) {{
          return `${{hrs}}:${{String(mins).padStart(2, "0")}}:${{String(Math.floor(rem)).padStart(2, "0")}}`;
        }}
        if (s < 20 && Math.abs(rem - Math.round(rem)) > 0.01) {{
          return `${{mins}}:${{rem.toFixed(1).padStart(4, "0")}}`;
        }}
        return `${{mins}}:${{String(Math.floor(rem)).padStart(2, "0")}}`;
      }}

      function renderPlayerBars(boardPieces, m) {{
        const cur = {{}};
        let wMat = 0, bMat = 0;
        for (const p of boardPieces) {{
          cur[p.sym] = (cur[p.sym] || 0) + 1;
          const v = MAT_VALS[p.sym.toLowerCase()] || 0;
          if (p.sym === p.sym.toUpperCase()) wMat += v;
          else bMat += v;
        }}

        const capByWhite = [];
        for (const sym of ["p", "n", "b", "r", "q"]) {{
          const missing = Math.max(0, START_COUNTS[sym] - (cur[sym] || 0));
          for (let i = 0; i < missing; i++) capByWhite.push(sym);
        }}
        const capByBlack = [];
        for (const sym of ["P", "N", "B", "R", "Q"]) {{
          const missing = Math.max(0, START_COUNTS[sym] - (cur[sym] || 0));
          for (let i = 0; i < missing; i++) capByBlack.push(sym);
        }}

        const activeSide = m.outcome
          ? null
          : (m.is_start ? m.first_side : (m.side_lbl === "Blancs" ? "black" : "white"));

        function fillBar(elId, side) {{
          const meta = PLAYERS[side] || {{ name: side === "white" ? whitePlayer : blackPlayer }};
          const caps = side === "white" ? capByWhite : capByBlack;
          const adv = side === "white" ? (wMat - bMat) : (bMat - wMat);
          const initial = (meta.name || "?").trim().charAt(0).toUpperCase();
          const avatarHtml = meta.avatar
            ? `<img class="p-avatar" src="${{meta.avatar}}" alt="" />`
            : `<div class="p-avatar">${{initial}}</div>`;
          const eloHtml = meta.elo ? `<span class="p-elo">(~${{meta.elo}})</span>` : "";

          const capsHtml = caps.map((s, idx) => {{
            const cls = [];
            if (s === s.toLowerCase()) cls.push("cap-black");
            if (idx > 0 && caps[idx - 1] !== s) cls.push("cap-sep");
            const attr = cls.length ? ` class="${{cls.join(" ")}}"` : "";
            return `<img src="${{PIECES[s]}}"${{attr}} alt="" />`;
          }}).join("");

          const advHtml = adv > 0 ? `<span class="p-adv">+${{adv}}</span>` : "";

          const clkSec = side === "white" ? m.white_clk : m.black_clk;
          const isActive = side === activeSide;
          const baseT = m.base_time;
          const isLow = clkSec !== null && clkSec !== undefined && (
            clkSec < 10 || (baseT !== null && baseT !== undefined && clkSec < 0.1 * baseT)
          );
          const sideCls = side === "white" ? "side-white" : "side-black";
          const clkClasses = ["p-clock", sideCls];
          if (isActive) clkClasses.push("active");
          if (isLow) clkClasses.push("low");
          const clkHtml = (clkSec !== null && clkSec !== undefined)
            ? `<div class="${{clkClasses.join(" ")}}">${{isActive ? CLOCK_SVG : ""}}<span>${{formatClock(clkSec)}}</span></div>`
            : "";

          document.getElementById(elId).innerHTML =
            `${{avatarHtml}}<div class="p-info">` +
            `<div class="p-head"><span class="p-name">${{meta.name}}</span>${{eloHtml}}</div>` +
            `<div class="p-cap">${{capsHtml}}${{advHtml}}</div></div>${{clkHtml}}`;
        }}

        fillBar("playerTop", flipped ? "white" : "black");
        fillBar("playerBot", flipped ? "black" : "white");
      }}

      function render(animMode, undoneMove) {{
        const m = MOVES[curIdx];
        const fromSq = m.uci ? parseSq(m.uci.slice(0, 2)) : null;
        const toSq = m.uci ? parseSq(m.uci.slice(2, 4)) : null;

        const sqEl = document.getElementById("squares");
        sqEl.innerHTML = "";
        for (let row = 0; row < 8; row++) {{
          for (let col = 0; col < 8; col++) {{
            const file = flipped ? 7 - col : col;
            const rank = flipped ? row : 7 - row;
            const isLight = (file + rank) % 2 === 1;
            const isLast = Boolean(
              fromSq && toSq && (
                (file === fromSq.file && rank === fromSq.rank) ||
                (file === toSq.file && rank === toSq.rank)
              )
            );
            const div = document.createElement("div");
            div.className = `sq ${{isLight ? "light" : "dark"}} ${{isLast ? "last" : ""}}`;
            const txtColor = isLight ? "#B58863" : "#F0D9B5";
            if (col === 0) {{
              div.innerHTML += `<span class="coord coord-rank" style="color:${{txtColor}}">${{rank + 1}}</span>`;
            }}
            if (row === 7) {{
              div.innerHTML += `<span class="coord coord-file" style="color:${{txtColor}}">${{FILES[file]}}</span>`;
            }}
            sqEl.appendChild(div);
          }}
        }}

        const piecesEl = document.getElementById("pieces");
        piecesEl.innerHTML = "";
        const boardPieces = parseFen(m.fen_after);
        renderPlayerBars(boardPieces, m);
        const domBySq = {{}};
        const symBySq = {{}};

        for (const p of boardPieces) {{
          const s = toScreen(p.file, p.rank);
          const img = document.createElement("img");
          img.src = PIECES[p.sym];
          img.className = "piece";
          img.style.left = `${{s.col * 12.5}}%`;
          img.style.top = `${{s.row * 12.5}}%`;
          piecesEl.appendChild(img);
          const key = `${{p.file}}-${{p.rank}}`;
          domBySq[key] = img;
          symBySq[key] = p.sym;
        }}

        if (animMode === "forward" && fromSq && toSq) {{
          const movedSym = symBySq[`${{toSq.file}}-${{toSq.rank}}`];
          slidePiece(domBySq[`${{toSq.file}}-${{toSq.rank}}`], fromSq.file, fromSq.rank, toSq.file, toSq.rank);
          if (movedSym && movedSym.toLowerCase() === "k" && Math.abs(fromSq.file - toSq.file) === 2) {{
            const rFrom = toSq.file > fromSq.file ? 7 : 0;
            const rTo = toSq.file > fromSq.file ? 5 : 3;
            slidePiece(domBySq[`${{rTo}}-${{toSq.rank}}`], rFrom, fromSq.rank, rTo, toSq.rank);
          }}
        }} else if (animMode === "backward" && undoneMove && undoneMove.uci) {{
          const uFrom = parseSq(undoneMove.uci.slice(0, 2));
          const uTo = parseSq(undoneMove.uci.slice(2, 4));
          const backSym = symBySq[`${{uFrom.file}}-${{uFrom.rank}}`];
          slidePiece(domBySq[`${{uFrom.file}}-${{uFrom.rank}}`], uTo.file, uTo.rank, uFrom.file, uFrom.rank);
          if (backSym && backSym.toLowerCase() === "k" && Math.abs(uFrom.file - uTo.file) === 2) {{
            const rFrom = uTo.file > uFrom.file ? 7 : 0;
            const rTo = uTo.file > uFrom.file ? 5 : 3;
            slidePiece(domBySq[`${{rFrom}}-${{uFrom.rank}}`], rTo, uFrom.rank, rFrom, uFrom.rank);
          }}
        }}

        const svg = document.getElementById("arrows");
        svg.innerHTML = "";
        if (m.uci) {{
          drawArrow(svg, m.uci, m.color);
        }}
        if (m.best_uci && !m.is_best) {{
          drawArrow(svg, m.best_uci, "#81B64C");
        }}

        const wPct = m.white_pct;
        const bPct = 100 - wPct;
        const topEl = document.getElementById("barTop");
        const botEl = document.getElementById("barBot");
        const scoreEl = document.getElementById("evalScore");
        const wAhead = m.eval_after >= 0;

        if (!flipped) {{
          topEl.className = "eval-black"; topEl.style.height = `${{bPct}}%`;
          botEl.className = "eval-white"; botEl.style.height = `${{wPct}}%`;
          scoreEl.style.top = wAhead ? "auto" : "5px";
          scoreEl.style.bottom = wAhead ? "5px" : "auto";
        }} else {{
          topEl.className = "eval-white"; topEl.style.height = `${{wPct}}%`;
          botEl.className = "eval-black"; botEl.style.height = `${{bPct}}%`;
          scoreEl.style.top = wAhead ? "5px" : "auto";
          scoreEl.style.bottom = wAhead ? "auto" : "5px";
        }}
        scoreEl.style.color = wAhead ? "#1A1D24" : "#F3F4F6";
        if (m.checkmate_side) {{
          scoreEl.textContent = m.checkmate_side === "Blancs" ? "1-0" : "0-1";
        }} else if (m.mate_after !== null && m.mate_after !== 0) {{
          scoreEl.textContent = `M${{Math.abs(m.mate_after)}}`;
        }} else {{
          const evalPawns = Math.round(m.eval_after / 10) / 10;
          if (evalPawns === 0) {{
            scoreEl.textContent = "0.0";
          }} else {{
            const sign = evalPawns > 0 ? "+" : "-";
            const absVal = Math.abs(evalPawns);
            scoreEl.textContent = `${{sign}}${{absVal >= 10 ? absVal.toFixed(0) : absVal.toFixed(1)}}`;
          }}
        }}

        slider.value = curIdx;
        document.getElementById("sliderLbl").textContent = m.slider_lbl;
        if (m.is_start) {{
          document.getElementById("moveTitle").textContent = "Position de départ";
          document.getElementById("lblPlayed").textContent = "Coup joué";
          document.getElementById("valPlayed").textContent = "–";
          document.getElementById("valBest").textContent = "–";

          const banner = document.getElementById("banner");
          banner.style.color = "#9CA3AF";
          banner.style.background = "rgba(255, 255, 255, 0.05)";
          banner.style.borderColor = "rgba(255, 255, 255, 0.14)";
          document.getElementById("bannerLabel").textContent = "● Début de la partie";
          document.getElementById("bannerDetail").textContent = "";

          document.getElementById("evalLine").innerHTML =
            `Évaluation initiale : <strong>${{m.eval_before_txt}}</strong> (${{m.eval_before_desc}})`;
        }} else {{
          document.getElementById("moveTitle").textContent = `Coup ${{m.move_num}} – ${{m.player}} (${{m.side_lbl}})`;
          document.getElementById("lblPlayed").textContent = `Coup joué (${{m.arrow_name}})`;
          document.getElementById("valPlayed").textContent = m.san;
          document.getElementById("valBest").textContent = m.best_san;

          const banner = document.getElementById("banner");
          if (m.label === "Imprécision") {{
            banner.style.color = "#FFE066";
            banner.style.background = "rgba(255, 212, 59, 0.16)";
            banner.style.borderColor = "rgba(255, 212, 59, 0.55)";
          }} else if (m.label === "Gaffe") {{
            banner.style.color = "#FF7A6B";
            banner.style.background = "rgba(231, 76, 60, 0.18)";
            banner.style.borderColor = "rgba(231, 76, 60, 0.56)";
          }} else {{
            banner.style.color = m.color;
            banner.style.background = `${{m.color}}1A`;
            banner.style.borderColor = `${{m.color}}66`;
          }}
          document.getElementById("bannerLabel").textContent = `● ${{m.label}}`;
          document.getElementById("bannerDetail").textContent = m.detail;

          document.getElementById("evalLine").innerHTML =
            `Évaluation : <strong>${{m.eval_before_txt}}</strong> (${{m.eval_before_desc}}) ` +
            `→ <strong>${{m.eval_after_txt}}</strong> (${{m.eval_after_desc}})`;
        }}

        const outEl = document.getElementById("outcomePill");
        if (m.outcome) {{
          outEl.textContent = `🏁 ${{m.outcome}}`;
          outEl.style.display = "block";
        }} else {{
          outEl.style.display = "none";
        }}

        document.getElementById("btnFirst").disabled = curIdx === 0;
        document.getElementById("btnPrev").disabled = curIdx === 0;
        document.getElementById("btnNext").disabled = curIdx === MOVES.length - 1;
        document.getElementById("btnLast").disabled = curIdx === MOVES.length - 1;
      }}

      function goTo(idx, animMode = "forward") {{
        const nextIdx = Math.max(0, Math.min(MOVES.length - 1, idx));
        const undoneMove = (animMode === "backward" && curIdx === nextIdx + 1) ? MOVES[curIdx] : null;
        curIdx = nextIdx;
        render(animMode, undoneMove);
      }}

      document.getElementById("btnFirst").onclick = () => goTo(0, "none");
      document.getElementById("btnPrev").onclick = () => goTo(curIdx - 1, "backward");
      document.getElementById("btnNext").onclick = () => goTo(curIdx + 1, "forward");
      document.getElementById("btnLast").onclick = () => goTo(MOVES.length - 1, "none");
      slider.oninput = (e) => goTo(parseInt(e.target.value, 10), "none");
      document.getElementById("chkFlip").onchange = (e) => {{
        flipped = e.target.checked;
        updateJumpButtons();
        render("none", null);
      }};
      window.addEventListener("keydown", (e) => {{
        if (e.key === "ArrowLeft") {{ e.preventDefault(); goTo(curIdx - 1, "backward"); }}
        if (e.key === "ArrowRight") {{ e.preventDefault(); goTo(curIdx + 1, "forward"); }}
      }});

      render("none", null);
    </script>
    </body>
    </html>
    """
    components.html(html, height=board_size + 128, scrolling=False)