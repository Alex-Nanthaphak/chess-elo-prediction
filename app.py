import os
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import requests
import shap
import streamlit as st

from src.config import CADENCE_ORDER, MODEL_PATH, STOCKFISH_PATH
from src.predict import predict_elo_from_pgn
from src.ui import (
    SHAP_CONFIG,
    build_unified_games_table,
    classify_move,
    describe_eval,
    extract_game_moves,
    fig_to_png,
    format_cadence,
    format_readable_cadence,
    format_shap_value,
    get_best_move_for_fen,
    highlight_main_player,
    load_css,
    plot_quality_charts,
    plot_shap_waterfall,
    render_app_title,
    render_chart_card,
    render_chess_board,
    render_metric_card,
    render_tooltip_label,
    render_move_banner,
    render_profile_card_99,
    render_profile_metrics,
    render_stockfish_badge,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "knight.png"
API_USER_AGENT = "ChessEloPredictor (Streamlit portfolio app)"

STOCKFISH_BIN = (
    STOCKFISH_PATH
    or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
)

st.set_page_config(
    page_title="Prédiction du classement Elo aux échecs",
    page_icon=str(LOGO_PATH),
    layout="wide",
)
load_css(ASSETS_DIR / "style.css")


@st.cache_data
def load_demo_pgn(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@st.cache_resource
def load_pipeline_and_explainer():
    pipeline = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(pipeline["model"])
    return pipeline, explainer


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
    # L'API Chess.com bloque le User-Agent par défaut de requests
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


def _sync_from_profil():
    st.session_state["sel_shap"] = st.session_state["sel_profil"]


def _sync_from_shap():
    st.session_state["sel_profil"] = st.session_state["sel_shap"]


pipeline, shap_explainer = load_pipeline_and_explainer()
feature_cols = list(pipeline.feature_names_in_)

render_app_title(LOGO_PATH, "Prédiction du classement Elo aux échecs")
st.markdown(
    "Modèle CatBoost entraîné sur 120 000 parties, couplé au moteur Stockfish pour évaluer chaque coup.   \n"
    "Compatible Lichess, Chess.com et toute partie en ligne ou sur échiquier au format PGN (résultats en équivalent Elo Lichess)."
)
st.caption("Pour une prédiction optimale, fournissez plusieurs parties d'un même joueur dans la même cadence.")

with st.sidebar:
    st.header("Paramètres")
    render_tooltip_label(
        "Temps d'analyse de Stockfish (s/coup)",
        "Plus élevé = analyse plus fine, mais plus lente.",
    )
    sf_time = st.slider(
        "Temps d'analyse Stockfish (s / coup)",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        label_visibility="collapsed",
    )
    if STOCKFISH_BIN and os.path.exists(STOCKFISH_BIN):
        sf_path = STOCKFISH_BIN
        render_stockfish_badge()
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

    st.divider()
    st.link_button(
        "Code source (GitHub)",
        "https://github.com/Alex-Nanthaphak/chess-elo-prediction",
        icon=":material/open_in_new:",
        use_container_width=True,
    )

has_results = isinstance(st.session_state.get("results"), dict)
run_id = st.session_state.get("run_id", 0)
# Les espaces de largeur nulle forcent Streamlit à replier l'expander après chaque nouvelle analyse
expander_label = "Importer ou coller des parties PGN" + ("\u200b" * run_id)

with st.expander(expander_label, expanded=not has_results):
    tab_api, tab_upload, tab_paste = st.tabs(
        ["Importer via un pseudo", "Importer des fichiers", "Coller un texte PGN"]
    )
    upload_pgn = ""
    paste_pgn = ""

    with tab_api:
        c1, c2, c3 = st.columns([1.2, 2, 1.3])
        platform = c1.selectbox("Plateforme", ["Lichess", "Chess.com"])
        api_user = c2.text_input("Nom d'utilisateur", placeholder="ex. DrNykterstein")
        api_max = c3.number_input("Dernières parties", min_value=1, max_value=20, value=5)
        st.caption("Appuyez sur **Entrée** après avoir saisi le pseudo pour activer le bouton de prédiction.")

        col_run, col_demo = st.columns([2, 1])
        run_api = col_run.button(
            "Prédire le classement Elo",
            type="primary",
            use_container_width=True,
            disabled=not api_user.strip(),
            key="run_api",
        )
        demo_api = col_demo.button(
            "Tester avec un exemple",
            icon=":material/auto_awesome:",
            use_container_width=True,
            key="demo_api",
        )

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Choisissez un ou plusieurs fichiers (.pgn, .txt)",
            type=["pgn", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            upload_pgn = "\n\n".join(
                f.getvalue().decode("utf-8", errors="replace") for f in uploaded_files
            )

        col_run, col_demo = st.columns([2, 1])
        run_upload = col_run.button(
            "Prédire le classement Elo",
            type="primary",
            use_container_width=True,
            disabled=not upload_pgn.strip(),
            key="run_upload",
        )
        demo_upload = col_demo.button(
            "Tester avec un exemple",
            icon=":material/auto_awesome:",
            use_container_width=True,
            key="demo_upload",
        )

    with tab_paste:
        pasted = st.text_area("Collez le contenu PGN ici", height=180)
        st.caption("Cliquez en dehors de la zone (ou appuyez sur **Ctrl + Entrée**) pour activer le bouton de prédiction.")
        if pasted.strip():
            paste_pgn = pasted

        col_run, col_demo = st.columns([2, 1])
        run_paste = col_run.button(
            "Prédire le classement Elo",
            type="primary",
            use_container_width=True,
            disabled=not paste_pgn.strip(),
            key="run_paste",
        )
        demo_paste = col_demo.button(
            "Tester avec un exemple",
            icon=":material/auto_awesome:",
            use_container_width=True,
            key="demo_paste",
        )

demo_clicked = demo_api or demo_upload or demo_paste

if run_api or run_upload or run_paste or demo_clicked:
    progress = st.progress(0, text="Préparation de l'analyse...")
    analysis_ok = False

    def _update_progress(idx: int, total: int, n_skip: int):
        skip_label = f"{n_skip} {'partie ignorée' if n_skip <= 1 else 'parties ignorées'}"
        suffix = f" | {skip_label}" if n_skip > 0 else ""
        progress.progress(idx / total, text=f"Partie {idx}/{total} traitée{suffix}")

    try:
        if demo_clicked:
            source_pgn = load_demo_pgn(ASSETS_DIR / "demo.pgn")
        elif run_api:
            progress.progress(0, text=f"Récupération des parties de {api_user.strip()} sur {platform}...")
            source_pgn = (
                fetch_lichess_pgn(api_user, max_games=int(api_max))
                if platform == "Lichess"
                else fetch_chesscom_pgn(api_user, max_games=int(api_max))
            )
        elif run_upload:
            source_pgn = upload_pgn
        else:
            source_pgn = paste_pgn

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
        st.session_state.pop("best_move_cache", None)
        st.session_state.pop("sel_profil", None)
        st.session_state.pop("sel_shap", None)
        st.session_state["imported_user"] = (
            api_user.strip().lower() if (run_api and api_user.strip()) else None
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
        st.caption(f"{analyzed_txt}.  \n{skip_txt} (moins de 10 coups ou variante non standard).")
    else:
        st.caption(f"{analyzed_txt}.")

    tab_rank, tab_profile, tab_shap, tab_board = st.tabs(["Classement prédit", "Qualité des coups", "Facteurs clés (SHAP)", "Analyse de partie"])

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
                    .style.apply(highlight_main_player, axis=1, main_player=main_player)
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
        f"{format_cadence(r['time_category'])}\u00A0 | \u00A0{r['player_name']} "
        f"({r['n_games']} {'partie' if r['n_games'] == 1 else 'parties'} – Elo prédit : {r['Elo prédit']})"
        for _, r in df_profiles.iterrows()
    ]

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
                plot_cache[cache_key] = plot_quality_charts(row_sel)

            png_errors, png_phases = plot_cache[cache_key]
            col_card, col_g1, col_g2 = st.columns([0.9, 1.15, 1.15])
            with col_card:
                render_profile_card_99(row_sel)
            with col_g1:
                render_chart_card(png_errors)
            with col_g2:
                render_chart_card(png_phases)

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

    with tab_board:
        analyzed_games = res.get("analyzed_games", [])
        if analyzed_games:
            game_labels = [
                f"#{g['game_id']} · {format_readable_cadence(g['cadence'])} – "
                f"{g['white']} vs {g['black']} ({g['result']})"
                for g in analyzed_games
            ]
            g_idx = st.selectbox(
                "Sélectionner une partie :",
                range(len(analyzed_games)),
                format_func=lambda i: game_labels[i],
                key=f"board_game_{run_id}",
            )
            game_info = analyzed_games[g_idx]
            moves = extract_game_moves(game_info["pgn"])

            if moves:
                ply_key = f"board_ply_{game_info['game_id']}"
                st.session_state.setdefault(ply_key, 1)

                inacc_plies = [mv["ply"] for mv in moves if 50 <= mv["cpl"] < 100]
                mistake_plies = [mv["ply"] for mv in moves if 100 <= mv["cpl"] < 200]
                blunder_plies = [mv["ply"] for mv in moves if mv["cpl"] >= 200]

                def _step(delta: int, key=ply_key, max_ply=len(moves)):
                    st.session_state[key] = max(1, min(max_ply, st.session_state[key] + delta))

                def _jump_next(target_plies: list[int], key=ply_key):
                    cur = st.session_state[key]
                    nxt = next((p for p in target_plies if p > cur), target_plies[0])
                    st.session_state[key] = nxt

                def _fmt_move(ply: int) -> str:
                    mv = moves[ply - 1]
                    dots = "." if mv["side_lbl"] == "Blancs" else "..."
                    return f"{mv['move_num']}{dots} {mv['san']}"

                col_board, col_ctrl = st.columns([1.22, 1.0], vertical_alignment="top")

                with col_ctrl:
                    cur_ply = st.select_slider(
                        "Navigation dans la partie",
                        options=list(range(1, len(moves) + 1)),
                        format_func=_fmt_move,
                        key=ply_key,
                    )

                    b_prev, b_next, b_flip = st.columns([0.6, 0.6, 1.6], vertical_alignment="center")
                    b_prev.button("◀", on_click=_step, args=(-1,), key="tip_prev", use_container_width=True)
                    b_next.button("▶", on_click=_step, args=(1,), key="tip_next", use_container_width=True)
                    flip_board = b_flip.toggle(
                        "Retourner l'échiquier", value=False, key=f"flip_{run_id}_{game_info['game_id']}"
                    )

                    j1, j2, j3 = st.columns(3)
                    j1.button(
                        f"Imprécision ({len(inacc_plies)})",
                        on_click=_jump_next,
                        args=(inacc_plies,),
                        disabled=not inacc_plies,
                        key="tip_inacc",
                        use_container_width=True,
                    )
                    j2.button(
                        f"Erreur ({len(mistake_plies)})",
                        on_click=_jump_next,
                        args=(mistake_plies,),
                        disabled=not mistake_plies,
                        key="tip_mistake",
                        use_container_width=True,
                    )
                    j3.button(
                        f"Gaffe ({len(blunder_plies)})",
                        on_click=_jump_next,
                        args=(blunder_plies,),
                        disabled=not blunder_plies,
                        key="tip_blunder",
                        use_container_width=True,
                    )

                    m = moves[cur_ply - 1]

                    bm_cache = st.session_state.setdefault("best_move_cache", {})
                    bm_key = (m["fen_before"], sf_time)
                    if bm_key not in bm_cache:
                        bm_cache[bm_key] = get_best_move_for_fen(
                            m["fen_before"], sf_path, max(sf_time, 0.08)
                        )
                    best_uci, best_san = bm_cache[bm_key]
                    is_best = best_uci == m["uci"]

                    player = game_info["white"] if m["side_lbl"] == "Blancs" else game_info["black"]
                    st.subheader(f"Coup {m['move_num']} — {player} ({m['side_lbl']})")

                    _, _, _, played_arrow = classify_move(m["cpl"], is_best)
                    c1, c2 = st.columns(2)
                    with c1:
                        render_metric_card(f"Coup joué ({played_arrow})", m["san"])
                    with c2:
                        render_metric_card("Meilleur coup (flèche verte)", best_san or "—")

                    render_move_banner(m["cpl"], is_best=is_best)

                    st.caption(
                        f"Évaluation : **{m['eval_before'] / 100:+.2f}** ({describe_eval(m['eval_before'])}) "
                        f"→ **{m['eval_after'] / 100:+.2f}** ({describe_eval(m['eval_after'])})"
                    )

                with col_board:
                    render_chess_board(
                        m["fen_after"],
                        played_uci=m["uci"],
                        eval_cp=m["eval_after"],
                        cpl=m["cpl"],
                        best_uci=best_uci,
                        flip=flip_board,
                        size=420,
                    )