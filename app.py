import os
from pathlib import Path
import mimetypes

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")

import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import VotingRegressor
import requests
import shap
import streamlit as st

from src.config import CADENCE_ORDER, MODEL_PATH, STOCKFISH_PATH
from src.data_loader import fetch_chesscom_avatar, fetch_chesscom_pgn, fetch_lichess_pgn
from src.predict import predict_elo_from_pgn
from src.ui import (
    SHAP_CONFIG,
    build_unified_games_table,
    fig_to_png,
    format_cadence,
    format_readable_cadence,
    format_shap_value,
    highlight_main_player,
    load_css,
    plot_quality_charts,
    plot_shap_waterfall,
    prepare_interactive_moves,
    render_app_title,
    render_chart_card,
    render_play_board,
    render_profile_card_99,
    render_profile_metrics,
    render_sliding_board_viewer,
    render_stockfish_badge,
    render_tooltip_label,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "knight.png"

STOCKFISH_BIN = (
    STOCKFISH_PATH
    or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
)

API_URL = os.getenv("API_URL", "").strip().rstrip("/")


def _call_api(endpoint: str, payload: dict, pipeline) -> dict:
    resp = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=180)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise ValueError(detail)

    data = resp.json()
    for key in ("games_summary", "profiles_summary", "df_games", "df_profiles"):
        if isinstance(data.get(key), list):
            data[key] = pd.DataFrame(data[key])

    df_prof = data.get("df_profiles")
    if isinstance(df_prof, pd.DataFrame) and not df_prof.empty:
        num_cols = pipeline["prep"].transformers_[0][2]
        for col in num_cols:
            if col in df_prof.columns:
                df_prof[col] = pd.to_numeric(df_prof[col], errors="coerce")

    return data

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
def load_pipeline_and_explainer(model_path: str = str(MODEL_PATH)):
    pipeline = joblib.load(model_path)
    model = pipeline.named_steps["model"]
    if isinstance(model, VotingRegressor):
        estimators = model.estimators_
        if model.weights is None:
            weights = np.full(len(estimators), 1.0 / len(estimators), dtype=float)
        else:
            w = np.asarray(model.weights, dtype=float)
            weights = w / w.sum()
        explainers = [(shap.TreeExplainer(est), float(wt)) for est, wt in zip(estimators, weights)]
    else:
        explainers = [(shap.TreeExplainer(model), 1.0)]
    return pipeline, explainers


@st.cache_data(ttl=3600)
def get_cached_chesscom_avatar(username: str) -> str | None:
    return fetch_chesscom_avatar(username)


def _sync_from_profil():
    st.session_state["sel_shap"] = st.session_state["sel_profil"]


def _sync_from_shap():
    st.session_state["sel_profil"] = st.session_state["sel_shap"]


pipeline, shap_explainers = load_pipeline_and_explainer()
feature_cols = list(pipeline.feature_names_in_)

render_app_title(LOGO_PATH, "Prédiction du classement Elo aux échecs")
st.markdown(
    "Modèle d'ensemble (XGBoost + LightGBM + CatBoost) entraîné sur 120 000 parties, couplé au moteur Stockfish pour évaluer chaque coup.   \n"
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
        "Temps d'analyse de Stockfish (s/coup)",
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
        "**ACPL** : perte moyenne par rapport au coup optimal, mesurée en centipions (100 cp = un pion ; plus bas = meilleur).  \n\n"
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
expander_label = "Parties à analyser" + ("\u200b" * run_id)

with st.expander(expander_label, expanded=not has_results):
    tab_api, tab_upload, tab_paste, tab_play = st.tabs([
        "Importer via un pseudo",
        "Importer des fichiers",
        "Coller un texte PGN",
        "Jouer une partie",
    ])
    upload_pgn = ""
    paste_pgn = ""
    play_pgn = ""
    play_main_player = None
    run_play = False

    with tab_api:
        with st.form("form_api", border=False):
            c1, c2, c3 = st.columns([1.2, 2, 1.3])
            platform = c1.selectbox("Plateforme", ["Lichess", "Chess.com"])
            api_user = c2.text_input("Nom d'utilisateur", placeholder="ex. DrNykterstein")
            api_max = c3.number_input("Dernières parties", min_value=1, max_value=20, value=5)

            col_run, col_demo = st.columns([2, 1])
            run_api = col_run.form_submit_button(
                "Prédire le classement Elo",
                type="primary",
                use_container_width=True,
                key="run_api",
            )
            demo_api = col_demo.form_submit_button(
                "Tester avec un exemple",
                icon=":material/auto_awesome:",
                use_container_width=True,
                key="demo_api",
            )

    with tab_upload:
        with st.form("form_upload", border=False):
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
            run_upload = col_run.form_submit_button(
                "Prédire le classement Elo",
                type="primary",
                use_container_width=True,
                key="run_upload",
            )
            demo_upload = col_demo.form_submit_button(
                "Tester avec un exemple",
                icon=":material/auto_awesome:",
                use_container_width=True,
                key="demo_upload",
            )

    with tab_paste:
        with st.form("form_paste", border=False, enter_to_submit=False):
            pasted = st.text_area("Collez le contenu PGN ici", height=180)
            if pasted.strip():
                paste_pgn = pasted

            col_run, col_demo = st.columns([2, 1])
            run_paste = col_run.form_submit_button(
                "Prédire le classement Elo",
                type="primary",
                use_container_width=True,
                key="run_paste",
            )
            demo_paste = col_demo.form_submit_button(
                "Tester avec un exemple",
                icon=":material/auto_awesome:",
                use_container_width=True,
                key="demo_paste",
            )

    with tab_play:
        play_payload = render_play_board(board_size=500, key="live_play_board")
        if (
            isinstance(play_payload, dict)
            and play_payload.get("pgn")
            and play_payload.get("nonce") != st.session_state.get("last_played_nonce")
        ):
            st.session_state["last_played_nonce"] = play_payload["nonce"]
            play_pgn = play_payload["pgn"]
            play_main_player = play_payload.get("main_player", "Vous")
            run_play = True

demo_clicked = demo_api or demo_upload or demo_paste

if run_api and not api_user.strip():
    st.warning("Veuillez saisir un nom d'utilisateur avant de lancer la prédiction.")
elif run_upload and not upload_pgn.strip():
    st.warning("Veuillez importer au moins un fichier PGN avant de lancer la prédiction.")
elif run_paste and not paste_pgn.strip():
    st.warning("Veuillez coller un texte PGN avant de lancer la prédiction.")

elif run_api or run_upload or run_paste or run_play or demo_clicked:
    progress = st.progress(0, text="Préparation de l'analyse...")
    analysis_ok = False

    def _update_progress(idx: int, total: int, n_skip: int):
        skip_label = f"{n_skip} {'partie ignorée' if n_skip <= 1 else 'parties ignorées'}"
        suffix = f" | {skip_label}" if n_skip > 0 else ""
        progress.progress(idx / total, text=f"Partie {idx}/{total} traitée{suffix}")

    try:
        if API_URL:
            if run_api:
                progress.progress(
                    0.25,
                    text=f"Récupération et analyse des parties de {api_user.strip()} via l'API...",
                )
                results = _call_api(
                    "/predict/player",
                    {
                        "platform": platform,
                        "username": api_user.strip(),
                        "max_games": int(api_max),
                        "time_limit": sf_time,
                    },
                    pipeline=pipeline,
                )
            else:
                if demo_clicked:
                    source_pgn = load_demo_pgn(ASSETS_DIR / "demo.pgn")
                elif run_upload:
                    source_pgn = upload_pgn
                elif run_play:
                    source_pgn = play_pgn
                else:
                    source_pgn = paste_pgn

                progress.progress(0.25, text="Analyse des parties en cours via l'API FastAPI...")
                results = _call_api(
                    "/predict/pgn",
                    {"pgn_text": source_pgn, "time_limit": sf_time},
                    pipeline=pipeline,
                )
            progress.progress(1.0, text="Analyse terminée.")
            st.session_state["results"] = results
        else:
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
            elif run_play:
                source_pgn = play_pgn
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
        st.session_state["interactive_moves_cache"] = {}
        st.session_state.pop("sel_profil", None)
        st.session_state.pop("sel_shap", None)
        if run_api and api_user.strip():
            st.session_state["imported_user"] = api_user.strip().lower()
        elif run_play and play_main_player:
            st.session_state["imported_user"] = play_main_player.strip().lower()
        else:
            st.session_state["imported_user"] = None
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
        imported_user = st.session_state.get("imported_user")
        user_rows = (
            df_profiles[df_profiles["player_name"].str.lower() == imported_user]
            if imported_user
            else pd.DataFrame()
        )
        base_df = user_rows if not user_rows.empty else df_profiles
        default_idx = int(
            base_df.sort_values(["n_games", "Elo prédit"], ascending=[False, False]).index[0]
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

    tab_rank, tab_profile, tab_shap, tab_board = st.tabs(["Classement prédit", "Profil du joueur", "Facteurs clés (SHAP)", "Analyse de partie"])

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
                    .set_properties(
                        subset=["Elo prédit"],
                        **{"font-weight": "bold", "color": "#9ED16A"},
                    )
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
            "Afficher le détail de la partie analysée"
            if n_analyzed == 1
            else f"Afficher le détail des {n_analyzed} parties analysées"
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
            render_profile_metrics(row_sel, df_games=res["df_games"])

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
            render_profile_metrics(row_sel, show_cards=False)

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

                shap_vals = None
                base_val = 0.0
                for explainer, weight in shap_explainers:
                    sv = explainer(X_arr)
                    v = np.asarray(sv.values[0], dtype=float)
                    b = float(np.asarray(sv.base_values, dtype=float).reshape(-1)[0])
                    shap_vals = weight * v if shap_vals is None else shap_vals + weight * v
                    base_val += weight * b

                base_elo = round(base_val)
                pred_elo = round(base_val + float(shap_vals.sum()))

                fig = plot_shap_waterfall(
                    shap_vals, base_val, fr_names, display_vals, max_display=10
                )
                plot_cache[cache_key] = (fig_to_png(fig), base_elo, pred_elo)

            shap_png, base_elo, pred_elo = plot_cache[cache_key]

            st.markdown(
                f"""
                <div class="shap-legend">
                  <span>Référence moyenne : <strong>{base_elo:.0f} Elo</strong></span>
                  <span class="shap-sep">·</span>
                  <span class="shap-pill shap-up">▲ Barres rouges : tirent l'Elo vers le haut</span>
                  <span class="shap-pill shap-down">▼ Barres bleues : tirent l'Elo vers le bas</span>
                  <span class="shap-sep">·</span>
                  <span>Prédiction finale : <strong class="shap-final">{pred_elo:.0f} Elo</strong></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_shap, _ = st.columns([2.2, 1])
            with col_shap:
                st.image(shap_png, use_container_width=True)

    with tab_board:
        analyzed_games = res.get("analyzed_games", [])
        if analyzed_games:
            game_labels = [
                f"#{g['game_id']} {format_readable_cadence(g['cadence'])} – "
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

            moves_cache = st.session_state.setdefault("interactive_moves_cache", {})
            cache_key = (run_id, game_info["game_id"], sf_time)
            if cache_key not in moves_cache:
                with st.spinner("Préparation de l'échiquier interactif..."):
                    moves_cache[cache_key] = prepare_interactive_moves(
                        game_info["pgn"],
                        white_name=game_info["white"],
                        black_name=game_info["black"],
                        best_moves=game_info.get("best_moves"),
                        stockfish_path=sf_path,
                        time_limit=sf_time,
                    )

            main_player_low = st.session_state.get("imported_user")
            if not main_player_low and not df_profiles.empty:
                totals = df_profiles.groupby(df_profiles["player_name"].str.lower())["n_games"].sum()
                top_players = totals[totals == totals.max()].index.tolist()
                if len(top_players) == 1:
                    main_player_low = top_players[0]

            default_flip = bool(
                main_player_low
                and game_info["black"].strip().lower() == main_player_low
                and game_info["white"].strip().lower() != main_player_low
            )

            moves = moves_cache[cache_key]
            def _lookup_pred_elo(player_name: str, cadence_str: str) -> int | None:
                cat = cadence_str.split(" (")[0].strip()
                match = df_profiles[
                    (df_profiles["player_name"] == player_name)
                    & (df_profiles["time_category"] == cat)
                ]
                if match.empty:
                    match = df_profiles[df_profiles["player_name"] == player_name]
                return int(match.iloc[0]["Elo prédit"]) if not match.empty else None

            is_chesscom = "chess.com" in game_info["pgn"][:600].lower()
            players_meta = {
                "white": {
                    "name": game_info["white"],
                    "elo": _lookup_pred_elo(game_info["white"], game_info["cadence"]),
                    "avatar": get_cached_chesscom_avatar(game_info["white"]) if is_chesscom else None,
                },
                "black": {
                    "name": game_info["black"],
                    "elo": _lookup_pred_elo(game_info["black"], game_info["cadence"]),
                    "avatar": get_cached_chesscom_avatar(game_info["black"]) if is_chesscom else None,
                },
            }

            if moves:
                render_sliding_board_viewer(moves, board_size=500, default_flip=default_flip, players_meta=players_meta)