import {
  cpToWinPct,
  parseSq,
  toScreen,
  renderBoard,
  renderPlayerBars,
  bindBoardInteraction,
  createStockfishWorker,
  setFrameHeight,
  playSound,
  playMoveSound,
  bindSoundButton,
} from "./common.js";

let mounted = false;
let lastGameSig = null;
let ChessCtor = null;
let PIECES = {};
let PLAYERS = {};
let MOVES = [];
let whitePlayer = "Blancs";
let blackPlayer = "Noirs";
let boardSize = 500;

let curIdx = 0;
let flipped = false;
let branch = null;
let branchIdx = -1;
let interaction = null;

// Stockfish live pour les variantes
let sf = null;
let sfFailed = false;
let sfSearching = false;
let sfStopping = false;
let sfJobId = 0;
let sfCurrent = null;
let sfPending = null;
const evalCache = new Map();

function describeEval(cp) {
  if (Math.abs(cp) < 30) return "égalité";
  const side = cp > 0 ? "Blancs" : "Noirs";
  const val = Math.abs(cp);
  if (val < 100) return `léger avantage ${side}`;
  if (val < 250) return `avantage ${side}`;
  if (val < 600) return `net avantage ${side}`;
  return `avantage décisif ${side}`;
}

function formatEvalAndDesc(cp, mateIn, checkmateSide) {
  if (checkmateSide) {
    return [checkmateSide === "Blancs" ? "1-0" : "0-1", `échec et mat (${checkmateSide})`];
  }
  if (mateIn !== null && mateIn !== undefined && mateIn !== 0) {
    const side = mateIn > 0 ? "Blancs" : "Noirs";
    const sign = mateIn > 0 ? "" : "-";
    return [`${sign}M${Math.abs(mateIn)}`, `mat en ${Math.abs(mateIn)} pour les ${side}`];
  }
  const val = cp / 100;
  const sign = val >= 0 ? "+" : "";
  return [`${sign}${val.toFixed(2)}`, describeEval(cp)];
}

function classifyMove(cpl, isBest) {
  if (cpl >= 200) return ["Gaffe", `-${Math.round(cpl)} cp`, "#C0392B", "flèche rouge"];
  if (cpl >= 100) return ["Erreur", `-${Math.round(cpl)} cp`, "#E67E22", "flèche orange"];
  if (cpl >= 50) return ["Imprécision", `-${Math.round(cpl)} cp`, "#E6B800", "flèche jaune"];
  if (isBest) return ["Meilleur coup joué", "", "#81B64C", "flèche verte"];
  return ["Bon coup", "", "#4D8CC4", "flèche bleue"];
}

function uciToSan(fen, uci) {
  if (!ChessCtor || !uci || uci.length < 4) return null;
  try {
    const g = new ChessCtor(fen);
    const mv = g.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length > 4 ? uci[4] : undefined,
    });
    return mv ? mv.san : null;
  } catch (_) {
    return null;
  }
}

function getActiveState() {
  if (branch && branchIdx >= 0 && branchIdx < branch.moves.length) {
    return branch.moves[branchIdx];
  }
  return MOVES[curIdx];
}

function startPendingSearch() {
  if (!sf || !sf.isReady() || sfSearching || !sfPending) return;
  sfCurrent = sfPending;
  sfPending = null;
  sfSearching = true;
  sfStopping = false;
  sf.post(`position fen ${sfCurrent.fen}`);
  sf.post(`go depth ${sfCurrent.targetDepth}`);
}

function ensureStockfish() {
  if (sf || sfFailed) return;
  sf = createStockfishWorker({
    onReady: () => startPendingSearch(),
    onFail: () => {
      sfFailed = true;
    },
    onLine: (line) => {
      if (line.startsWith("bestmove")) {
        const finished = sfCurrent;
        sfCurrent = null;
        sfSearching = false;
        sfStopping = false;
        if (finished && finished.id === sfJobId) {
          if (finished.lastResult && finished.lastResult.depth >= finished.targetDepth) {
            evalCache.set(finished.fen, finished.lastResult);
          }
          if (finished.onDone) finished.onDone(finished.lastResult);
        }
        if (sfPending) startPendingSearch();
        return;
      }
      if (
        line.startsWith("info ") &&
        line.includes(" score ") &&
        sfCurrent &&
        sfCurrent.id === sfJobId &&
        !sfPending
      ) {
        if (line.includes("upperbound") || line.includes("lowerbound")) return;
        const dMatch = line.match(/\bdepth (\d+)/);
        const sMatch = line.match(/\bscore (cp|mate) (-?\d+)/);
        const pvMatch = line.match(/\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/);
        if (!sMatch) return;

        const depth = dMatch ? parseInt(dMatch[1], 10) : 1;
        const kind = sMatch[1];
        const rawVal = parseInt(sMatch[2], 10);
        const mult = sfCurrent.turn === "w" ? 1 : -1;

        let whiteCp = 0;
        let whiteMate = null;
        let whitePct = 50.0;
        if (kind === "mate") {
          whiteMate = rawVal * mult;
          whiteCp = whiteMate > 0 ? 1000 : -1000;
          whitePct = whiteMate > 0 ? 100.0 : 0.0;
        } else {
          whiteCp = Math.max(-5000, Math.min(5000, rawVal * mult));
          whitePct = Math.max(5.0, Math.min(95.0, cpToWinPct(whiteCp)));
        }

        const bestUci = pvMatch ? pvMatch[1] : null;
        const res = {
          depth,
          whiteCp,
          whiteMate,
          whitePct,
          bestUci,
          bestSan: bestUci ? uciToSan(sfCurrent.fen, bestUci) : null,
        };
        sfCurrent.lastResult = res;
        if (sfCurrent.onUpdate) sfCurrent.onUpdate(res);
      }
    },
  });
}

function runSearch(jobId, fen, targetDepth, onUpdate, onDone) {
  if (evalCache.has(fen)) {
    const cached = evalCache.get(fen);
    if (onUpdate) onUpdate(cached);
    if (onDone) onDone(cached);
    return;
  }
  ensureStockfish();
  sfPending = {
    id: jobId,
    fen,
    targetDepth,
    turn: fen.split(" ")[1] || "w",
    onUpdate,
    onDone,
    lastResult: null,
  };
  if (sf && sf.isReady()) {
    if (sfSearching) {
      if (!sfStopping) {
        sfStopping = true;
        sf.post("stop");
      }
    } else {
      startPendingSearch();
    }
  }
}

function cancelLiveEval() {
  sfJobId += 1;
  sfPending = null;
  if (sf && sfSearching && !sfStopping) {
    sfStopping = true;
    sf.post("stop");
  }
}

function recomputeBranchClassification(node) {
  if (!node.is_branch) return;
  if (!node.eval_final && !node.outcome) {
    const isKnownBest = Boolean(
      (!node.needs_before_sync && node.orig_best_uci && node.orig_best_uci === node.uci) ||
      node.played_mainline_best
    );

    node.is_best = isKnownBest;
    node.best_uci = node.orig_best_uci;
    node.best_san = isKnownBest ? node.san : (node.orig_best_san || "…");

    if (isKnownBest) {
      node.label = "Meilleur coup joué";
      node.detail = "";
      node.color = "#81B64C";
      node.arrow_name = "flèche verte";
    } else {
      node.color = "#4D8CC4";
      node.arrow_name = "en cours…";
    }
    return;
  }

  const sign = node.side_lbl === "Blancs" ? 1.0 : -1.0;
  const cpl = node.checkmate_side ? 0.0 : Math.max(0.0, sign * (node.eval_before - node.eval_after));
  const engineAgreesBest = Boolean(node.sf_best_uci && node.sf_best_uci === node.uci);
  const mateBeforeAgainst = Boolean(
    node.mate_before !== null && node.mate_before !== undefined && node.mate_before !== 0 &&
    (node.side_lbl === "Blancs" ? node.mate_before < 0 : node.mate_before > 0)
  );
  const blundersIntoMate = Boolean(
    node.mate_after !== null && node.mate_after !== undefined && node.mate_after !== 0 &&
    !mateBeforeAgainst &&
    (node.side_lbl === "Blancs" ? node.mate_after < 0 : node.mate_after > 0)
  );
  const adjustedCpl = ((node.played_mainline_best || engineAgreesBest) && !blundersIntoMate) ? 0.0 : cpl;

  let effBestUci = node.orig_best_uci;
  let effBestSan = node.orig_best_san;
  if (adjustedCpl >= 50 && effBestUci === node.uci) {
    effBestUci = (node.sf_best_uci && node.sf_best_uci !== node.uci) ? node.sf_best_uci : null;
    effBestSan = effBestUci ? node.sf_best_san : null;
  }

  let isBest = (adjustedCpl < 50) && (
    effBestUci === node.uci || (!effBestUci && adjustedCpl === 0 && !blundersIntoMate)
  );
  let [label, detail, color, arrowName] = classifyMove(adjustedCpl, isBest);

  if (blundersIntoMate && !engineAgreesBest) {
    label = "Gaffe";
    detail = "Mat concédé";
    color = "#C0392B";
    arrowName = "flèche rouge";
    isBest = false;
  }
  if (label === "Meilleur coup joué") {
    isBest = true;
    effBestUci = node.uci;
    effBestSan = node.san;
  }

  node.cpl = adjustedCpl;
  node.is_best = isBest;
  node.best_uci = effBestUci;
  node.best_san = effBestSan || "—";
  node.label = label;
  node.detail = detail;
  node.color = color;
  node.arrow_name = arrowName;

  const [ebTxt, ebDesc] = formatEvalAndDesc(node.eval_before, node.mate_before, null);
  const [eaTxt, eaDesc] = formatEvalAndDesc(node.eval_after, node.mate_after, node.checkmate_side);
  node.eval_before_txt = ebTxt;
  node.eval_before_desc = ebDesc;
  node.eval_after_txt = eaTxt;
  node.eval_after_desc = eaDesc;
}

function drawArrow(svg, uci, color) {
  if (!uci || uci.length < 4) return;
  const a = parseSq(uci.slice(0, 2));
  const b = parseSq(uci.slice(2, 4));
  const s1 = toScreen(a.file, a.rank, flipped);
  const s2 = toScreen(b.file, b.rank, flipped);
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
  const tip = `${x2 - ux * 6},${y2 - uy * 6}`;
  const p1 = `${x2 - ux * 34 + px * 20},${y2 - uy * 34 + py * 20}`;
  const p2 = `${x2 - ux * 34 - px * 20},${y2 - uy * 34 - py * 20}`;
  head.setAttribute("points", `${tip} ${p1} ${p2}`);
  head.setAttribute("fill", color);
  head.setAttribute("opacity", "0.88");

  svg.appendChild(line);
  svg.appendChild(head);
}

function renderArrows(m) {
  const svg = document.getElementById("anArrows");
  svg.innerHTML = "";
  if (m.uci) drawArrow(svg, m.uci, m.color);
  if (m.best_uci && !m.is_best) drawArrow(svg, m.best_uci, "#81B64C");
}

function getBestReply(m) {
  if (!m || m.outcome) return null;

  if (m.is_branch) {
    if (sfFailed && !m.next_best_uci) return null;
    return {
      uci: m.next_best_uci || null,
      san: m.next_best_san || null,
    };
  }

  if (m.is_start) return null;
  const nextMove = MOVES[curIdx + 1];
  if (nextMove && nextMove.best_uci && nextMove.best_san && nextMove.best_san !== "—") {
    return {
      uci: nextMove.best_uci,
      san: nextMove.best_san,
    };
  }
  return null;
}

function updateReplyRow(m) {
  const row = document.getElementById("replyRow");
  if (!row) return;
  const reply = getBestReply(m);
  if (!reply) {
    row.style.display = "none";
    return;
  }
  const btn = document.getElementById("btnBestReply");
  if (reply.san && reply.uci) {
    btn.textContent = `Meilleure réponse : ${reply.san}`;
    btn.disabled = false;
  } else {
    btn.textContent = "Meilleure réponse : …";
    btn.disabled = true;
  }
  row.style.display = "flex";
}

function updateEvalBar(m) {
  const wPct = m.white_pct;
  const bPct = 100 - wPct;
  const topEl = document.getElementById("barTop");
  const botEl = document.getElementById("barBot");
  const scoreEl = document.getElementById("evalScore");
  const wAhead = m.eval_after >= 0;

  if (!flipped) {
    topEl.className = "eval-black"; topEl.style.height = `${bPct}%`;
    botEl.className = "eval-white"; botEl.style.height = `${wPct}%`;
    scoreEl.style.top = wAhead ? "auto" : "5px";
    scoreEl.style.bottom = wAhead ? "5px" : "auto";
  } else {
    topEl.className = "eval-white"; topEl.style.height = `${wPct}%`;
    botEl.className = "eval-black"; botEl.style.height = `${bPct}%`;
    scoreEl.style.top = wAhead ? "5px" : "auto";
    scoreEl.style.bottom = wAhead ? "auto" : "5px";
  }
  scoreEl.style.color = wAhead ? "#1A1D24" : "#F3F4F6";
  if (m.checkmate_side) {
    scoreEl.textContent = m.checkmate_side === "Blancs" ? "1-0" : "0-1";
  } else if (m.mate_after !== null && m.mate_after !== undefined && m.mate_after !== 0) {
    scoreEl.textContent = `M${Math.abs(m.mate_after)}`;
  } else {
    const evalPawns = Math.round(m.eval_after / 10) / 10;
    if (evalPawns === 0) scoreEl.textContent = "0.0";
    else {
      const sign = evalPawns > 0 ? "+" : "-";
      const absVal = Math.abs(evalPawns);
      scoreEl.textContent = `${sign}${absVal >= 10 ? absVal.toFixed(0) : absVal.toFixed(1)}`;
    }
  }
}

function updateAnalysisPanel(m) {
  updateReplyRow(m);
  const banner = document.getElementById("banner");

  if (m.is_start) {
    document.getElementById("moveTitle").textContent = "Position de départ";
    document.getElementById("lblPlayed").textContent = "Coup joué";
    document.getElementById("valPlayed").textContent = "–";
    document.getElementById("valBest").textContent = "–";
    banner.style.color = "#9CA3AF";
    banner.style.background = "rgba(255,255,255,0.05)";
    banner.style.borderColor = "rgba(255,255,255,0.14)";
    document.getElementById("bannerLabel").textContent = "● Début de la partie";
    document.getElementById("bannerDetail").textContent = "";
    document.getElementById("evalLine").innerHTML =
      `Évaluation initiale : <strong>${m.eval_before_txt}</strong> (${m.eval_before_desc})`;
    return;
  }

  if (m.is_branch) {
    const playerName = m.side_lbl === "Blancs" ? whitePlayer : blackPlayer;
    const posTxt = branch ? `${branchIdx + 1}/${branch.moves.length}` : "1/1";
    document.getElementById("moveTitle").innerHTML =
      `<span>Coup ${m.move_num} – ${playerName} (${m.side_lbl})</span>` +
      `<span class="branch-tag">🔀 Variante ${posTxt}</span>`;
  } else {
    document.getElementById("moveTitle").textContent = `Coup ${m.move_num} – ${m.player} (${m.side_lbl})`;
  }

  if (m.is_branch && !m.eval_final && !m.outcome && !m.is_best) {
    document.getElementById("lblPlayed").textContent = "Coup joué";
    document.getElementById("valPlayed").textContent = m.san;
    document.getElementById("valBest").textContent = m.best_san || "…";
    banner.style.color = "#9CA3AF";
    banner.style.background = "rgba(255,255,255,0.05)";
    banner.style.borderColor = "rgba(255,255,255,0.14)";
    document.getElementById("bannerLabel").textContent = sfFailed ? "● Mode hors ligne" : "● Analyse Stockfish en cours…";
    document.getElementById("bannerDetail").textContent = "";
    document.getElementById("evalLine").innerHTML =
      `Évaluation : <strong>${m.eval_before_txt}</strong> → <strong>…</strong>`;
    return;
  }

  document.getElementById("lblPlayed").textContent = `Coup joué (${m.arrow_name})`;
  document.getElementById("valPlayed").textContent = m.san;
  document.getElementById("valBest").textContent = m.best_san;

  if (m.label === "Imprécision") {
  banner.style.color = "#F2CC3D";
  banner.style.background = "rgba(230,184,0,0.12)";
  banner.style.borderColor = "rgba(230,184,0,0.42)";
} else if (m.label === "Erreur") {
  banner.style.color = "#F2994A";
  banner.style.background = "rgba(230,126,34,0.12)";
  banner.style.borderColor = "rgba(230,126,34,0.42)";
} else if (m.label === "Gaffe") {
  banner.style.color = "#EB6355";
  banner.style.background = "rgba(192,57,43,0.14)";
  banner.style.borderColor = "rgba(192,57,43,0.46)";
} else {
  banner.style.color = m.color;
  banner.style.background = `${m.color}1A`;
  banner.style.borderColor = `${m.color}66`;
}
  document.getElementById("bannerLabel").textContent = `● ${m.label}`;
  document.getElementById("bannerDetail").textContent = m.detail;
  if (m.is_branch && !m.eval_final && !m.outcome && !sfFailed) {
    document.getElementById("evalLine").innerHTML =
      `Évaluation : <strong>${m.eval_before_txt}</strong> → <strong>…</strong>`;
  } else {
    document.getElementById("evalLine").innerHTML =
      `Évaluation : <strong>${m.eval_before_txt}</strong> → ` +
      `<strong>${m.eval_after_txt}</strong> (${m.eval_after_desc})`;
  }
}

function render(animMode = "none", undoneMove = null) {
  const m = getActiveState();
  if (!m) return;

  const boardPieces = renderBoard({
    sqEl: document.getElementById("anSquares"),
    piecesEl: document.getElementById("anPieces"),
    fen: m.fen_after,
    lastUci: m.uci,
    selectedSq: interaction ? interaction.getSelectedSq() : null,
    legalTargets: interaction ? interaction.getLegalTargets() : [],
    flipped,
    pieces: PIECES,
    animMode,
    undoneUci: undoneMove ? undoneMove.uci : null,
  });

  const fenTurn = (m.fen_after.split(" ")[1] || "w") === "w" ? "white" : "black";
  renderPlayerBars({
    topEl: document.getElementById("anPlayerTop"),
    botEl: document.getElementById("anPlayerBot"),
    boardPieces,
    flipped,
    pieces: PIECES,
    players: PLAYERS,
    whiteClk: m.white_clk,
    blackClk: m.black_clk,
    baseTime: m.base_time,
    activeSide: (!m.is_branch && !m.outcome) ? fenTurn : null,
  });

  renderArrows(m);
  updateEvalBar(m);
  updateAnalysisPanel(m);

  document.getElementById("btnExitBranch").classList.toggle("visible", Boolean(branch));
  document.getElementById("plySlider").value = branch ? branch.anchorIdx : curIdx;
  document.getElementById("sliderLbl").textContent = m.slider_lbl;

  const outEl = document.getElementById("outcomePill");
  if (m.outcome) {
    outEl.textContent = `🏁 ${m.outcome}`;
    outEl.style.display = "block";
  } else {
    outEl.style.display = "none";
  }

  if (branch) {
    document.getElementById("btnFirst").disabled = false;
    document.getElementById("btnPrev").disabled = false;
    document.getElementById("btnNext").disabled = branchIdx >= branch.moves.length - 1;
    document.getElementById("btnLast").disabled = branchIdx >= branch.moves.length - 1;
  } else {
    document.getElementById("btnFirst").disabled = curIdx === 0;
    document.getElementById("btnPrev").disabled = curIdx === 0;
    document.getElementById("btnNext").disabled = curIdx === MOVES.length - 1;
    document.getElementById("btnLast").disabled = curIdx === MOVES.length - 1;
  }
}

function setupJumpBtn(id, label, tip, list) {
  const btn = document.getElementById(id);
  btn.textContent = `${label} (${list.length})`;
  btn.dataset.tip = tip;
  btn.disabled = list.length === 0;
  btn.onclick = () => {
    exitBranch(false);
    const nxt = list.find((i) => i > curIdx);
    goTo(nxt !== undefined ? nxt : list[0], "forward");
  };
}

function updateJumpButtons() {
  const targetSide = flipped ? "Noirs" : "Blancs";
  const targetPlayer = flipped ? blackPlayer : whitePlayer;
  const inaccIdx = MOVES.map((m, i) => (m.side_lbl === targetSide && m.cpl >= 50 && m.cpl < 100 ? i : -1)).filter((i) => i >= 0);
  const mistakeIdx = MOVES.map((m, i) => (m.side_lbl === targetSide && m.cpl >= 100 && m.cpl < 200 ? i : -1)).filter((i) => i >= 0);
  const blunderIdx = MOVES.map((m, i) => (m.side_lbl === targetSide && m.cpl >= 200 ? i : -1)).filter((i) => i >= 0);

  setupJumpBtn("btnInacc", "Imprécision", `Aller à la prochaine imprécision de ${targetPlayer}`, inaccIdx);
  setupJumpBtn("btnMistake", "Erreur", `Aller à la prochaine erreur de ${targetPlayer}`, mistakeIdx);
  setupJumpBtn("btnBlunder", "Gaffe", `Aller à la prochaine gaffe de ${targetPlayer}`, blunderIdx);
}

function refreshActiveBranchUI(node) {
  if (getActiveState() !== node) return;
  updateEvalBar(node);
  renderArrows(node);
  updateAnalysisPanel(node);
}

function triggerBranchEval(node) {
  if (!node || !node.is_branch) return;
  sfJobId += 1;
  const jobId = sfJobId;

  const runAfterEval = () => {
    if (jobId !== sfJobId || node.outcome) return;
    runSearch(
      jobId,
      node.fen_after,
      13,
      (res) => {
        node.next_best_uci = res.bestUci;
        node.next_best_san = res.bestSan;
        if (getActiveState() === node) {
          updateReplyRow(node);
        }
      },
      (res) => {
        if (jobId !== sfJobId) return;
        if (res) {
          node.eval_after = res.whiteCp;
          node.mate_after = res.whiteMate;
          node.white_pct = res.whitePct;
          node.depth = res.depth;
          node.next_best_uci = res.bestUci;
          node.next_best_san = res.bestSan;
        }
        node.eval_final = true;
        recomputeBranchClassification(node);
        refreshActiveBranchUI(node);
      },
    );
  };

  if (node.needs_before_sync || !node.orig_best_uci) {
    if (evalCache.has(node.fen_before)) {
      const c = evalCache.get(node.fen_before);
      node.eval_before = c.whiteCp;
      node.mate_before = c.whiteMate;
      node.sf_best_uci = c.bestUci;
      node.sf_best_san = c.bestSan;
      if (!node.orig_best_uci) {
        node.orig_best_uci = c.bestUci;
        node.orig_best_san = c.bestSan;
      }
      node.needs_before_sync = false;
      recomputeBranchClassification(node);
      refreshActiveBranchUI(node);
      runAfterEval();
    } else {
      runSearch(
        jobId,
        node.fen_before,
        14,
        (res) => {
          node.eval_before = res.whiteCp;
          node.mate_before = res.whiteMate;
          node.sf_best_uci = res.bestUci;
          node.sf_best_san = res.bestSan;
          if (!node.orig_best_uci) {
            node.orig_best_uci = res.bestUci;
            node.orig_best_san = res.bestSan;
          }
        },
        () => {
          if (jobId !== sfJobId) return;
          node.needs_before_sync = false;
          if (node.outcome) {
            recomputeBranchClassification(node);
            refreshActiveBranchUI(node);
          }
          runAfterEval();
        },
      );
    }
  } else {
    runAfterEval();
  }
}

function exitBranch(doRender = true) {
  if (!branch) return;
  const targetIdx = branch.anchorIdx;
  const undone = branchIdx === 0 ? branch.moves[0] : null;
  branch = null;
  branchIdx = -1;
  if (interaction) interaction.reset();
  cancelLiveEval();
  curIdx = targetIdx;
  if (doRender) render(undone ? "backward" : "none", undone);
}

function goTo(idx, animMode = "forward", fromSlider = false) {
  if (interaction) interaction.reset();
  cancelLiveEval();
  if (branch) {
    branch = null;
    branchIdx = -1;
  }
  const prevIdx = curIdx;
  const nextIdx = Math.max(0, Math.min(MOVES.length - 1, idx));
  const undoneMove = (animMode === "backward" && curIdx === nextIdx + 1) ? MOVES[curIdx] : null;
  curIdx = nextIdx;
  render(animMode, undoneMove);
  if (nextIdx !== prevIdx) {
    if (animMode === "backward") playSound("move", { throttleMs: fromSlider ? 65 : 0, interruptMove: true });
    else playMoveSound(MOVES[nextIdx], { fromSlider });
  }
}

function stepBack() {
  if (interaction) interaction.reset();
  if (branch) {
    if (branchIdx > 0) {
      const undone = branch.moves[branchIdx];
      branchIdx -= 1;
      render("backward", undone);
      playSound("move");
      if (!branch.moves[branchIdx].eval_final && !branch.moves[branchIdx].outcome) {
        triggerBranchEval(branch.moves[branchIdx]);
      }
    } else {
      exitBranch(true);
      playSound("move");
    }
    return;
  }
  goTo(curIdx - 1, "backward");
}

function stepForward() {
  if (interaction) interaction.reset();
  if (branch) {
    if (branchIdx < branch.moves.length - 1) {
      branchIdx += 1;
      render("forward", null);
      playMoveSound(branch.moves[branchIdx]);
      if (!branch.moves[branchIdx].eval_final && !branch.moves[branchIdx].outcome) {
        triggerBranchEval(branch.moves[branchIdx]);
      }
    }
    return;
  }
  goTo(curIdx + 1, "forward");
}

function stepLast() {
  if (interaction) interaction.reset();
  if (branch) {
    branchIdx = branch.moves.length - 1;
    render("none", null);
    if (!branch.moves[branchIdx].eval_final && !branch.moves[branchIdx].outcome) {
      triggerBranchEval(branch.moves[branchIdx]);
    }
    return;
  }
  goTo(MOVES.length - 1, "none");
}

function describeBranchOutcome(g, sideLbl) {
  if (g.isCheckmate()) return `Échec et mat – Victoire des ${sideLbl}`;
  if (g.isStalemate()) return "Partie nulle par pat";
  if (g.isInsufficientMaterial()) return "Partie nulle (matériel insuffisant)";
  if (g.isThreefoldRepetition()) return "Partie nulle par répétition";
  if (g.isDraw()) return "Partie nulle";
  return null;
}

function playUserMove(fromSq, toSq, promotion = undefined, fromDrag = false) {
  if (!ChessCtor) return;
  const curState = getActiveState();
  if (!curState) return;

  const g = new ChessCtor(curState.fen_after);
  let mv;
  try {
    mv = g.move({ from: fromSq, to: toSq, promotion });
  } catch (_) {
    return;
  }
  if (!mv) return;

  const uci = mv.from + mv.to + (mv.promotion || "");

  if (!branch && curIdx + 1 < MOVES.length && MOVES[curIdx + 1].uci === uci) {
    goTo(curIdx + 1, fromDrag ? "none" : "forward");
    return;
  }
  if (branch && branchIdx + 1 < branch.moves.length && branch.moves[branchIdx + 1].uci === uci) {
    branchIdx += 1;
    render(fromDrag ? "none" : "forward", null);
    playMoveSound(branch.moves[branchIdx]);
    if (!branch.moves[branchIdx].eval_final && !branch.moves[branchIdx].outcome) {
      triggerBranchEval(branch.moves[branchIdx]);
    }
    return;
  }

  let origBestUci = null;
  let origBestSan = null;
  if (!branch && curIdx + 1 < MOVES.length && MOVES[curIdx + 1].best_uci) {
    origBestUci = MOVES[curIdx + 1].best_uci;
    origBestSan = MOVES[curIdx + 1].best_san;
  } else if (branch && curState.next_best_uci) {
    origBestUci = curState.next_best_uci;
    origBestSan = curState.next_best_san;
  } else if (evalCache.has(curState.fen_after)) {
    const c = evalCache.get(curState.fen_after);
    origBestUci = c.bestUci;
    origBestSan = c.bestSan;
  }

  const isFromMainline = !branch;
  const playedMainlineBest = isFromMainline && curIdx + 1 < MOVES.length && MOVES[curIdx + 1].best_uci === uci;

  if (!branch) {
    branch = { anchorIdx: curIdx, moves: [] };
    branchIdx = -1;
  } else if (branchIdx < branch.moves.length - 1) {
    branch.moves = branch.moves.slice(0, branchIdx + 1);
  }

  const sideLbl = mv.color === "w" ? "Blancs" : "Noirs";
  const moveNum = parseInt(curState.fen_after.split(" ")[5] || "1", 10);
  const dots = mv.color === "w" ? "." : "...";
  const isMate = g.isCheckmate();
  const outcome = describeBranchOutcome(g, sideLbl);
  const checkmateSide = isMate ? sideLbl : null;

  let initEval = curState.eval_after;
  let initMate = curState.mate_after;
  let initPct = curState.white_pct;
  if (isMate) {
    initEval = mv.color === "w" ? 1000 : -1000;
    initMate = 0;
    initPct = mv.color === "w" ? 100.0 : 0.0;
  } else if (outcome) {
    initEval = 0;
    initMate = null;
    initPct = 50.0;
  }

  const [ebTxt, ebDesc] = formatEvalAndDesc(curState.eval_after, curState.mate_after, null);
  const [eaTxt, eaDesc] = formatEvalAndDesc(initEval, initMate, checkmateSide);

  const newNode = {
    is_branch: true,
    fen_before: curState.fen_after,
    fen_after: g.fen(),
    uci,
    san: mv.san,
    side_lbl: sideLbl,
    move_num: moveNum,
    slider_lbl: `Variante : ${moveNum}${dots} ${mv.san}`,
    eval_before: curState.eval_after,
    mate_before: curState.mate_after,
    eval_after: initEval,
    mate_after: initMate,
    white_pct: initPct,
    checkmate_side: checkmateSide,
    eval_before_txt: ebTxt,
    eval_before_desc: ebDesc,
    eval_after_txt: eaTxt,
    eval_after_desc: eaDesc,
    outcome,
    white_clk: curState.white_clk,
    black_clk: curState.black_clk,
    base_time: curState.base_time,
    orig_best_uci: origBestUci,
    orig_best_san: origBestSan,
    best_uci: origBestUci,
    best_san: origBestSan || "…",
    is_best: false,
    next_best_uci: null,
    next_best_san: null,
    cpl: 0,
    label: "",
    detail: "",
    color: "#4D8CC4",
    arrow_name: "en cours…",
    depth: 0,
    eval_final: Boolean(outcome),
    needs_before_sync: isFromMainline,
    played_mainline_best: playedMainlineBest,
    sf_best_uci: isFromMainline ? null : origBestUci,
    sf_best_san: isFromMainline ? null : origBestSan,
  };

  recomputeBranchClassification(newNode);
  branch.moves.push(newNode);
  branchIdx = branch.moves.length - 1;
  render(fromDrag ? "none" : "forward", null);
  playMoveSound(newNode);
  triggerBranchEval(newNode);
}

function loadGameData(args) {
  cancelLiveEval();
  branch = null;
  branchIdx = -1;
  curIdx = 0;
  flipped = Boolean(args.default_flip);
  document.getElementById("chkFlip").checked = flipped;
  if (interaction) interaction.reset();

  const rawMoves = args.moves || [];
  const firstMove = rawMoves[0];
  const hasClocks = Boolean(firstMove && firstMove.white_clk !== null && firstMove.white_clk !== undefined);
  const startState = firstMove ? {
    is_start: true,
    fen_after: firstMove.fen_before,
    uci: null,
    best_uci: null,
    best_san: "—",
    is_best: false,
    side_lbl: null,
    label: "Position de départ",
    detail: "",
    color: "#9CA3AF",
    arrow_name: "",
    slider_lbl: "Position de départ",
    eval_after: firstMove.eval_before,
    white_pct: Math.max(5.0, Math.min(95.0, cpToWinPct(firstMove.eval_before))),
    mate_after: null,
    checkmate_side: null,
    white_clk: hasClocks ? firstMove.base_time : null,
    black_clk: hasClocks ? firstMove.base_time : null,
    base_time: firstMove.base_time,
    cpl: 0,
    outcome: null,
    eval_before_txt: firstMove.eval_before_txt,
    eval_before_desc: firstMove.eval_before_desc,
  } : null;

  MOVES = startState ? [startState, ...rawMoves] : [];
  whitePlayer = (MOVES.find((m) => m.side_lbl === "Blancs") || {}).player || "Blancs";
  blackPlayer = (MOVES.find((m) => m.side_lbl === "Noirs") || {}).player || "Noirs";

  const rawPlayers = args.players_meta || {};
  PLAYERS = {
    white: {
      name: rawPlayers.white?.name || whitePlayer,
      avatar: rawPlayers.white?.avatar || null,
      eloLabel: rawPlayers.white?.elo ? `(~${rawPlayers.white.elo})` : "",
    },
    black: {
      name: rawPlayers.black?.name || blackPlayer,
      avatar: rawPlayers.black?.avatar || null,
      eloLabel: rawPlayers.black?.elo ? `(~${rawPlayers.black.elo})` : "",
    },
  };

  document.getElementById("plySlider").max = Math.max(0, MOVES.length - 1);
  updateJumpButtons();
  render("none", null);
}

export function mountAnalysis(args, chessCtor) {
  ChessCtor = chessCtor;
  if (args.pieces) PIECES = args.pieces;
  if (args.board_size) {
    boardSize = args.board_size;
    document.documentElement.style.setProperty("--board-size", `${boardSize}px`);
  }

  if (!mounted) {
    mounted = true;
    if (ChessCtor) ensureStockfish();

    interaction = bindBoardInteraction({
      boardEl: document.getElementById("anBoard"),
      promoBackdrop: document.getElementById("anPromoBackdrop"),
      promoMenu: document.getElementById("anPromoMenu"),
      getChessCtor: () => ChessCtor,
      getPieces: () => PIECES,
      isFlipped: () => flipped,
      canInteract: () => Boolean(getActiveState()),
      getFen: () => getActiveState()?.fen_after,
      onSelectionChange: () => render("none", null),
      onMove: (fromSq, toSq, promo, fromDrag) => playUserMove(fromSq, toSq, promo, fromDrag),
    });

    document.getElementById("btnFirst").onclick = () => goTo(0, "none");
    document.getElementById("btnPrev").onclick = stepBack;
    document.getElementById("btnNext").onclick = stepForward;
    document.getElementById("btnLast").onclick = stepLast;
    document.getElementById("btnExitBranch").onclick = () => exitBranch(true);
    const btnReply = document.getElementById("btnBestReply");
    btnReply.onclick = () => {
      const m = getActiveState();
      const reply = getBestReply(m);
      if (!reply || !reply.uci) return;
      playUserMove(
        reply.uci.slice(0, 2),
        reply.uci.slice(2, 4),
        reply.uci.length > 4 ? reply.uci[4] : undefined,
        false,
      );
    };
    document.getElementById("plySlider").oninput = (e) => goTo(parseInt(e.target.value, 10), "none", true);
    document.getElementById("chkFlip").onchange = (e) => {
      flipped = e.target.checked;
      if (interaction) interaction.reset();
      updateJumpButtons();
      render("none", null);
    };

    bindSoundButton(document.getElementById("anBtnSound"));

    window.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { e.preventDefault(); stepBack(); }
      if (e.key === "ArrowRight") { e.preventDefault(); stepForward(); }
      if (e.key === "Escape" && branch) { e.preventDefault(); exitBranch(true); }
    });
    window.addEventListener("resize", () => setFrameHeight(boardSize + 135));
  }

  const sig = args.game_sig || String((args.moves || []).length);
  if (sig !== lastGameSig) {
    lastGameSig = sig;
    loadGameData(args);
  }
  requestAnimationFrame(() => setFrameHeight(boardSize + 135));
}