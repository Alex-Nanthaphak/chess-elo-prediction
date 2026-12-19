import {
  parseFen,
  sqName,
  renderBoard,
  renderPlayerBars,
  bindBoardInteraction,
  createStockfishWorker,
  sendToStreamlit,
  setFrameHeight,
  playSound,
  bindSoundButton,
} from "./common.js";

const BOT_LEVELS = {
  "600":  { label: "Novice",             eloTag: "~600",  limit: false, skill: 0,  multiPv: 5, depth: 2, randomRate: 0.28, weights: [0.10, 0.18, 0.24, 0.24, 0.24] },
  "1000": { label: "Débutant",           eloTag: "~1000", limit: false, skill: 0,  multiPv: 4, depth: 4, randomRate: 0.08, weights: [0.28, 0.30, 0.24, 0.18] },
  "1400": { label: "Intermédiaire",      eloTag: "~1400", limit: true,  uciElo: 1350, skill: 3,  multiPv: 2, depth: 6, weights: [0.80, 0.20] },
  "1700": { label: "Avancé",             eloTag: "~1700", limit: true,  uciElo: 1550, skill: 5,  multiPv: 1, movetime: 250 },
  "2000": { label: "Expert",             eloTag: "~2000", limit: true,  uciElo: 1850, skill: 9,  multiPv: 1, movetime: 350 },
  "2300": { label: "Maître",             eloTag: "~2300", limit: true,  uciElo: 2150, skill: 13, multiPv: 1, movetime: 450 },
  "2500": { label: "Grand Maître",       eloTag: "~2500", limit: true,  uciElo: 2400, skill: 16, multiPv: 1, movetime: 550 },
  "2800": { label: "Super Grand Maître", eloTag: "~2800", limit: true,  uciElo: 2750, skill: 19, multiPv: 1, movetime: 700 },
  "max":  { label: "Stockfish",          eloTag: "~3100", limit: false, skill: 20, multiPv: 1, movetime: 900 },
};

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

let mounted = false;
let ChessCtor = null;
let PIECES = {};
let boardSize = 500;
let interaction = null;

let chess = null;
let mode = "bot";
let levelKey = "600";
let humanColor = "w";
let flipped = false;

let baseSec = 600;
let incSec = 0;
let hasClock = true;
let whiteClk = 600;
let blackClk = 600;
let clockTimer = null;
let lastTick = 0;
let lowTimePlayedWhite = false;
let lowTimePlayedBlack = false;

let history = [];
let savedGames = [];
let viewIdx = 0; // 0 = position de départ, history.length = position en direct
let gameOver = false;
let resultStr = "*";
let termination = "Normal";
let endReason = "";

// Abandon sur évaluation Stockfish (≤ -800 cp ou mat forcé maintenu 2 tours consécutifs après 10 coups)
let botResignOffered = false;
let botDownStreak = 0;
let pendingBotMove = null;

// Stockfish Web Worker
let sf = null;
let sfFailed = false;
let botThinking = false;
let botJobId = 0;
let activeBotJob = null;

function archiveCurrentGameIfEligible() {
  if (history.length < 20) return;
  savedGames.push({
    pgn: buildPgn(),
    isBot: mode === "bot",
  });
}

function syncHeight() {
  requestAnimationFrame(() => setFrameHeight(boardSize + 108));
}

function configureBotJob(job) {
  if (!sf || !sf.isReady() || job.id !== botJobId) return;
  job.state = "waiting_ready";
  const cfg = job.cfg;
  sf.post("stop");
  sf.post(`setoption name MultiPV value ${cfg.multiPv || 1}`);
  sf.post(`setoption name Skill Level value ${cfg.skill ?? 10}`);
  sf.post(`setoption name UCI_LimitStrength value ${cfg.limit ? "true" : "false"}`);
  if (cfg.limit && cfg.uciElo) sf.post(`setoption name UCI_Elo value ${cfg.uciElo}`);
  sf.post("isready");
}

function dispatchBotSearch(job) {
  if (!sf || !sf.isReady() || job.id !== botJobId) return;
  job.state = "searching";
  const cfg = job.cfg;
  sf.post(`position fen ${job.fen}`);
  if (cfg.depth) sf.post(`go depth ${cfg.depth}`);
  else sf.post(`go movetime ${cfg.movetime || 400}`);
}

function ensureStockfish() {
  if (sf || sfFailed) return;
  sf = createStockfishWorker({
    onReady: () => {
      if (!activeBotJob || activeBotJob.id !== botJobId) return;
      if (activeBotJob.state === "waiting_init") configureBotJob(activeBotJob);
      else if (activeBotJob.state === "waiting_ready") dispatchBotSearch(activeBotJob);
    },
    onFail: () => {
      sfFailed = true;
      if (activeBotJob) playFallbackBotMove(activeBotJob);
    },
    onLine: (line) => {
      if (!activeBotJob || activeBotJob.id !== botJobId) return;
      if (line.startsWith("info ")) {
        const mpvMatch = line.match(/\bmultipv (\d+)/);
        const rank = mpvMatch ? parseInt(mpvMatch[1], 10) : 1;

        if (line.includes(" pv ")) {
          const pvMatch = line.match(/\bpv ([a-h][1-8][a-h][1-8][qrbn]?)/);
          if (pvMatch) activeBotJob.pvMoves.set(rank, pvMatch[1]);
        }
        if (
          rank === 1 &&
          line.includes(" score ") &&
          !line.includes("upperbound") &&
          !line.includes("lowerbound")
        ) {
          const sMatch = line.match(/\bscore (cp|mate) (-?\d+)/);
          if (sMatch) {
            activeBotJob.evalKind = sMatch[1];
            activeBotJob.evalVal = parseInt(sMatch[2], 10);
          }
        }
        return;
      }
      if (line.startsWith("bestmove")) {
        const bm = line.split(/\s+/)[1];
        const job = activeBotJob;
        activeBotJob = null;
        finishBotJob(job, bm);
      }
    },
  });
}

function pickWeightedMove(job, bestmove) {
  const cfg = job.cfg;
  const moves = [];
  for (let k = 1; k <= (cfg.multiPv || 1); k++) {
    if (job.pvMoves.has(k)) moves.push(job.pvMoves.get(k));
  }
  if (moves.length <= 1 || !cfg.weights) return bestmove;

  const r = Math.random();
  let acc = 0;
  const sliced = cfg.weights.slice(0, moves.length);
  const total = sliced.reduce((a, b) => a + b, 0) || 1;
  for (let i = 0; i < moves.length; i++) {
    acc += sliced[i] / total;
    if (r <= acc) return moves[i];
  }
  return moves[moves.length - 1];
}

function playFallbackBotMove(job) {
  if (job.id !== botJobId || gameOver || !chess) return;
  const legal = chess.moves({ verbose: true });
  botThinking = false;
  if (!legal.length) return;
  const pick = legal[Math.floor(Math.random() * legal.length)];
  executeMove(pick.from, pick.to, pick.promotion, false);
}

function finishBotJob(job, bestmove) {
  if (job.id !== botJobId || gameOver) {
    botThinking = false;
    updateStatus();
    return;
  }
  const chosen = pickWeightedMove(job, bestmove);

  if (job.evalKind) {
    const isLost =
      (job.evalKind === "cp" && job.evalVal <= -800) ||
      (job.evalKind === "mate" && job.evalVal < 0);
    botDownStreak = isLost ? botDownStreak + 1 : 0;
  }

  if (!botResignOffered && history.length >= 20 && botDownStreak >= 2) {
    botResignOffered = true;
    botThinking = false;
    pendingBotMove = chosen;
    stopClock();
    document.getElementById("resignOffer").classList.remove("hidden");
    updateStatus();
    syncHeight();
    return;
  }

  const elapsed = performance.now() - job.startedAt;
  const delay = Math.max(0, 420 - elapsed);

  setTimeout(() => {
    if (job.id !== botJobId || gameOver) return;
    botThinking = false;
    if (chosen && chosen !== "(none)" && chosen.length >= 4) {
      executeMove(chosen.slice(0, 2), chosen.slice(2, 4), chosen[4] || undefined, false);
    } else {
      playFallbackBotMove(job);
    }
  }, delay);
}

function requestBotMove() {
  if (mode !== "bot" || gameOver || !chess || chess.turn() === humanColor) return;
  botJobId += 1;
  const jobId = botJobId;
  const cfg = BOT_LEVELS[levelKey] || BOT_LEVELS["600"];
  botThinking = true;
  updateStatus();

  if (cfg.randomRate && Math.random() < cfg.randomRate) {
    const legal = chess.moves({ verbose: true });
    if (legal.length) {
      const pick = legal[Math.floor(Math.random() * legal.length)];
      setTimeout(() => {
        if (jobId !== botJobId || gameOver) return;
        botThinking = false;
        executeMove(pick.from, pick.to, pick.promotion, false);
      }, 480);
      return;
    }
  }

  const job = {
    id: jobId,
    fen: chess.fen(),
    cfg,
    pvMoves: new Map(),
    evalKind: null,
    evalVal: null,
    startedAt: performance.now(),
    state: "waiting_init",
  };
  activeBotJob = job;

  if (sfFailed) {
    setTimeout(() => playFallbackBotMove(job), 450);
    return;
  }

  ensureStockfish();
  if (sf && sf.isReady()) {
    configureBotJob(job);
  }
}

function cancelBot() {
  botJobId += 1;
  activeBotJob = null;
  botThinking = false;
  if (sf && sf.isReady()) sf.post("stop");
}

function stopClock() {
  if (clockTimer) {
    clearInterval(clockTimer);
    clockTimer = null;
  }
}

function startClockIfNeeded() {
  stopClock();
  if (!hasClock || gameOver || history.length < 2) return;
  lastTick = performance.now();
  clockTimer = setInterval(() => {
    if (gameOver || !hasClock) { stopClock(); return; }
    const now = performance.now();
    const dt = (now - lastTick) / 1000.0;
    lastTick = now;

    if (chess.turn() === "w") {
    whiteClk = Math.max(0, whiteClk - dt);
    if (!lowTimePlayedWhite && whiteClk > 0 && whiteClk < 10 && (mode !== "bot" || humanColor === "w")) {
      lowTimePlayedWhite = true;
      playSound("lowtime");
    }
    if (whiteClk <= 0) {
      endGame("0-1", "Time forfeit", "Temps écoulé – Victoire des Noirs");
      return;
    }
  } else {
    blackClk = Math.max(0, blackClk - dt);
    if (!lowTimePlayedBlack && blackClk > 0 && blackClk < 10 && (mode !== "bot" || humanColor === "b")) {
      lowTimePlayedBlack = true;
      playSound("lowtime");
    }
    if (blackClk <= 0) {
      endGame("1-0", "Time forfeit", "Temps écoulé – Victoire des Blancs");
      return;
    }
  }
    updateBarsOnly();
  }, 100);
}

function formatPgnClock(sec) {
  const s = Math.max(0, sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${h}:${String(m).padStart(2, "0")}:${rem}`;
}

function parseCadenceSetting() {
  const val = document.getElementById("selCadence").value;
  if (val === "none") {
    hasClock = false;
    baseSec = 0;
    incSec = 0;
  } else {
    const [b, i] = val.split("+").map(Number);
    hasClock = true;
    baseSec = b;
    incSec = i || 0;
  }
  whiteClk = baseSec;
  blackClk = baseSec;
}

function getPlayersMeta() {
  if (mode === "self") {
    return {
      white: { name: "Blancs", eloLabel: "" },
      black: { name: "Noirs", eloLabel: "" },
    };
  }
  const cfg = BOT_LEVELS[levelKey] || BOT_LEVELS["600"];
  if (humanColor === "w") {
    return {
      white: { name: "Vous", eloLabel: "" },
      black: { name: cfg.label, eloLabel: `(${cfg.eloTag})` },
    };
  }
  return {
    white: { name: cfg.label, eloLabel: `(${cfg.eloTag})` },
    black: { name: "Vous", eloLabel: "" },
  };
}

function getViewedFen() {
  if (viewIdx === 0 || history.length === 0) return START_FEN;
  return history[viewIdx - 1].fen;
}

function goToView(idx, animMode = "none") {
  const prev = viewIdx;
  const next = Math.max(0, Math.min(history.length, idx));
  if (next === prev) return;
  if (interaction) interaction.reset();
  const undoneUci = (animMode === "backward" && prev === next + 1) ? history[next].uci : null;
  viewIdx = next;
  render(animMode, undoneUci);
  if (animMode === "backward" || viewIdx === 0) {
    playSound("move", { interruptMove: true });
  } else {
    const san = String(history[viewIdx - 1].san || "");
    playSound(san.includes("x") ? "capture" : "move", { interruptMove: true });
  }
}

function updateBarsOnly(boardPieces = null) {
  if (!chess) return;
  const piecesArr = boardPieces || parseFen(getViewedFen());
  const activeSide = (!gameOver && !pendingBotMove && history.length >= 2)
    ? (chess.turn() === "w" ? "white" : "black")
    : null;

  renderPlayerBars({
    topEl: document.getElementById("plPlayerTop"),
    botEl: document.getElementById("plPlayerBot"),
    boardPieces: piecesArr,
    flipped,
    pieces: PIECES,
    players: getPlayersMeta(),
    whiteClk: hasClock ? whiteClk : null,
    blackClk: hasClock ? blackClk : null,
    baseTime: hasClock ? baseSec : null,
    activeSide,
    showTenthsAlwaysUnder20: true,
  });
}

function updateStatus() {
  const box = document.getElementById("statusBox");
  const txt = document.getElementById("statusText");
  const cnt = document.getElementById("moveCount");
  const fullMoves = Math.floor(history.length / 2);
  const humanStarted =
    mode === "bot" && humanColor === "b"
      ? history.length >= 2
      : history.length >= 1;
  const started = humanStarted || gameOver;
  const hideStatus = !started && !botThinking && history.length === 0;

  const settingsEl = document.getElementById("settingsCard");
  const statusEl = document.getElementById("statusBox");
  const prevSettingsHidden = settingsEl.classList.contains("hidden");
  const prevStatusHidden = statusEl.classList.contains("hidden");

  settingsEl.classList.toggle("hidden", started);
  document.getElementById("plNavRow").classList.toggle("hidden", !started);
  document.getElementById("plActionRow").classList.toggle("hidden", !started);
  statusEl.classList.toggle("hidden", hideStatus);

  if (prevSettingsHidden !== started || prevStatusHidden !== hideStatus) {
    syncHeight();
  }

  if (viewIdx < history.length) {
    const viewLbl = viewIdx === 0 ? "Début" : `Coup ${Math.ceil(viewIdx / 2)}`;
    cnt.textContent = `${viewLbl} / ${fullMoves}`;
  } else {
    cnt.textContent = `${fullMoves} coup${fullMoves > 1 ? "s" : ""}`;
  }
  box.classList.remove("over", "thinking");

  if (gameOver) {
    box.classList.add("over");
    txt.textContent = `🏁 ${endReason}`;
  } else if (botThinking) {
    box.classList.add("thinking");
    txt.textContent = "L'ordinateur réfléchit…";
  } else if (pendingBotMove) {
    txt.textContent = "L'ordinateur propose d'abandonner";
  } else {
    const turnLbl = chess && chess.turn() === "w" ? "Blancs" : "Noirs";
    const checkSuffix = chess && chess.inCheck() ? " (échec)" : "";
    txt.textContent = `Aux ${turnLbl} de jouer${checkSuffix}`;
  }

  document.getElementById("btnResign").disabled = gameOver || history.length === 0;
  document.getElementById("plBtnFirst").disabled = viewIdx === 0;
  document.getElementById("plBtnPrev").disabled = viewIdx === 0;
  document.getElementById("plBtnNext").disabled = viewIdx >= history.length;
  document.getElementById("plBtnLast").disabled = viewIdx >= history.length;

  const currentValid = history.length >= 20 ? 1 : 0;
  const totalGames = savedGames.length + currentValid;
  const estBtn = document.getElementById("btnEstimate");
  estBtn.disabled = totalGames === 0;
  estBtn.textContent =
    totalGames > 1
      ? `Prédire le classement Elo (${totalGames} parties)`
      : "Prédire le classement Elo";

  const seriesBar = document.getElementById("seriesBar");
  seriesBar.classList.toggle("hidden", savedGames.length === 0);
  if (savedGames.length > 0) {
    const n = savedGames.length;
    const suffix = currentValid ? " (+ partie en cours)" : "";
    document.getElementById("seriesText").textContent =
      `📁 ${n} partie${n > 1 ? "s" : ""} en mémoire${suffix}`;
  }

  const hint = document.getElementById("estimateHint");
  if (totalGames === 0) {
    const rem = 10 - fullMoves;
    hint.textContent = `Encore ${rem} coup${rem > 1 ? "s" : ""} complet${rem > 1 ? "s" : ""} avant de pouvoir prédire l'Elo.`;
  } else if (totalGames === 1) {
    hint.textContent = "1 partie prête (enchaînez 2 à 5 parties de même cadence pour affiner la prédiction).";
  } else {
    hint.textContent = `${totalGames} parties prêtes pour l'analyse Stockfish et la prédiction CatBoost.`;
  }
}

function render(animMode = "none", undoneUci = null) {
  if (!chess) return;
  const viewedFen = getViewedFen();
  const isLive = viewIdx === history.length;
  const last = viewIdx > 0 ? history[viewIdx - 1] : null;

  let checkSq = null;
  const checkBoard = isLive ? chess : (ChessCtor ? new ChessCtor(viewedFen) : null);
  if (checkBoard && checkBoard.inCheck()) {
    const kSym = checkBoard.turn() === "w" ? "K" : "k";
    const kPiece = parseFen(viewedFen).find((p) => p.sym === kSym);
    if (kPiece) checkSq = sqName(kPiece.file, kPiece.rank);
  }

  const boardPieces = renderBoard({
    sqEl: document.getElementById("plSquares"),
    piecesEl: document.getElementById("plPieces"),
    fen: viewedFen,
    lastUci: last ? last.uci : null,
    selectedSq: isLive && interaction ? interaction.getSelectedSq() : null,
    legalTargets: isLive && interaction ? interaction.getLegalTargets() : [],
    checkSq,
    flipped,
    pieces: PIECES,
    animMode,
    undoneUci,
  });

  updateBarsOnly(boardPieces);
  updateStatus();
}

function startNewGame() {
  if (!ChessCtor) return;
  cancelBot();
  stopClock();
  if (interaction) interaction.reset();

  mode = document.getElementById("selMode").value;
  levelKey = document.getElementById("selLevel").value;
  const sideSel = document.getElementById("selSide").value;
  humanColor = sideSel === "r" ? (Math.random() < 0.5 ? "w" : "b") : sideSel;
  flipped = mode === "bot" && humanColor === "b";

  botResignOffered = false;
  botDownStreak = 0;
  pendingBotMove = null;
  lowTimePlayedWhite = false;
  lowTimePlayedBlack = false;
  document.getElementById("resignOffer").classList.add("hidden");
  document.getElementById("botConfigRow").classList.toggle("hidden", mode !== "bot");
  parseCadenceSetting();

  chess = new ChessCtor();
  history = [];
  viewIdx = 0;
  gameOver = false;
  resultStr = "*";
  termination = "Normal";
  endReason = "";

  render("none");
  syncHeight();
  if (mode === "bot" && humanColor === "b") {
    requestBotMove();
  }
}

function endGame(res, term, reason) {
  cancelBot();
  stopClock();
  if (interaction) interaction.reset();
  pendingBotMove = null;
  document.getElementById("resignOffer").classList.add("hidden");
  gameOver = true;
  resultStr = res;
  termination = term;
  endReason = reason;
  render("none");
  syncHeight();
  setTimeout(() => {
    if (res === "1/2-1/2") {
      playSound("draw");
    } else if (mode === "bot") {
      const humanWon = (res === "1-0" && humanColor === "w") || (res === "0-1" && humanColor === "b");
      playSound(humanWon ? "victory" : "defeat");
    } else {
      playSound("victory");
    }
  }, 120);
}

function checkGameEnd(lastColor) {
  if (chess.isCheckmate()) {
    const winner = lastColor === "w" ? "Blancs" : "Noirs";
    endGame(lastColor === "w" ? "1-0" : "0-1", "Normal", `Échec et mat – Victoire des ${winner}`);
    return true;
  }
  if (chess.isStalemate()) { endGame("1/2-1/2", "Normal", "Partie nulle par pat"); return true; }
  if (chess.isThreefoldRepetition()) { endGame("1/2-1/2", "Normal", "Partie nulle par répétition"); return true; }
  if (chess.isInsufficientMaterial()) { endGame("1/2-1/2", "Normal", "Partie nulle (matériel insuffisant)"); return true; }
  if (chess.isDraw()) { endGame("1/2-1/2", "Normal", "Partie nulle"); return true; }
  return false;
}

function executeMove(fromSq, toSq, promotion, fromDrag) {
  if (!chess || gameOver) return false;

  let mv;
  try {
    mv = chess.move({ from: fromSq, to: toSq, promotion });
  } catch (_) {
    return false;
  }
  if (!mv) return false;

  if (hasClock && history.length >= 2) {
    if (mv.color === "w") whiteClk += incSec;
    else blackClk += incSec;
  }

  const moveClk = hasClock ? (mv.color === "w" ? whiteClk : blackClk) : null;
  history.push({
    san: mv.san,
    uci: mv.from + mv.to + (mv.promotion || ""),
    color: mv.color,
    fen: chess.fen(),
    clk: moveClk,
  });
  viewIdx = history.length;

  playSound(mv.captured ? "capture" : "move");

  if (!checkGameEnd(mv.color)) {
    startClockIfNeeded();
    render(fromDrag ? "none" : "forward");
    if (mode === "bot" && chess.turn() !== humanColor) {
      requestBotMove();
    }
  }
  return true;
}

function resignGame() {
  if (gameOver || history.length === 0) return;
  const loser = mode === "bot" ? humanColor : chess.turn();
  const res = loser === "w" ? "0-1" : "1-0";
  const winner = loser === "w" ? "Noirs" : "Blancs";
  endGame(res, "Normal", `Abandon – Victoire des ${winner}`);
}

function buildPgn() {
  const players = getPlayersMeta();
  const now = new Date();
  const dateStr = `${now.getFullYear()}.${String(now.getMonth() + 1).padStart(2, "0")}.${String(now.getDate()).padStart(2, "0")}`;
  const finalRes = gameOver ? resultStr : "1/2-1/2";

  const headers = [
    `[Event "Partie en direct"]`,
    `[Site "Streamlit"]`,
    `[Date "${dateStr}"]`,
    `[White "${players.white.name}"]`,
    `[Black "${players.black.name}"]`,
    `[Result "${finalRes}"]`,
    `[Termination "${termination}"]`,
  ];
  if (hasClock) headers.push(`[TimeControl "${baseSec}+${incSec}"]`);

  const tokens = [];
  for (let i = 0; i < history.length; i++) {
    const m = history[i];
    if (i % 2 === 0) tokens.push(`${Math.floor(i / 2) + 1}.`);
    tokens.push(m.san);
    if (hasClock && m.clk !== null && (mode !== "bot" || m.color === humanColor)) {
      tokens.push(`{ [%clk ${formatPgnClock(m.clk)}] }`);
    }
  }
  tokens.push(finalRes);
  return `${headers.join("\n")}\n\n${tokens.join(" ")}`;
}

export function mountPlay(args, chessCtor) {
  ChessCtor = chessCtor;
  if (args.pieces) PIECES = args.pieces;
  if (args.board_size) {
    boardSize = args.board_size;
    document.documentElement.style.setProperty("--board-size", `${boardSize}px`);
  }

  if (!mounted) {
    mounted = true;
    ensureStockfish();

    interaction = bindBoardInteraction({
      boardEl: document.getElementById("plBoard"),
      promoBackdrop: document.getElementById("plPromoBackdrop"),
      promoMenu: document.getElementById("plPromoMenu"),
      getChessCtor: () => ChessCtor,
      getPieces: () => PIECES,
      isFlipped: () => flipped,
      canInteract: () => Boolean(
        chess &&
        viewIdx === history.length &&
        !gameOver &&
        !botThinking &&
        !pendingBotMove &&
        (mode !== "bot" || chess.turn() === humanColor)
      ),
      getFen: () => chess?.fen(),
      onSelectionChange: () => render("none"),
      onMove: (fromSq, toSq, promo, fromDrag) => executeMove(fromSq, toSq, promo, fromDrag),
    });

    document.getElementById("selMode").onchange = startNewGame;
    document.getElementById("selCadence").onchange = startNewGame;
    document.getElementById("selLevel").onchange = startNewGame;
    document.getElementById("selSide").onchange = startNewGame;

    document.getElementById("plBtnFirst").onclick = () => goToView(0, "none");
    document.getElementById("plBtnPrev").onclick = () => goToView(viewIdx - 1, "backward");
    document.getElementById("plBtnNext").onclick = () => goToView(viewIdx + 1, "forward");
    document.getElementById("plBtnLast").onclick = () => goToView(history.length, "none");

    document.getElementById("btnResign").onclick = resignGame;

    bindSoundButton(document.getElementById("plBtnSound"));

    window.addEventListener("keydown", (e) => {
      if (e.target && e.target.tagName === "SELECT") return;
      if (e.key === "ArrowLeft") { e.preventDefault(); goToView(viewIdx - 1, "backward"); }
      if (e.key === "ArrowRight") { e.preventDefault(); goToView(viewIdx + 1, "forward"); }
    });

    document.getElementById("btnAcceptResign").onclick = () => {
      const res = humanColor === "w" ? "1-0" : "0-1";
      const winner = humanColor === "w" ? "Blancs" : "Noirs";
      endGame(res, "Normal", `Abandon de l'ordinateur – Victoire des ${winner}`);
    };

    document.getElementById("btnContinueGame").onclick = () => {
      document.getElementById("resignOffer").classList.add("hidden");
      const moveToPlay = pendingBotMove;
      pendingBotMove = null;
      syncHeight();
      if (moveToPlay && moveToPlay !== "(none)" && moveToPlay.length >= 4) {
        executeMove(moveToPlay.slice(0, 2), moveToPlay.slice(2, 4), moveToPlay[4] || undefined, false);
      } else {
        requestBotMove();
      }
    };

    document.getElementById("btnNew").onclick = () => {
      archiveCurrentGameIfEligible();
      startNewGame();
    };

    document.getElementById("btnClearSeries").onclick = () => {
      savedGames = [];
      updateStatus();
      syncHeight();
    };

    document.getElementById("btnEstimate").onclick = () => {
      const pgns = savedGames.map((g) => g.pgn);
      if (history.length >= 20) pgns.push(buildPgn());
      if (!pgns.length) return;
      const hasBotGame = mode === "bot" || savedGames.some((g) => g.isBot);
      sendToStreamlit("streamlit:setComponentValue", {
        value: {
          pgn: pgns.join("\n\n"),
          main_player: hasBotGame ? "Vous" : "Blancs",
          nonce: Date.now(),
        },
      });
    };

    window.addEventListener("resize", syncHeight);
    startNewGame();
  } else {
    syncHeight();
  }
}