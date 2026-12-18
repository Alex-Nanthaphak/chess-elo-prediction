export const FILES = "abcdefgh";
export const START_COUNTS = { P: 8, N: 2, B: 2, R: 2, Q: 1, p: 8, n: 2, b: 2, r: 2, q: 1 };
export const MAT_VALS = { p: 1, n: 3, b: 3, r: 5, q: 9 };
export const CLOCK_SVG =
  `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7">` +
  `<circle cx="8" cy="8" r="6.5"/><path d="M8 4.5V8l2.5 1.5" stroke-linecap="round"/></svg>`;

export function sendToStreamlit(type, data = {}) {
  window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type }, data), "*");
}

export function setFrameHeight(minHeight = 620) {
  const h = Math.max(minHeight, document.body.scrollHeight + 12);
  sendToStreamlit("streamlit:setFrameHeight", { height: h });
}

export async function loadChessJs() {
  for (const url of [
    "https://cdn.jsdelivr.net/npm/chess.js@1.0.0-beta.8/+esm",
    "https://esm.sh/chess.js@1.0.0-beta.8",
  ]) {
    try {
      const mod = await import(url);
      if (mod && mod.Chess) return mod.Chess;
    } catch (_) {}
  }
  return null;
}

export function cpToWinPct(cp) {
  return 50.0 + 50.0 * (2.0 / (1.0 + Math.exp(-0.00368208 * cp)) - 1.0);
}

export function parseSq(sq) {
  return { file: sq.charCodeAt(0) - 97, rank: parseInt(sq[1], 10) - 1 };
}

export function sqName(file, rank) {
  return FILES[file] + String(rank + 1);
}

export function toScreen(file, rank, flipped) {
  return flipped ? { col: 7 - file, row: rank } : { col: file, row: 7 - rank };
}

export function screenToBoard(col, row, flipped) {
  return flipped ? { file: 7 - col, rank: row } : { file: col, rank: 7 - row };
}

export function pointerToSquare(boardEl, clientX, clientY, flipped) {
  const rect = boardEl.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  if (x < 0 || y < 0 || x >= rect.width || y >= rect.height) return null;
  const col = Math.min(7, Math.max(0, Math.floor((x / rect.width) * 8)));
  const row = Math.min(7, Math.max(0, Math.floor((y / rect.height) * 8)));
  const { file, rank } = screenToBoard(col, row, flipped);
  return sqName(file, rank);
}

export function parseFen(fen) {
  const out = [];
  const rows = fen.split(" ")[0].split("/");
  for (let r = 0; r < 8; r++) {
    let f = 0;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") f += parseInt(ch, 10);
      else {
        out.push({ sym: ch, file: f, rank: 7 - r });
        f++;
      }
    }
  }
  return out;
}

export function slidePiece(el, fFile, fRank, tFile, tRank, flipped, durationMs = 170) {
  if (!el) return;
  const sFrom = toScreen(fFile, fRank, flipped);
  const sTo = toScreen(tFile, tRank, flipped);
  el.style.transition = "none";
  el.style.transform = `translate(${(sFrom.col - sTo.col) * 100}%, ${(sFrom.row - sTo.row) * 100}%)`;
  void el.offsetWidth;
  el.style.transition = `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
  el.style.transform = "translate(0, 0)";
}

export function formatClock(sec, showTenthsAlwaysUnder20 = false) {
  if (sec === null || sec === undefined) return "";
  const s = Math.max(0, sec);
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (hrs > 0) return `${hrs}:${String(mins).padStart(2, "0")}:${String(Math.floor(rem)).padStart(2, "0")}`;
  if (s < 20 && (showTenthsAlwaysUnder20 || Math.abs(rem - Math.round(rem)) > 0.01)) {
    return `${mins}:${rem.toFixed(1).padStart(4, "0")}`;
  }
  return `${mins}:${String(Math.floor(rem)).padStart(2, "0")}`;
}

export function renderBoard({
  sqEl,
  piecesEl,
  fen,
  lastUci = null,
  selectedSq = null,
  legalTargets = [],
  checkSq = null,
  flipped = false,
  pieces = {},
  animMode = "none",
  undoneUci = null,
}) {
  const fromSq = lastUci ? parseSq(lastUci.slice(0, 2)) : null;
  const toSq = lastUci ? parseSq(lastUci.slice(2, 4)) : null;
  const legalMap = new Map(legalTargets.map((mv) => [mv.to, mv]));

  sqEl.innerHTML = "";
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const { file, rank } = screenToBoard(col, row, flipped);
      const sqStr = sqName(file, rank);
      const isLight = (file + rank) % 2 === 1;
      const isLast = Boolean(
        fromSq && toSq && (
          (file === fromSq.file && rank === fromSq.rank) ||
          (file === toSq.file && rank === toSq.rank)
        )
      );
      const cls = ["sq", isLight ? "light" : "dark"];
      if (isLast) cls.push("last");
      if (selectedSq === sqStr) cls.push("selected");
      if (checkSq === sqStr) cls.push("check");
      if (legalMap.has(sqStr)) cls.push(legalMap.get(sqStr).captured ? "legal-cap" : "legal-empty");

      const div = document.createElement("div");
      div.className = cls.join(" ");
      div.dataset.sq = sqStr;
      const txtColor = isLight ? "#B58863" : "#F0D9B5";
      if (col === 0) div.innerHTML += `<span class="coord coord-rank" style="color:${txtColor}">${rank + 1}</span>`;
      if (row === 7) div.innerHTML += `<span class="coord coord-file" style="color:${txtColor}">${FILES[file]}</span>`;
      sqEl.appendChild(div);
    }
  }

  piecesEl.innerHTML = "";
  const boardPieces = parseFen(fen);
  const domBySq = {};
  const symBySq = {};

  for (const p of boardPieces) {
    const s = toScreen(p.file, p.rank, flipped);
    const img = document.createElement("img");
    img.src = pieces[p.sym] || "";
    img.className = "piece";
    img.style.left = `${s.col * 12.5}%`;
    img.style.top = `${s.row * 12.5}%`;
    img.dataset.sq = sqName(p.file, p.rank);
    piecesEl.appendChild(img);
    const key = `${p.file}-${p.rank}`;
    domBySq[key] = img;
    symBySq[key] = p.sym;
  }

  if (animMode === "forward" && fromSq && toSq) {
    const movedSym = symBySq[`${toSq.file}-${toSq.rank}`];
    slidePiece(domBySq[`${toSq.file}-${toSq.rank}`], fromSq.file, fromSq.rank, toSq.file, toSq.rank, flipped);
    if (movedSym && movedSym.toLowerCase() === "k" && Math.abs(fromSq.file - toSq.file) === 2) {
      const rFrom = toSq.file > fromSq.file ? 7 : 0;
      const rTo = toSq.file > fromSq.file ? 5 : 3;
      slidePiece(domBySq[`${rTo}-${toSq.rank}`], rFrom, fromSq.rank, rTo, toSq.rank, flipped);
    }
  } else if (animMode === "backward" && undoneUci) {
    const uFrom = parseSq(undoneUci.slice(0, 2));
    const uTo = parseSq(undoneUci.slice(2, 4));
    const backSym = symBySq[`${uFrom.file}-${uFrom.rank}`];
    slidePiece(domBySq[`${uFrom.file}-${uFrom.rank}`], uTo.file, uTo.rank, uFrom.file, uFrom.rank, flipped);
    if (backSym && backSym.toLowerCase() === "k" && Math.abs(uFrom.file - uTo.file) === 2) {
      const rFrom = uTo.file > uFrom.file ? 7 : 0;
      const rTo = uTo.file > uFrom.file ? 5 : 3;
      slidePiece(domBySq[`${rFrom}-${uFrom.rank}`], rTo, uFrom.rank, rFrom, uFrom.rank, flipped);
    }
  }

  return boardPieces;
}

export function renderPlayerBars({
  topEl,
  botEl,
  boardPieces,
  flipped,
  pieces,
  players,
  whiteClk = null,
  blackClk = null,
  baseTime = null,
  activeSide = null,
  showTenthsAlwaysUnder20 = false,
}) {
  const cur = {};
  let wMat = 0, bMat = 0;
  for (const p of boardPieces) {
    cur[p.sym] = (cur[p.sym] || 0) + 1;
    const v = MAT_VALS[p.sym.toLowerCase()] || 0;
    if (p.sym === p.sym.toUpperCase()) wMat += v;
    else bMat += v;
  }

  const capByWhite = [];
  for (const sym of ["p", "n", "b", "r", "q"]) {
    for (let i = 0; i < Math.max(0, START_COUNTS[sym] - (cur[sym] || 0)); i++) capByWhite.push(sym);
  }
  const capByBlack = [];
  for (const sym of ["P", "N", "B", "R", "Q"]) {
    for (let i = 0; i < Math.max(0, START_COUNTS[sym] - (cur[sym] || 0)); i++) capByBlack.push(sym);
  }

  function fillBar(el, side) {
    const meta = players[side] || { name: side === "white" ? "Blancs" : "Noirs" };
    const caps = side === "white" ? capByWhite : capByBlack;
    const adv = side === "white" ? (wMat - bMat) : (bMat - wMat);
    const initial = (meta.name || "?").trim().charAt(0).toUpperCase();
    const avatarHtml = meta.avatar
      ? `<img class="p-avatar" src="${meta.avatar}" alt="" />`
      : `<div class="p-avatar">${initial}</div>`;
    const eloHtml = meta.eloLabel ? `<span class="p-elo">${meta.eloLabel}</span>` : "";

    const capsHtml = caps.map((s, idx) => {
      const cls = [];
      if (s === s.toLowerCase()) cls.push("cap-black");
      if (idx > 0 && caps[idx - 1] !== s) cls.push("cap-sep");
      return `<img src="${pieces[s] || ""}"${cls.length ? ` class="${cls.join(" ")}"` : ""} alt="" />`;
    }).join("");
    const advHtml = adv > 0 ? `<span class="p-adv">+${adv}</span>` : "";

    const clkSec = side === "white" ? whiteClk : blackClk;
    let clkHtml = "";
    if (clkSec !== null && clkSec !== undefined) {
      const isActive = side === activeSide;
      const isLow = clkSec < 10 || (baseTime !== null && baseTime !== undefined && baseTime > 0 && clkSec < 0.1 * baseTime);
      const cls = ["p-clock", side === "white" ? "side-white" : "side-black"];
      if (isActive) cls.push("active");
      if (isLow) cls.push("low");
      clkHtml = `<div class="${cls.join(" ")}">${isActive ? CLOCK_SVG : ""}<span>${formatClock(clkSec, showTenthsAlwaysUnder20)}</span></div>`;
    }

    el.innerHTML =
      `${avatarHtml}<div class="p-info">` +
      `<div class="p-head"><span class="p-name">${meta.name}</span>${eloHtml}</div>` +
      `<div class="p-cap">${capsHtml}${advHtml}</div></div>${clkHtml}`;
  }

  fillBar(topEl, flipped ? "white" : "black");
  fillBar(botEl, flipped ? "black" : "white");
}

export function bindBoardInteraction({
  boardEl,
  promoBackdrop,
  promoMenu,
  getChessCtor,
  getPieces,
  isFlipped,
  canInteract,
  getFen,
  onSelectionChange,
  onMove,
}) {
  let selectedSq = null;
  let legalTargets = [];
  let dragState = null;
  let pendingPromo = null;

  function clearSelection() {
    selectedSq = null;
    legalTargets = [];
    onSelectionChange(null, []);
  }

  function closePromo() {
    pendingPromo = null;
    promoBackdrop.style.display = "none";
  }

  function openPromotionPicker(fromSq, toSq, color, fromDrag) {
    pendingPromo = { fromSq, toSq, fromDrag };
    const { file, rank } = parseSq(toSq);
    const screen = toScreen(file, rank, isFlipped());
    const pieces = getPieces();
    const order = screen.row === 0 ? ["q", "r", "b", "n"] : ["n", "b", "r", "q"];

    promoMenu.style.left = `${screen.col * 12.5}%`;
    promoMenu.style.top = screen.row === 0 ? "0%" : "50%";
    promoMenu.innerHTML = order
      .map((p) => {
        const sym = color === "w" ? p.toUpperCase() : p;
        return `<button class="promo-opt" data-p="${p}"><img src="${pieces[sym] || ""}" alt="${p}" /></button>`;
      })
      .join("");

    promoMenu.querySelectorAll(".promo-opt").forEach((btn) => {
      btn.onclick = (ev) => {
        ev.stopPropagation();
        const choice = btn.dataset.p;
        const p = pendingPromo;
        closePromo();
        clearSelection();
        if (p) onMove(p.fromSq, p.toSq, choice, p.fromDrag);
      };
    });
    promoBackdrop.style.display = "block";
  }

  function attemptMove(fromSq, toSq, fromDrag) {
    const match = legalTargets.filter((mv) => mv.from === fromSq && mv.to === toSq);
    if (!match.length) return false;
    if (match.some((mv) => mv.promotion)) {
      openPromotionPicker(fromSq, toSq, match[0].color, fromDrag);
      return true;
    }
    clearSelection();
    onMove(fromSq, toSq, undefined, fromDrag);
    return true;
  }

  promoBackdrop.addEventListener("pointerdown", (e) => {
    if (e.target === promoBackdrop) {
      closePromo();
      clearSelection();
    }
  });

  boardEl.addEventListener("pointerdown", (e) => {
    const ChessCtor = getChessCtor();
    if (e.button !== 0 || !ChessCtor || pendingPromo || !canInteract()) return;
    const sq = pointerToSquare(boardEl, e.clientX, e.clientY, isFlipped());
    if (!sq) return;

    if (selectedSq && attemptMove(selectedSq, sq, false)) return;

    const fen = getFen();
    if (!fen) return;
    const g = new ChessCtor(fen);
    const piece = g.get(sq);

    if (piece && piece.color === g.turn()) {
      const wasSame = selectedSq === sq;
      selectedSq = sq;
      legalTargets = g.moves({ square: sq, verbose: true });
      onSelectionChange(selectedSq, legalTargets);

      const sym = piece.color === "w" ? piece.type.toUpperCase() : piece.type;
      const srcImg = boardEl.querySelector(`.piece[data-sq="${sq}"]`);
      dragState = {
        fromSq: sq,
        wasSame,
        sym,
        srcImg,
        startX: e.clientX,
        startY: e.clientY,
        active: false,
        ghost: null,
      };
      boardEl.setPointerCapture(e.pointerId);
    } else if (selectedSq) {
      clearSelection();
    }
  });

  boardEl.addEventListener("pointermove", (e) => {
    if (!dragState) return;
    const dist = Math.hypot(e.clientX - dragState.startX, e.clientY - dragState.startY);
    if (!dragState.active && dist > 5) {
      dragState.active = true;
      if (dragState.srcImg) dragState.srcImg.classList.add("dragging-src");
      const ghost = document.createElement("img");
      ghost.src = getPieces()[dragState.sym] || "";
      ghost.className = "drag-ghost";
      const sqSize = boardEl.getBoundingClientRect().width / 8;
      ghost.style.width = `${sqSize}px`;
      ghost.style.height = `${sqSize}px`;
      document.body.appendChild(ghost);
      dragState.ghost = ghost;
    }
    if (dragState.active && dragState.ghost) {
      dragState.ghost.style.left = `${e.clientX}px`;
      dragState.ghost.style.top = `${e.clientY}px`;
    }
  });

  function finishDrag(e) {
    if (!dragState) return;
    const d = dragState;
    dragState = null;
    if (d.ghost) d.ghost.remove();
    if (d.srcImg) d.srcImg.classList.remove("dragging-src");

    const dropSq = pointerToSquare(boardEl, e.clientX, e.clientY, isFlipped());
    if (d.active) {
      if (dropSq && dropSq !== d.fromSq && attemptMove(d.fromSq, dropSq, true)) return;
      clearSelection();
    } else if (d.wasSame) {
      clearSelection();
    }
  }

  boardEl.addEventListener("pointerup", finishDrag);
  boardEl.addEventListener("pointercancel", finishDrag);

  return {
    reset() {
      closePromo();
      selectedSq = null;
      legalTargets = [];
    },
    getSelectedSq: () => selectedSq,
    getLegalTargets: () => legalTargets,
  };
}

export function createStockfishWorker({ onReady, onLine, onFail }) {
  let worker = null;
  let ready = false;
  let failed = false;

  const candidates = [];
  try {
    const parentHref = window.parent.location.href;
    if (parentHref && parentHref.startsWith("http")) {
      const relUrl = new URL("app/static/stockfish-19-lite-single.js", parentHref).href;
      candidates.push({ mode: "direct", url: relUrl, timeoutMs: 6000 });
      const rootUrl = `${window.parent.location.origin}/app/static/stockfish-19-lite-single.js`;
      if (rootUrl !== relUrl) candidates.push({ mode: "direct", url: rootUrl, timeoutMs: 6000 });
    }
  } catch (_) {}

  candidates.push(
    {
      mode: "blob_wasm",
      url: "https://unpkg.com/stockfish@19.0.1/bin/stockfish-19-lite-single.js",
      wasmUrl: "https://unpkg.com/stockfish@19.0.1/bin/stockfish-19-lite-single.wasm",
      timeoutMs: 8000,
    },
    { mode: "blob", url: "https://cdnjs.cloudflare.com/ajax/libs/stockfish.js/10.0.2/stockfish.js", timeoutMs: 4500 },
    { mode: "blob", url: "https://cdn.jsdelivr.net/npm/stockfish.js@10.0.2/stockfish.js", timeoutMs: 4500 },
  );

  let idx = 0;

  function tryNext() {
    if (idx >= candidates.length) {
      failed = true;
      if (onFail) onFail();
      return;
    }
    const cand = candidates[idx++];
    try {
      let w;
      if (cand.mode === "direct") {
        w = new Worker(cand.url);
      } else if (cand.mode === "blob_wasm") {
        const blob = new Blob([`importScripts("${cand.url}");`], { type: "application/javascript" });
        w = new Worker(`${URL.createObjectURL(blob)}#${encodeURIComponent(cand.wasmUrl)}`);
      } else {
        const blob = new Blob([`importScripts("${cand.url}");`], { type: "application/javascript" });
        w = new Worker(URL.createObjectURL(blob));
      }

      let gotUci = false;
      const timer = setTimeout(() => {
        if (!gotUci) {
          w.terminate();
          if (worker === w) worker = null;
          tryNext();
        }
      }, cand.timeoutMs);

      w.onerror = () => {
        clearTimeout(timer);
        if (worker === w) {
          worker = null;
          ready = false;
        }
        w.terminate();
        if (!gotUci) tryNext();
      };

      w.onmessage = (e) => {
        const line = String(e.data || "").trim();
        if (line === "uciok") {
          gotUci = true;
          clearTimeout(timer);
          w.postMessage("isready");
          return;
        }
        if (line === "readyok") {
          ready = true;
          if (onReady) onReady();
          return;
        }
        if (onLine) onLine(line);
      };

      worker = w;
      w.postMessage("uci");
    } catch (_) {
      tryNext();
    }
  }

  tryNext();

  return {
    post(cmd) {
      if (worker) worker.postMessage(cmd);
    },
    isReady: () => ready,
    hasFailed: () => failed,
  };
}


let SOUNDS = {};
let audioCtx = null;
const decodedBuffers = new Map();
let lastMoveSoundTs = 0;
let activeMoveSource = null;
let outcomeSoundTimer = null;

function getAudioContext() {
  if (!audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) audioCtx = new Ctx();
  }
  return audioCtx;
}

function dataUriToArrayBuffer(uri) {
  const b64 = uri.split(",")[1];
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

export function setSounds(soundsMap) {
  if (!soundsMap) return;
  SOUNDS = soundsMap;
  const ctx = getAudioContext();
  if (!ctx) return;

  for (const [key, uri] of Object.entries(soundsMap)) {
    if (!uri || decodedBuffers.has(key)) continue;
    try {
      const buf = dataUriToArrayBuffer(uri);
      ctx.decodeAudioData(buf, (decoded) => decodedBuffers.set(key, decoded), () => {});
    } catch (_) {}
  }
}

const SOUND_KEY = "chess_sound_enabled";

function readSavedSoundPref() {
  try {
    return localStorage.getItem(SOUND_KEY) === "true";
  } catch (_) {
    return false;
  }
}

let soundEnabled = readSavedSoundPref();
const soundListeners = new Set();

function notifySoundListeners() {
  for (const fn of soundListeners) fn(soundEnabled);
}

export function isSoundEnabled() {
  return soundEnabled;
}

export function setSoundEnabled(enabled) {
  soundEnabled = Boolean(enabled);
  notifySoundListeners();
}

export function toggleSound() {
  soundEnabled = !soundEnabled;
  try {
    localStorage.setItem(SOUND_KEY, String(soundEnabled));
  } catch (_) {}
  notifySoundListeners();
  return soundEnabled;
}

export function bindSoundButton(btnEl) {
  if (!btnEl) return;
  const update = (enabled) => {
    btnEl.textContent = enabled ? "🔊 Sons activés" : "🔇 Sons coupés";
    btnEl.classList.toggle("active", enabled);
    btnEl.setAttribute("aria-pressed", String(enabled));
  };
  update(soundEnabled);
  soundListeners.add(update);
  btnEl.onclick = () => {
    toggleSound();
    btnEl.blur();
  };
}

window.addEventListener("storage", (e) => {
  if (e.key === SOUND_KEY) {
    setSoundEnabled(e.newValue === "true");
  }
});

export function playSound(kind, { throttleMs = 0, interruptMove = false } = {}) {
  if (!soundEnabled || !SOUNDS) return;
  const now = performance.now();
  if (throttleMs > 0 && now - lastMoveSoundTs < throttleMs) return;

  const fallback = {
    capture: "move",
    victory: "genericnotify",
    defeat: "genericnotify",
    draw: "genericnotify",
    lowtime: "genericnotify",
    genericnotify: "move",
  };
  const resolvedKey = SOUNDS[kind] ? kind : fallback[kind];
  if (!resolvedKey || !SOUNDS[resolvedKey]) return;

  if (throttleMs > 0) lastMoveSoundTs = now;

  const ctx = getAudioContext();
  const buffer = decodedBuffers.get(resolvedKey);
  if (ctx && buffer) {
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    if (interruptMove && activeMoveSource) {
      try { activeMoveSource.stop(); } catch (_) {}
      activeMoveSource = null;
    }
    const source = ctx.createBufferSource();
    const gain = ctx.createGain();
    source.buffer = buffer;
    gain.gain.value = 0.7;
    source.connect(gain);
    gain.connect(ctx.destination);
    source.start(0);
    if (interruptMove) activeMoveSource = source;
    return;
  }

  // Repli HTML5 si le décodage Web Audio n'est pas encore terminé
  try {
    const audio = new Audio(SOUNDS[resolvedKey]);
    audio.volume = 0.7;
    audio.play().catch(() => {});
  } catch (_) {}
}

export function playMoveSound(moveObj, { fromSlider = false } = {}) {
  if (!moveObj || moveObj.is_start) return;
  const san = String(moveObj.san || "");
  playSound(san.includes("x") ? "capture" : "move", {
    throttleMs: fromSlider ? 65 : 0,
    interruptMove: true,
  });
}