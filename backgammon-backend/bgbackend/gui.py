"""Browser GUI: watch agents play, or play against an agent yourself.

    python -m bgbackend.gui                       # opens http://localhost:8765
    python -m bgbackend.gui -m myteam.my_agent    # make your agents selectable
    python -m bgbackend.gui --port 9000 --no-browser

Only the standard library is used: a small local HTTP server with a JSON
API, and one HTML page that draws the board in SVG.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agents import AGENTS, make_agent
from .engine import (
    State, is_terminal, legal_moves_with_notation, result, sample_roll, start_game,
)

HUMAN = "human"


def _snap_state(s: State) -> dict:
    return {"board": list(s.board), "bar": list(s.bar), "off": list(s.off)}


class Session:
    """One game shown in the browser. All access goes through ``lock``."""

    def __init__(self):
        self.lock = threading.Lock()
        self.new(HUMAN, "greedy", None)

    def new(self, p0: str, p1: str, seed):
        self.players = [p0, p1]
        self.seed = seed if seed is not None else random.randrange(10**6)
        self.rng = random.Random(self.seed)
        self.agents = [None if p == HUMAN else make_agent(p) for p in self.players]
        for i, a in enumerate(self.agents):
            if a is not None:
                a.rng.seed(self.seed * 2 + 1 + i)
                a.reset()
        self.state = start_game(self.rng)
        self.roll = None          # pending roll of a human player
        self.options = []         # [(State, notation)] for that roll
        self.log = []             # [{player, roll, text, before, after}]

    def _apply(self, roll, choice: State, text: str):
        p = self.state.turn
        self.log.append({"player": p, "roll": list(roll), "text": text,
                         "before": _snap_state(self.state), "after": _snap_state(choice)})
        self.state = choice
        self.roll, self.options = None, []

    def step(self):
        """Roll for the side to move. An agent moves at once; a human gets options."""
        if is_terminal(self.state) or self.roll is not None:
            return
        roll = sample_roll(self.state, self.rng)
        options = legal_moves_with_notation(self.state, roll)
        agent = self.agents[self.state.turn]
        if agent is None:
            self.roll, self.options = roll, options
            return
        if len(options) == 1:
            choice = options[0][0]
        else:
            choice = agent.choose(self.state, roll)
        text = next(t for s, t in options if s == choice)
        self._apply(roll, choice, text)

    def move(self, index: int):
        if self.roll is None or not (0 <= index < len(self.options)):
            raise ValueError("no such move")
        choice, text = self.options[index]
        self._apply(self.roll, choice, text)

    def snapshot(self) -> dict:
        s = self.state
        term = is_terminal(s)
        return {
            **_snap_state(s),
            "turn": s.turn,
            "terminal": term,
            "result": result(s) if term else 0,
            "pips": [s.pip_count(0), s.pip_count(1)],
            "players": self.players,
            "seed": self.seed,
            "roll": list(self.roll) if self.roll else None,
            "options": [{"text": t, **_snap_state(o)} for o, t in self.options],
            "log": self.log,
        }


SESSION = Session()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            with SESSION.lock:
                self._json(SESSION.snapshot())
        elif self.path == "/api/agents":
            self._json([HUMAN] + sorted(AGENTS))
        elif self.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        try:
            with SESSION.lock:
                if self.path == "/api/new":
                    seed = data.get("seed")
                    SESSION.new(data.get("p0", HUMAN), data.get("p1", "greedy"),
                                int(seed) if seed not in (None, "") else None)
                elif self.path == "/api/step":
                    SESSION.step()
                elif self.path == "/api/move":
                    SESSION.move(int(data["index"]))
                else:
                    return self._send(404, b"not found", "text/plain")
                self._json(SESSION.snapshot())
        except Exception as e:  # report to the page instead of crashing the server
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backgammon GUI in the browser")
    ap.add_argument("-m", "--module", action="append", default=[],
                    help="module that registers extra agents (repeatable)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    for m in args.module:
        importlib.import_module(m)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Backgammon GUI at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Backgammon</title>
<style>
  :root { --bg:#f4f1ea; --panel:#fff; --ink:#222; --quiet:#6b6b6b; --line:#d9d3c7; --accent:#1f6feb; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.4 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--ink); }
  header { display:flex; gap:12px; align-items:center; flex-wrap:wrap; padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--line); }
  header h1 { font-size:16px; margin:0 12px 0 0; }
  label { color:var(--quiet); }
  select, input, button { font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:#fff; }
  input[type=number] { width:90px; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  button:disabled { opacity:.5; cursor:default; }
  main { display:grid; grid-template-columns: minmax(520px, 820px) 300px; gap:16px; padding:16px; align-items:start; }
  #boardwrap { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; }
  svg { width:100%; height:auto; display:block; }
  #status { margin:8px 4px 0; min-height:22px; font-size:15px; }
  aside { display:flex; flex-direction:column; gap:12px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--quiet); margin:0 0 8px; }
  #moves { display:flex; flex-direction:column; gap:4px; max-height:300px; overflow:auto; }
  #moves button { text-align:left; font-family:ui-monospace, Menlo, Consolas, monospace; }
  #moves button:hover { border-color:var(--accent); background:#eef4ff; }
  #log { font-family:ui-monospace, Menlo, Consolas, monospace; font-size:12.5px; max-height:320px; overflow:auto; }
  #log div { padding:2px 4px; border-radius:4px; cursor:pointer; }
  #log div:hover { background:#eef4ff; }
  #log div.sel { background:#dfe9ff; }
  .hint { color:var(--quiet); font-size:12.5px; }
  .err { color:#b42318; }
</style></head>
<body>
<header>
  <h1>Backgammon</h1>
  <label>x (white): <select id="p0"></select></label>
  <label>o (black): <select id="p1"></select></label>
  <label>seed: <input id="seed" type="number" placeholder="random"></label>
  <button class="primary" id="newgame">New game</button>
  <span style="flex:1"></span>
  <button id="next">Next move</button>
  <label><input type="checkbox" id="auto" checked> auto</label>
  <label>delay <input type="range" id="delay" min="100" max="2000" step="100" value="800"></label>
</header>
<main>
  <div id="boardwrap">
    <svg id="board" viewBox="0 0 800 540" role="img" aria-label="Backgammon board"></svg>
    <div id="status"></div>
  </div>
  <aside>
    <div class="card"><h2>Your move</h2>
      <div id="moves"><span class="hint">Waiting for your turn.</span></div>
      <p class="hint">Hover a move to preview it; click a point on the board to show only moves from it.</p>
    </div>
    <div class="card"><h2>Game log</h2><div id="log"></div>
      <p class="hint">Click a line to see that move on the board.</p></div>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
let S = null;            // last snapshot from the server
let filterPoint = null;  // board index chosen by a click, or 'bar'
let viewLog = null;      // index of a log entry being shown
let timer = null, busy = false;

// ---- geometry: index 0..11 top row right->left, 12..23 bottom row left->right
const X0 = 20, PW = 50, BAR = 50, TOP = 20, BOT = 520, TRI = 200, R = 22, OFFX = 690;
function col(i) { return i <= 11 ? 11 - i : i - 12; }
function cx(i) { const c = col(i); return X0 + c * PW + (c >= 6 ? BAR : 0) + PW / 2; }
function isTop(i) { return i <= 11; }
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function viewer() { // whose point numbers we print
  if (!S) return 0;
  if (S.players[0] === 'human') return 0;
  if (S.players[1] === 'human') return 1;
  return 0;
}
function pointNo(i, p) { return p === 0 ? 24 - i : i + 1; }

function diff(before, after, mover) {
  // points the mover took checkers from / put checkers on
  const sgn = mover === 0 ? 1 : -1, from = new Set(), to = new Set();
  for (let i = 0; i < 24; i++) {
    const b = Math.max(sgn * before.board[i], 0), a = Math.max(sgn * after.board[i], 0);
    if (a < b) from.add(i); if (a > b) to.add(i);
  }
  if (after.bar[mover] < before.bar[mover]) from.add('bar');
  if (after.off[mover] > before.off[mover]) to.add('off');
  const hit = after.bar[1 - mover] > before.bar[1 - mover];
  return { from, to, hit };
}

function checker(svg, x, y, player, label, ghost) {
  el('circle', { cx: x, cy: y, r: R, fill: player === 0 ? '#f7f3e8' : '#2b2b2b',
    stroke: player === 0 ? '#8a7f6a' : '#000', 'stroke-width': 1.5, opacity: ghost ? 0.55 : 1 }, svg);
  el('circle', { cx: x, cy: y, r: R - 6, fill: 'none', stroke: player === 0 ? '#d8cfbb' : '#4a4a4a', 'stroke-width': 1 }, svg);
  if (label) {
    const t = el('text', { x, y: y + 5, 'text-anchor': 'middle', 'font-size': 15, 'font-weight': 700,
      fill: player === 0 ? '#222' : '#fff' }, svg); t.textContent = label;
  }
}

function draw(pos, hl) {
  const svg = $('board'); svg.innerHTML = '';
  hl = hl || { from: new Set(), to: new Set() };
  el('rect', { x: 0, y: 0, width: 800, height: 540, rx: 12, fill: '#6b4a2b' }, svg);
  el('rect', { x: X0, y: TOP, width: 12 * PW + BAR, height: BOT - TOP, fill: '#e9dcc0' }, svg);
  el('rect', { x: X0 + 6 * PW, y: TOP, width: BAR, height: BOT - TOP, fill: '#5a3d22' }, svg);
  el('rect', { x: OFFX, y: TOP, width: 90, height: BOT - TOP, rx: 6, fill: '#5a3d22' }, svg);
  const v = viewer();
  for (let i = 0; i < 24; i++) {
    const x = cx(i), top = isTop(i), base = top ? TOP : BOT, tip = top ? TOP + TRI : BOT - TRI;
    const dark = (col(i) + (top ? 0 : 1)) % 2 === 0;
    const g = el('g', { 'data-i': i, style: 'cursor:pointer' }, svg);
    el('polygon', { points: `${x - PW / 2 + 2},${base} ${x + PW / 2 - 2},${base} ${x},${tip}`,
      fill: dark ? '#a3542f' : '#c9a66b' }, g);
    el('rect', { x: x - PW / 2, y: top ? TOP : BOT - 240, width: PW, height: 240, fill: 'transparent' }, g);
    if (filterPoint === i) el('rect', { x: x - PW / 2 + 1, y: top ? TOP + 1 : BOT - 239, width: PW - 2, height: 238,
      fill: 'none', stroke: '#1f6feb', 'stroke-width': 3, 'stroke-dasharray': '6 4' }, g);
    if (hl.from.has(i)) el('rect', { x: x - PW / 2 + 2, y: top ? TOP + 2 : BOT - 238, width: PW - 4, height: 236, rx: 6,
      fill: '#f0a020', opacity: 0.28 }, g);
    if (hl.to.has(i)) el('rect', { x: x - PW / 2 + 2, y: top ? TOP + 2 : BOT - 238, width: PW - 4, height: 236, rx: 6,
      fill: '#2fa84f', opacity: 0.30 }, g);
    const t = el('text', { x, y: top ? TOP - 5 : BOT + 15, 'text-anchor': 'middle', 'font-size': 12, fill: '#f4e9d4' }, svg);
    t.textContent = pointNo(i, v);
    g.addEventListener('click', () => { filterPoint = filterPoint === i ? null : i; render(); });
    const n = pos.board[i]; if (!n) continue;
    const p = n > 0 ? 0 : 1, k = Math.abs(n), shown = Math.min(k, 5);
    for (let j = 0; j < shown; j++) {
      const y = top ? TOP + R + j * 2 * R : BOT - R - j * 2 * R;
      checker(g, x, y, p, j === shown - 1 && k > 5 ? String(k) : '');
    }
  }
  // bar: x waits in the lower half, o in the upper half
  const bx = X0 + 6 * PW + BAR / 2;
  const barG = el('g', { style: 'cursor:pointer' }, svg);
  el('rect', { x: X0 + 6 * PW, y: TOP, width: BAR, height: BOT - TOP, fill: 'transparent' }, barG);
  if (hl.from.has('bar')) el('rect', { x: X0 + 6 * PW + 2, y: TOP + 2, width: BAR - 4, height: BOT - TOP - 4, rx: 6, fill: '#f0a020', opacity: 0.35 }, barG);
  barG.addEventListener('click', () => { filterPoint = filterPoint === 'bar' ? null : 'bar'; render(); });
  for (const p of [0, 1]) {
    const k = pos.bar[p]; if (!k) continue;
    const y = p === 0 ? (TOP + BOT) / 2 + 40 : (TOP + BOT) / 2 - 40;
    checker(barG, bx, y, p, k > 1 ? String(k) : '');
  }
  // borne off: x (moves to index 23, bottom right) in the lower tray, o in the upper tray
  for (const p of [0, 1]) {
    const k = pos.off[p], y0 = p === 0 ? BOT - 10 : TOP + 10;
    if (hl.to.has('off') && hl.mover === p) el('rect', { x: OFFX + 3, y: p === 0 ? (TOP + BOT) / 2 + 3 : TOP + 3, width: 84, height: (BOT - TOP) / 2 - 6, rx: 6, fill: '#2fa84f', opacity: 0.35 }, svg);
    for (let j = 0; j < k; j++) {
      const y = p === 0 ? y0 - j * 14 : y0 + j * 14;
      el('rect', { x: OFFX + 15, y: y - 5, width: 60, height: 11, rx: 3, fill: p === 0 ? '#f7f3e8' : '#2b2b2b',
        stroke: p === 0 ? '#8a7f6a' : '#000' }, svg);
    }
    const t = el('text', { x: OFFX + 45, y: (TOP + BOT) / 2 + (p === 0 ? 24 : -14), 'text-anchor': 'middle',
      'font-size': 13, fill: '#f4e9d4' }, svg);
    t.textContent = `${p === 0 ? 'x' : 'o'} off ${k}`;
  }
  // dice
  const roll = hl.roll;
  if (roll) {
    const right = (hl.mover === undefined ? 0 : hl.mover) === 0;
    const dx = right ? X0 + 9 * PW + BAR - 50 : X0 + 3 * PW - 50, dy = (TOP + BOT) / 2 - 22;
    roll.forEach((d, j) => drawDie(svg, dx + j * 54, dy, d));
  }
}
function drawDie(svg, x, y, d) {
  el('rect', { x, y, width: 44, height: 44, rx: 8, fill: '#fff', stroke: '#333', 'stroke-width': 1.5 }, svg);
  const P = { 1: [[22, 22]], 2: [[12, 12], [32, 32]], 3: [[12, 12], [22, 22], [32, 32]],
    4: [[12, 12], [32, 12], [12, 32], [32, 32]], 5: [[12, 12], [32, 12], [22, 22], [12, 32], [32, 32]],
    6: [[12, 11], [32, 11], [12, 22], [32, 22], [12, 33], [32, 33]] }[d];
  for (const [a, b] of P) el('circle', { cx: x + a, cy: y + b, r: 4, fill: '#222' }, svg);
}

function humanTurn() { return S && !S.terminal && S.players[S.turn] === 'human'; }
function name(p) { const n = S.players[p]; return `${p === 0 ? 'x' : 'o'} (${n === 'human' ? 'you' : n})`; }

function render(preview) {
  if (!S) return;
  drawBoard(preview);
  if (!preview) { renderMoves(); renderLog(); }
}
function drawBoard(preview) {
  if (viewLog !== null && viewLog < S.log.length) {
    const e = S.log[viewLog], h = diff(e.before, e.after, e.player);
    draw(e.after, { ...h, roll: e.roll, mover: e.player });
    $('status').textContent = `Move ${viewLog + 1}: ${name(e.player)} rolled ${e.roll.join('-')} and played ${e.text}${h.hit ? ' (hit)' : ''}. Click the line again to return.`;
  } else if (preview) {
    const h = diff(S, preview, S.turn);
    draw(preview, { ...h, roll: S.roll, mover: S.turn });
  } else if (S.roll) {
    draw(S, { from: new Set(), to: new Set(), roll: S.roll, mover: S.turn });
  } else if (S.log.length) {
    const e = S.log[S.log.length - 1], h = diff(e.before, e.after, e.player);
    draw(S, { ...h, roll: e.roll, mover: e.player });
  } else draw(S);
  if (viewLog === null) status();
}
function status() {
  let s;
  if (S.terminal) {
    const w = S.result > 0 ? 0 : 1, pts = Math.abs(S.result);
    s = `Game over: ${name(w)} wins ${pts} point${pts > 1 ? 's' : ''}${pts === 2 ? ' (gammon)' : pts === 3 ? ' (backgammon)' : ''}.`;
  } else if (humanTurn() && S.roll) s = `Your turn: you rolled ${S.roll.join('-')}. Pick a move.`;
  else {
    const last = S.log[S.log.length - 1];
    s = last ? `${name(last.player)} rolled ${last.roll.join('-')}: ${last.text}. ` : '';
    s += `Next: ${name(S.turn)}.`;
  }
  s += `  Pips x ${S.pips[0]} / o ${S.pips[1]}. Seed ${S.seed}.`;
  $('status').textContent = s;
}
function renderMoves() {
  const box = $('moves'); box.innerHTML = '';
  if (!humanTurn() || !S.roll) { box.innerHTML = '<span class="hint">Waiting for your turn.</span>'; return; }
  let shown = 0;
  S.options.forEach((o, i) => {
    if (filterPoint !== null && !diff(S, o, S.turn).from.has(filterPoint)) return;
    shown++;
    const b = document.createElement('button');
    b.textContent = o.text;
    b.onmouseenter = () => drawBoard(o);
    b.onmouseleave = () => drawBoard();
    b.onclick = () => post('/api/move', { index: i });
    box.appendChild(b);
  });
  if (!shown) box.innerHTML = '<span class="hint">No move starts from that point. Click it again to clear the filter.</span>';
}
function renderLog() {
  const box = $('log'); box.innerHTML = '';
  S.log.forEach((e, i) => {
    const d = document.createElement('div');
    d.textContent = `${String(i + 1).padStart(3)}. ${e.player === 0 ? 'x' : 'o'} ${e.roll.join('-')}  ${e.text}`;
    if (viewLog === i) d.className = 'sel';
    d.onclick = () => { viewLog = viewLog === i ? null : i; render(); };
    box.appendChild(d);
  });
  if (viewLog === null) box.scrollTop = box.scrollHeight;
}

async function post(path, body) {
  if (busy) return; busy = true;
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json();
    if (j.error) { $('status').innerHTML = `<span class="err">${j.error}</span>`; return; }
    S = j; filterPoint = null; viewLog = null; render();
  } finally { busy = false; schedule(); }
}
function schedule() {
  clearTimeout(timer);
  if (!S || S.terminal) return;
  $('next').disabled = humanTurn();
  if (humanTurn() && !S.roll) { timer = setTimeout(() => post('/api/step'), 150); return; }
  if (!humanTurn() && $('auto').checked) timer = setTimeout(() => post('/api/step'), +$('delay').value);
}
$('next').onclick = () => post('/api/step');
$('auto').onchange = schedule;
$('newgame').onclick = () => post('/api/new', { p0: $('p0').value, p1: $('p1').value, seed: $('seed').value });

(async () => {
  const agents = await (await fetch('/api/agents')).json();
  for (const [id, def] of [['p0', 'human'], ['p1', 'greedy']]) {
    for (const a of agents) { const o = document.createElement('option'); o.value = o.textContent = a; $(id).appendChild(o); }
    $(id).value = agents.includes(def) ? def : agents[0];
  }
  S = await (await fetch('/api/state')).json();
  render(); schedule();
})();
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
