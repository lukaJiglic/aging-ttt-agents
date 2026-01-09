from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np

from eval import run as eval_run


@dataclass
class PlaySession:
    ckpt_path: Path
    agent_ref: eval_run.AgentRef
    agent: eval_run.AgentPolicy
    env: "eval_run.game.AgingTTTEnv"
    human_player: int
    start_player: int
    policy_mode: str
    done: bool = False
    winner: int = 0
    error: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def to_public_state(self) -> Dict[str, Any]:
        env = self.env
        return {
            "ok": True,
            "error": str(self.error),
            "ckpt_path": str(self.ckpt_path),
            "agent": {
                "agent_id": str(self.agent_ref.agent_id),
                "agent_index": int(self.agent_ref.agent_index),
                "agent_name": str(self.agent_ref.agent_name),
            },
            "human_player": int(self.human_player),
            "start_player": int(self.start_player),
            "policy_mode": str(self.policy_mode),
            "done": bool(self.done),
            "winner": int(self.winner),
            "current_player": int(env.current_player),
            "step_count": int(env.step_count),
            "max_age": int(env.max_age),
            "max_steps": int(env.max_steps),
            "owner": np.asarray(env.owner, dtype=np.int8).tolist(),
            "age": np.asarray(env.age, dtype=np.int8).tolist(),
            "history": list(self.history),
            "uptime_s": float(time.time() - float(self.started_at)),
        }


_SESSION_LOCK = threading.Lock()
_SESSION: PlaySession | None = None


def _player_symbol(player: int) -> str:
    if int(player) == 1:
        return "X"
    if int(player) == -1:
        return "O"
    return "."


def _discover_checkpoint_files() -> List[Path]:
    paths: List[Path] = []

    root_ckpts = Path("checkpoints")
    if root_ckpts.is_dir():
        paths.extend([p for p in root_ckpts.glob("*.pt") if p.is_file()])

    for experiments in [Path("experiments"), Path("az") / "experiments", Path("ppo") / "experiments"]:
        if not experiments.is_dir():
            continue
        for ckpt_dir in experiments.rglob("checkpoints"):
            if not ckpt_dir.is_dir():
                continue
            try:
                paths.extend(eval_run._find_checkpoint_files(ckpt_dir))
            except Exception:
                continue

    uniq = {p.resolve(): p for p in paths}
    return sorted(uniq.values(), key=lambda x: str(x).lower())


def _api_checkpoints() -> Dict[str, Any]:
    ckpts = _discover_checkpoint_files()
    return {
        "ok": True,
        "checkpoints": [{"path": str(p), "name": p.name} for p in ckpts],
    }


def _api_agents(ckpt_path_str: str) -> Dict[str, Any]:
    ckpt_path = Path(str(ckpt_path_str).strip())
    if not ckpt_path.is_file():
        return {"ok": False, "error": f"Checkpoint not found: {ckpt_path}"}
    try:
        refs = eval_run.list_agents(ckpt_path)
    except BaseException as exc:
        return {"ok": False, "error": f"Failed to list agents: {exc}"}
    try:
        policy_modes = eval_run.supported_policy_modes(ckpt_path)
    except BaseException:
        policy_modes = ["logits"]
    return {
        "ok": True,
        "agents": [
            {"agent_index": int(r.agent_index), "agent_name": str(r.agent_name), "agent_id": str(r.agent_id)} for r in refs
        ],
        "policy_modes": list(policy_modes),
    }


def _agent_step(session: PlaySession) -> None:
    if session.done or str(session.error).strip():
        return
    env = session.env
    if int(env.current_player) == int(session.human_player):
        return

    player = int(env.current_player)
    legal_mask = (env.owner.reshape(-1) == 0).astype(np.float32)
    legal = [i for i in range(9) if float(legal_mask[i]) > 0.5]
    state = env.clone_state()
    try:
        action = int(session.agent.choose_action_eval(state, legal_moves=legal, mode=str(session.policy_mode)))
        _, done, winner = env.step(action)
    except BaseException as exc:
        session.error = f"agent move failed: {exc}"
        session.done = True
        session.winner = 0
        return

    session.history.append({"player": _player_symbol(player), "action": int(action), "by": "agent"})
    session.done = bool(done)
    session.winner = int(winner)


def _human_step(session: PlaySession, action: int) -> None:
    if session.done or str(session.error).strip():
        return
    env = session.env
    if int(env.current_player) != int(session.human_player):
        return

    r, c = divmod(int(action), 3)
    if int(env.owner[r, c]) != 0:
        return

    player = int(env.current_player)
    try:
        _, done, winner = env.step(int(action))
    except BaseException as exc:
        session.error = f"human move failed: {exc}"
        session.done = True
        session.winner = 0
        return

    session.history.append({"player": _player_symbol(player), "action": int(action), "by": "human"})
    session.done = bool(done)
    session.winner = int(winner)


def _new_game(payload: Dict[str, Any]) -> Dict[str, Any]:
    ckpt_path = Path(str(payload.get("ckpt_path", "")).strip())
    if not ckpt_path.is_file():
        return {"ok": False, "error": f"Checkpoint not found: {ckpt_path}"}

    agent_index = payload.get("agent_index")
    if agent_index is None:
        return {"ok": False, "error": "Missing field: agent_index"}
    try:
        agent_index_i = int(agent_index)
    except Exception:
        return {"ok": False, "error": f"Invalid agent_index: {agent_index!r}"}

    human_side = str(payload.get("human_side", "X")).strip().upper()
    start_side = str(payload.get("start_player", "X")).strip().upper()
    policy_mode = str(payload.get("policy_mode", "logits")).strip().lower()
    device = str(payload.get("device", "auto")).strip().lower()

    human_player = 1 if human_side.startswith("X") else -1
    start_player = 1 if start_side.startswith("X") else -1

    try:
        device_t = eval_run._select_device(device)
    except BaseException as exc:
        return {"ok": False, "error": str(exc)}

    try:
        refs = eval_run.list_agents(ckpt_path)
        ref = next((r for r in refs if int(r.agent_index) == int(agent_index_i)), None)
        if ref is None:
            return {"ok": False, "error": f"agent_index not found in ckpt: {agent_index_i}"}
        agent = eval_run.load_agent(ref, device=device_t)
    except BaseException as exc:
        return {"ok": False, "error": f"Failed to load agent: {exc}"}

    env = eval_run._fresh_env_like(agent.env)
    env.reset(start_player=start_player)

    session = PlaySession(
        ckpt_path=ckpt_path,
        agent_ref=ref,
        agent=agent,
        env=env,
        human_player=int(human_player),
        start_player=int(start_player),
        policy_mode=policy_mode,
    )

    _agent_step(session)

    global _SESSION
    _SESSION = session
    return session.to_public_state()


def _move(payload: Dict[str, Any]) -> Dict[str, Any]:
    action = payload.get("action")
    if action is None:
        return {"ok": False, "error": "Missing field: action"}
    try:
        action_i = int(action)
    except Exception:
        return {"ok": False, "error": f"Invalid action: {action!r}"}
    if not (0 <= action_i < 9):
        return {"ok": False, "error": f"Action out of range: {action_i}"}

    global _SESSION
    if _SESSION is None:
        return {"ok": False, "error": "No active game. Click 'New game' first."}

    session = _SESSION
    _human_step(session, int(action_i))
    if not session.done and not str(session.error).strip():
        _agent_step(session)
    return session.to_public_state()


def _state() -> Dict[str, Any]:
    if _SESSION is None:
        return {"ok": True, "active": False}
    return {"ok": True, "active": True, "state": _SESSION.to_public_state()}


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Play vs AgingTTT Agent</title>
  <style>
    :root {
      --bg: #0b1220;
      --panel: #111a2e;
      --panel2: #0f172a;
      --text: #e5e7eb;
      --muted: #94a3b8;
      --accent: #60a5fa;
      --danger: #fb7185;
      --ok: #34d399;
      --border: rgba(148,163,184,.25);
    }
    body {
      margin: 0;
      background: radial-gradient(1200px 600px at 20% -10%, rgba(96,165,250,.15), transparent 60%),
                  radial-gradient(900px 500px at 90% 10%, rgba(52,211,153,.10), transparent 55%),
                  var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    }
    .wrap {
      max-width: 980px;
      margin: 0 auto;
      padding: 24px 18px 42px;
    }
    h1 { margin: 0 0 10px; font-size: 22px; font-weight: 800; letter-spacing: .2px; }
    p { margin: 6px 0 0; color: var(--muted); }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 18px;
    }
    .card {
      background: linear-gradient(180deg, rgba(255,255,255,.04), rgba(255,255,255,.02));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      box-shadow: 0 10px 26px rgba(0,0,0,.25);
    }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    label { color: var(--muted); font-size: 12px; }
    select, input {
      background: var(--panel2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 10px;
      outline: none;
      min-width: 180px;
    }
    input { min-width: 360px; flex: 1; }
    button {
      background: rgba(96,165,250,.16);
      border: 1px solid rgba(96,165,250,.35);
      color: var(--text);
      border-radius: 10px;
      padding: 9px 12px;
      cursor: pointer;
      font-weight: 650;
    }
    button:hover { border-color: rgba(96,165,250,.6); }
    button.primary {
      background: rgba(96,165,250,.25);
      border-color: rgba(96,165,250,.6);
    }
    button.secondary {
      background: rgba(148,163,184,.10);
      border-color: rgba(148,163,184,.25);
    }
    .status {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 12px;
      background: rgba(15, 23, 42, .65);
      border: 1px solid var(--border);
      color: var(--text);
      line-height: 1.35;
      white-space: pre-wrap;
      min-height: 52px;
    }
    .status.err { border-color: rgba(251,113,133,.45); color: var(--danger); }
    .status.ok { border-color: rgba(52,211,153,.45); color: var(--ok); }
    .board {
      display: grid;
      grid-template-columns: repeat(3, 92px);
      gap: 10px;
      justify-content: center;
      padding: 10px 0 6px;
    }
    .cell {
      position: relative;
      height: 92px;
      width: 92px;
      background: rgba(17,26,46,.85);
      border: 1px solid var(--border);
    }
    .cell .piece {
      display: flex;
      align-items: center;
      justify-content: center;
      width: 100%;
      height: 100%;
      font-size: 46px;
      font-weight: 900;
      letter-spacing: .5px;
      transform: scale(var(--piece-scale, 1));
      opacity: var(--piece-opacity, 1);
      transition: transform 140ms ease, opacity 140ms ease;
      text-shadow: 0 10px 24px rgba(0,0,0,.35);
    }
    .cell.x .piece { color: rgba(96,165,250, var(--piece-alpha, 1)); }
    .cell.o .piece { color: rgba(245,158,11, var(--piece-alpha, 1)); }
    .cell.x.vanish { border-color: rgba(96,165,250,.55); box-shadow: 0 0 0 3px rgba(96,165,250,.15) inset; }
    .cell.o.vanish { border-color: rgba(245,158,11,.55); box-shadow: 0 0 0 3px rgba(245,158,11,.15) inset; }
    .cell[disabled] {
      opacity: .55;
      cursor: not-allowed;
    }
    .legend {
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
      text-align: center;
    }
    pre {
      margin: 10px 0 0;
      background: rgba(15, 23, 42, .65);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      max-height: 240px;
      overflow: auto;
      color: var(--muted);
      font-size: 12px;
    }
    @media (max-width: 880px) {
      .grid { grid-template-columns: 1fr; }
      input { min-width: 200px; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Play vs agent (Aging Tic-Tac-Toe)</h1>
    <p>Pieces shrink + fade with age (newest is biggest). A highlighted border means the piece will vanish on that player's next move.</p>

    <div class="grid">
      <div class="card">
        <div class="row">
          <div style="flex:1">
            <label>Checkpoint (detected)</label><br/>
            <select id="ckptSelect"></select>
          </div>
          <div>
            <label>&nbsp;</label><br/>
            <button id="refreshBtn" class="secondary">Refresh</button>
          </div>
        </div>

        <div class="row" style="margin-top:10px">
          <div style="flex:1">
            <label>Or paste checkpoint path</label><br/>
            <input id="ckptPath" placeholder="C:\\path\\to\\checkpoint.pt" />
          </div>
          <div>
            <label>&nbsp;</label><br/>
            <button id="usePathBtn" class="secondary">Use path</button>
          </div>
        </div>

        <div class="row" style="margin-top:12px">
          <div>
            <label>Agent</label><br/>
            <select id="agentSelect"></select>
          </div>
          <div>
            <label>Device</label><br/>
            <select id="deviceSelect">
              <option value="auto">auto</option>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda</option>
            </select>
          </div>
          <div>
            <label>Agent policy</label><br/>
            <select id="policySelect">
              <option value="logits">logits</option>
              <option value="mcts">mcts</option>
            </select>
          </div>
        </div>

        <div class="row" style="margin-top:12px">
          <div>
            <label>Human plays as</label><br/>
            <select id="humanSelect">
              <option value="X">X</option>
              <option value="O">O</option>
            </select>
          </div>
          <div>
            <label>Who starts</label><br/>
            <select id="startSelect">
              <option value="X">X</option>
              <option value="O">O</option>
            </select>
          </div>
          <div style="flex:1"></div>
          <div>
            <label>&nbsp;</label><br/>
            <button id="newGameBtn" class="primary">New game</button>
          </div>
        </div>

        <div id="status" class="status">Loading…</div>
      </div>

      <div class="card">
        <div class="board" id="board"></div>
        <div class="legend" id="legend"></div>
        <pre id="moves"></pre>
      </div>
    </div>
  </div>

  <script>
    const statusEl = document.getElementById("status");
    const ckptSelect = document.getElementById("ckptSelect");
    const agentSelect = document.getElementById("agentSelect");
    const ckptPath = document.getElementById("ckptPath");
    const movesEl = document.getElementById("moves");
    const legendEl = document.getElementById("legend");
    const boardEl = document.getElementById("board");

    function setStatus(text, kind=null) {
      statusEl.classList.remove("err");
      statusEl.classList.remove("ok");
      if (kind === "err") statusEl.classList.add("err");
      if (kind === "ok") statusEl.classList.add("ok");
      statusEl.textContent = text;
    }

    async function apiGet(path) {
      const res = await fetch(path);
      return await res.json();
    }

    async function apiPost(path, body) {
      const res = await fetch(path, {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(body || {})
      });
      return await res.json();
    }

    function cellLabel(owner, age, maxAge) {
      if (owner === 1) return "X";
      if (owner === -1) return "O";
      return "";
    }

    function renderMoves(hist) {
      if (!hist || hist.length === 0) { movesEl.textContent = ""; return; }
      const lines = hist.map((m, i) => `${i+1}. ${m.by} ${m.player}@${m.action}`);
      movesEl.textContent = lines.join("\\n");
    }

    function renderState(s) {
      if (!s || s.ok === false) {
        setStatus(s?.error || "Unknown error", "err");
        return;
      }
      if (s.active === false) {
        setStatus("Select a checkpoint + agent, then click New game.");
        renderBoard(null);
        renderMoves([]);
        legendEl.textContent = "";
        return;
      }

      const st = s.state ? s.state : s; // /api/state wraps, /api/new_game returns direct.
      if (st.ok === false) { setStatus(st.error || "Error", "err"); return; }

      const humanSym = st.human_player === 1 ? "X" : "O";
      const turnSym = st.current_player === 1 ? "X" : "O";
      const who = (st.current_player === st.human_player) ? "Human" : "Agent";

      let headline = `Turn: ${turnSym} (${who})`;
      if (st.done) {
        if (st.winner === 0) headline = "Game over: Draw.";
        else headline = `Game over: Winner ${st.winner === 1 ? "X" : "O"}.`;
      }

      const hasErr = (st.error && st.error.trim().length > 0);
      const errLine = hasErr ? `Error: ${st.error}\\n` : "";
      setStatus(
        `${errLine}${headline}\\n` +
        `Human: ${humanSym} | steps: ${st.step_count} | max_age: ${st.max_age} | max_steps: ${st.max_steps}\\n` +
        `Checkpoint: ${st.ckpt_name || st.ckpt_path} | Agent: ${st.agent?.agent_id || ""}`
      , hasErr ? "err" : null);

      legendEl.textContent = "New pieces are biggest; old pieces shrink/fade. Border highlights pieces that vanish next.";
      renderBoard(st);
      renderMoves(st.history || []);
    }

    function renderBoard(st) {
      const buttons = boardEl.querySelectorAll("button");
      if (!st) {
        buttons.forEach((b) => {
          b.innerHTML = "";
          b.disabled = true;
          b.classList.remove("x", "o", "vanish");
          b.style.removeProperty("--piece-scale");
          b.style.removeProperty("--piece-opacity");
          b.style.removeProperty("--piece-alpha");
        });
        return;
      }
      const humanTurn = (!st.done) && (st.current_player === st.human_player) && (!st.error || st.error.trim().length === 0);
      for (let a=0; a<9; a++) {
        const r = Math.floor(a/3), c = a%3;
        const owner = st.owner[r][c];
        const age = st.age[r][c];
        const b = buttons[a];
        const sym = cellLabel(owner, age, st.max_age);
        if (!sym) {
          b.innerHTML = "";
          b.classList.remove("x", "o", "vanish");
          b.style.removeProperty("--piece-scale");
          b.style.removeProperty("--piece-opacity");
          b.style.removeProperty("--piece-alpha");
        } else {
          const lastAge = Math.max(0, (st.max_age || 0) - 1);
          const t = lastAge > 0 ? Math.max(0, Math.min(1, age / lastAge)) : 0;
          const scale = 1.0 - 0.30 * t;
          const opacity = 1.0 - 0.55 * t;
          const alpha = 1.0 - 0.35 * t;
          b.innerHTML = `<span class="piece">${sym}</span>`;
          b.classList.toggle("x", owner === 1);
          b.classList.toggle("o", owner === -1);
          b.classList.toggle("vanish", (lastAge > 0) && (age >= lastAge));
          b.style.setProperty("--piece-scale", String(scale.toFixed(3)));
          b.style.setProperty("--piece-opacity", String(opacity.toFixed(3)));
          b.style.setProperty("--piece-alpha", String(alpha.toFixed(3)));
        }
        b.disabled = !(humanTurn && owner === 0);
      }
    }

    async function loadAgentsFor(path) {
      agentSelect.innerHTML = "";
      if (!path || path.trim().length === 0) return;
      const res = await apiGet(`/api/agents?ckpt=${encodeURIComponent(path)}`);
      if (!res.ok) { setStatus(res.error || "Failed to list agents", "err"); return; }
      for (const a of res.agents) {
        const opt = document.createElement("option");
        opt.value = String(a.agent_index);
        opt.textContent = `${a.agent_index}:${a.agent_name}`;
        agentSelect.appendChild(opt);
      }
      const policySelect = document.getElementById("policySelect");
      const modes = Array.isArray(res.policy_modes) ? res.policy_modes : [];
      if (modes.length > 0) {
        policySelect.innerHTML = "";
        for (const m of modes) {
          const opt = document.createElement("option");
          opt.value = String(m);
          opt.textContent = String(m);
          policySelect.appendChild(opt);
        }
      }
      if (res.agents.length === 0) setStatus("No agents found in checkpoint.", "err");
      else setStatus("Ready. Click New game.", "ok");
    }

    async function refreshCheckpoints() {
      ckptSelect.innerHTML = "";
      const res = await apiGet("/api/checkpoints");
      if (!res.ok) { setStatus(res.error || "Failed to list checkpoints", "err"); return; }
      for (const c of res.checkpoints) {
        const opt = document.createElement("option");
        opt.value = c.path;
        opt.textContent = c.name;
        ckptSelect.appendChild(opt);
      }
      if (res.checkpoints.length > 0) {
        const first = res.checkpoints[0].path;
        ckptSelect.value = first;
        ckptPath.value = first;
        await loadAgentsFor(first);
      } else {
        setStatus("No checkpoints found. Put .pt files into ./checkpoints or ./experiments/**/checkpoints.", "err");
      }
    }

    async function newGame() {
      const ckpt = ckptPath.value || ckptSelect.value;
      const agentIndex = agentSelect.value;
      const payload = {
        ckpt_path: ckpt,
        agent_index: parseInt(agentIndex, 10),
        human_side: document.getElementById("humanSelect").value,
        start_player: document.getElementById("startSelect").value,
        policy_mode: document.getElementById("policySelect").value,
        device: document.getElementById("deviceSelect").value
      };
      setStatus("Starting game…");
      const res = await apiPost("/api/new_game", payload);
      if (!res.ok) { setStatus(res.error || "Failed to start", "err"); return; }
      renderState(res);
    }

    async function move(action) {
      const res = await apiPost("/api/move", {action: action});
      renderState(res);
    }

    // Build board buttons
    for (let i=0; i<9; i++) {
      const b = document.createElement("button");
      b.className = "cell";
      b.textContent = "";
      b.disabled = true;
      b.addEventListener("click", () => move(i));
      boardEl.appendChild(b);
    }

    document.getElementById("refreshBtn").addEventListener("click", refreshCheckpoints);
    ckptSelect.addEventListener("change", async () => {
      ckptPath.value = ckptSelect.value;
      await loadAgentsFor(ckptSelect.value);
      renderState({ok:true, active:false});
    });
    document.getElementById("usePathBtn").addEventListener("click", async () => {
      await loadAgentsFor(ckptPath.value);
      renderState({ok:true, active:false});
    });
    document.getElementById("newGameBtn").addEventListener("click", newGame);

    (async () => {
      await refreshCheckpoints();
      const st = await apiGet("/api/state");
      renderState(st);
    })();
  </script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # quieter
        return

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, html: str, status: int = 200) -> None:
        data = html.encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except Exception:
            length = 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_html(INDEX_HTML)
            return

        if path == "/api/checkpoints":
            self._send_json(_api_checkpoints())
            return

        if path == "/api/agents":
            qs = parse_qs(parsed.query)
            ckpt = (qs.get("ckpt") or [""])[0]
            self._send_json(_api_agents(ckpt))
            return

        if path == "/api/state":
            with _SESSION_LOCK:
                self._send_json(_state())
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)
            return

        if path == "/api/new_game":
            with _SESSION_LOCK:
                self._send_json(_new_game(payload))
            return

        if path == "/api/move":
            with _SESSION_LOCK:
                self._send_json(_move(payload))
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Play Aging Tic-Tac-Toe vs a checkpoint agent (local web UI).")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no_browser", action="store_true")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((str(args.host), int(args.port)), _Handler)
    url = f"http://{args.host}:{int(args.port)}/"
    print(f"Serving UI at: {url}")
    if not bool(args.no_browser):
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
