from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


def _ensure_repo_root_on_path() -> Path:
    here = Path(__file__).resolve()
    repo_root = here.parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return repo_root


_ensure_repo_root_on_path()
import run as eval_run  # noqa: E402


def _collect_input_files(path: Path, *, pattern: str) -> List[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        pat_raw = str(pattern).strip()
        if pat_raw:
            pats = [p.strip() for p in pat_raw.split(",") if p.strip()]
        else:
            pats = [
                "blunder_punish_seed_*.jsonl",
                "exploit_losses_seed_*.jsonl",
                "suite_blunders_seed_*.jsonl",
            ]
        files: List[Path] = []
        for pat in pats:
            files.extend([p for p in path.glob(pat) if p.is_file()])
        files = sorted(set(files), key=lambda p: str(p).lower())
        if files:
            return list(files)
        return sorted([p for p in path.glob("*.jsonl") if p.is_file()])
    raise SystemExit(f"--file must be a file or directory: {path}")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _coerce_moves(obj: Dict[str, Any]) -> List[int]:
    # suite_blunders_seed_*.jsonl records are single-position snapshots:
    # they contain "chosen_action" but not a full move list.
    if "moves" not in obj and "move_records" not in obj:
        if "chosen_action" in obj:
            return [int(obj["chosen_action"])]

    moves = obj.get("moves")
    if isinstance(moves, list):
        if not moves:
            return []
        if all(isinstance(x, (int, float)) for x in moves):
            return [int(x) for x in moves]
        if all(isinstance(x, dict) for x in moves):
            out: List[int] = []
            for m in moves:
                if "action" not in m:
                    raise SystemExit("Record has moves as objects but missing 'action'.")
                out.append(int(m["action"]))
            return out

    move_records = obj.get("move_records")
    if isinstance(move_records, list) and all(isinstance(x, dict) for x in move_records):
        out = []
        for m in move_records:
            if "action" not in m:
                raise SystemExit("Record has move_records but missing 'action'.")
            out.append(int(m["action"]))
        return out

    raise SystemExit("Replay record missing moves (expected list[int] or list[{'action':...}]).")


def _extract_actors(obj: Dict[str, Any], n_moves: int) -> List[str]:
    del n_moves
    moves = obj.get("moves")
    if isinstance(moves, list) and all(isinstance(x, dict) for x in moves):
        return [str(m.get("actor", "") or "") for m in moves]

    move_records = obj.get("move_records")
    if isinstance(move_records, list) and all(isinstance(x, dict) for x in move_records):
        return [str(m.get("actor", "") or "") for m in move_records]

    return []


def _parse_grid9(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.int8)
    if arr.shape == (3, 3):
        return arr
    if arr.size == 9:
        return arr.reshape(3, 3)
    raise ValueError(f"Expected 3x3 or 9 elements, got shape={arr.shape}")


def _start_state_from_record(obj: Dict[str, Any]) -> "eval_run.game.EnvState":
    states_before = obj.get("states_before")
    if isinstance(states_before, list) and states_before:
        try:
            st0 = dict(states_before[0])
            owner = _parse_grid9(st0["owner"])
            age = _parse_grid9(st0["age"])
            return eval_run.game.EnvState(
                owner=owner,
                age=age,
                current_player=int(st0.get("current_player", 1)),
                step_count=int(st0.get("step_count", 0)),
            )
        except Exception:
            pass

    st = obj.get("state")
    if isinstance(st, dict) and "owner" in st and "age" in st:
        try:
            owner = _parse_grid9(st["owner"])
            age = _parse_grid9(st["age"])
            return eval_run.game.EnvState(
                owner=owner,
                age=age,
                current_player=int(st.get("current_player", 1)),
                step_count=int(st.get("step_count", 0)),
            )
        except Exception:
            pass

    return eval_run.game.EnvState(
        owner=np.zeros((3, 3), dtype=np.int8),
        age=np.zeros((3, 3), dtype=np.int8),
        current_player=1,
        step_count=0,
    )


def _env_from_record(obj: Dict[str, Any]) -> "eval_run.game.AgingTTTEnv":
    max_age = int(obj.get("max_age", 3))
    max_steps = int(obj.get("max_steps", 50))
    return eval_run.game.AgingTTTEnv(max_age=max_age, max_steps=max_steps)


def _player_sym(player: int) -> str:
    if int(player) == 1:
        return "X"
    if int(player) == -1:
        return "O"
    return str(int(player))


def _agent_result(*, winner: int, agent_player: int) -> str:
    if int(winner) == 0:
        return "draw"
    return "agent_win" if int(winner) == int(agent_player) else "agent_loss"


def _build_frames(
    obj: Dict[str, Any],
    *,
    max_moves: int | None,
) -> Dict[str, Any]:
    kind = str(obj.get("kind", "replay"))
    agent_player = int(obj.get("agent_player", 0))

    moves_all = _coerce_moves(obj)
    total_moves = int(len(moves_all))
    moves = moves_all[: int(max_moves)] if max_moves is not None else moves_all
    rendered_moves = int(len(moves))
    truncated = bool(max_moves is not None and rendered_moves < total_moves)

    actors_all = _extract_actors(obj, total_moves)
    actors = actors_all[:rendered_moves] if actors_all else []

    env = _env_from_record(obj)
    start_state = _start_state_from_record(obj)

    frames: List[Dict[str, Any]] = []

    # Start frame (before any move)
    frames.append(
        {
            "kind": "start",
            "ply": -1,
            "player": int(start_state.current_player),
            "actor": "",
            "action": None,
            "row": None,
            "col": None,
            "owner": [int(x) for x in np.asarray(start_state.owner, dtype=np.int8).reshape(-1).tolist()],
            "age": [int(x) for x in np.asarray(start_state.age, dtype=np.int8).reshape(-1).tolist()],
            "step_count": int(start_state.step_count),
            "done": False,
            "winner": 0,
            "next_player": int(start_state.current_player),
            "is_blunder": False,
        }
    )

    state = start_state
    done = False
    winner = 0
    for ply, action in enumerate(moves):
        if done:
            break

        player = int(state.current_player)
        actor = ""
        if 0 <= ply < len(actors) and str(actors[ply]).strip():
            actor = str(actors[ply]).strip()
        else:
            actor = "agent" if int(player) == int(agent_player) else "br"

        next_state, done, winner = eval_run._fast_step_state(env, state, int(action))
        mark_first_blunder = kind in ("blunder_punish", "blunder_win", "blunder_draw_to_loss")
        is_blunder = bool(mark_first_blunder and int(ply) == 0)

        frames.append(
            {
                "kind": "move",
                "ply": int(ply),
                "player": int(player),
                "actor": actor,
                "action": int(action),
                "row": int(action) // 3,
                "col": int(action) % 3,
                "owner": [int(x) for x in np.asarray(next_state.owner, dtype=np.int8).reshape(-1).tolist()],
                "age": [int(x) for x in np.asarray(next_state.age, dtype=np.int8).reshape(-1).tolist()],
                "step_count": int(next_state.step_count),
                "done": bool(done),
                "winner": int(winner),
                "next_player": int(next_state.current_player),
                "is_blunder": bool(is_blunder),
            }
        )

        state = next_state

    return {
        "frames": frames,
        "total_moves": total_moves,
        "rendered_moves": rendered_moves,
        "truncated": bool(truncated),
        "moves_all": [int(a) for a in moves_all],
    }


def _pos_key_for_game(game: Dict[str, Any]) -> str:
    kind = str(game.get("kind", "replay"))
    policy_mode = str(game.get("policy_mode", ""))

    # Exploit losses always start from an empty state, so use the move sequence
    # for diversity; this keeps "unique" meaningful.
    if kind == "exploit_loss":
        moves = game.get("moves") or []
        if not isinstance(moves, list):
            moves = []
        h = hashlib.blake2b(digest_size=8)
        h.update(bytes([(int(a) & 0xFF) for a in moves]))
        h.update(int(game.get("agent_player", 0)).to_bytes(1, "little", signed=True))
        h.update(str(game.get("agent_id", "")).encode("utf-8"))
        h.update(policy_mode.encode("utf-8"))
        return h.hexdigest()

    frames = game.get("frames") or []
    if not frames:
        return ""

    st0 = dict(frames[0])
    owner = np.asarray(st0.get("owner", [0] * 9), dtype=np.int8).reshape(-1)
    age = np.asarray(st0.get("age", [0] * 9), dtype=np.int8).reshape(-1)
    player = int(st0.get("player", 0))
    step_count = int(st0.get("step_count", 0))

    h = hashlib.blake2b(digest_size=8)
    h.update(owner.tobytes())
    h.update(age.tobytes())
    h.update(int(player).to_bytes(1, "little", signed=True))
    h.update(int(step_count).to_bytes(2, "little", signed=False))
    # Keep uniqueness per agent+policy by default.
    h.update(str(game.get("agent_id", "")).encode("utf-8"))
    h.update(policy_mode.encode("utf-8"))
    return h.hexdigest()


def _normalize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    kind = str(out.get("kind", "")).strip() or "replay"

    # suite_blunders_seed_*.jsonl entries are snapshots of a single decision.
    if kind in ("blunder_win", "blunder_draw_to_loss") and "moves" not in out and "move_records" not in out:
        st = out.get("state")
        if isinstance(st, dict):
            out.setdefault("agent_player", int(st.get("current_player", 1)))

        # Ensure UI legend has chosen/optimal highlights.
        notes = out.get("notes")
        notes = dict(notes) if isinstance(notes, dict) else {}
        if "chosen_action" in out:
            notes.setdefault("chosen_action", int(out["chosen_action"]))
        if "oracle_optimal_actions" in out:
            try:
                notes.setdefault("optimal_actions", [int(a) for a in (out.get("oracle_optimal_actions") or [])])
            except Exception:
                pass
        if "oracle_value" in out:
            try:
                notes.setdefault("oracle_before", int(out.get("oracle_value")))
            except Exception:
                pass
        if "chosen_value" in out:
            try:
                notes.setdefault("oracle_after", int(out.get("chosen_value")))
            except Exception:
                pass
        out["notes"] = notes

    return out


def _result_pill_for_record(rec: Dict[str, Any]) -> tuple[str, str]:
    kind = str(rec.get("kind", "replay"))
    if kind in ("blunder_win", "blunder_draw_to_loss"):
        try:
            ob = int(rec.get("oracle_value"))
            oa = int(rec.get("chosen_value"))
            return f"blunder oracle {ob} -> {oa}", "danger"
        except Exception:
            return "blunder", "danger"

    winner = int(rec.get("winner", 0))
    agent_player = int(rec.get("agent_player", 0))
    res = _agent_result(winner=winner, agent_player=agent_player)
    res_cls = "ok" if res == "agent_win" else ("warn" if res == "draw" else "danger")
    return res, res_cls


def _write_gallery_html(
    *,
    out_path: Path,
    src_path: Path,
    records: Sequence[Dict[str, Any]],
    max_moves: int | None,
) -> None:
    parts: List[str] = []

    parts.append(
        """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>AgingTTT replay gallery</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: rgba(15, 23, 42, .70);
      --border: rgba(148,163,184,.25);
      --text: rgba(226,232,240,.95);
      --muted: rgba(148,163,184,.90);
      --x: rgba(96,165,250, 1);
      --o: rgba(245,158,11, 1);
      --cell: 78px;
      --gap: 8px;
    }
    body { margin: 0; background: radial-gradient(1200px 900px at 20% 0%, rgba(59,130,246,.20), transparent 60%), var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; }
    .wrap { max-width: 1100px; margin: 0 auto; padding: 22px 16px 60px; }
    h1 { margin: 0 0 6px; font-size: 22px; }
    p { margin: 0 0 16px; color: var(--muted); }
    .topbar { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    .toggle { display: flex; gap: 8px; align-items: center; padding: 8px 10px; border-radius: 12px; background: rgba(148,163,184,.10); border: 1px solid var(--border); color: var(--text); font-size: 13px; }
    .counts { color: var(--muted); font-size: 13px; }
    .toc { display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0 18px; padding: 0; list-style: none; }
    .toc a { display: inline-block; padding: 8px 10px; border-radius: 12px; background: rgba(148,163,184,.10); border: 1px solid var(--border); color: var(--text); text-decoration: none; font-size: 13px; }
    .toc a:hover { background: rgba(148,163,184,.14); }

    .game { margin-top: 18px; padding: 14px; border: 1px solid var(--border); border-radius: 16px; background: var(--card); }
    .game h2 { margin: 0 0 6px; font-size: 16px; }
    .meta { color: var(--muted); font-size: 13px; line-height: 1.35; }
    details { margin-top: 10px; }
    details > summary { cursor: pointer; color: var(--muted); font-size: 13px; }
    pre { margin: 8px 0 0; white-space: pre-wrap; overflow-wrap: anywhere; background: rgba(2,6,23,.35); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; color: var(--muted); font-size: 12px; }

    .viewer { margin-top: 12px; border: 1px solid var(--border); border-radius: 14px; background: rgba(2,6,23,.30); padding: 12px; }
    .viewerTop { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
    .frameLabel { font-size: 12px; color: var(--muted); line-height: 1.25; }
    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    button {
      appearance: none; border: 1px solid var(--border); background: rgba(148,163,184,.08);
      color: var(--text); padding: 6px 10px; border-radius: 10px; cursor: pointer; font-size: 12px;
    }
    button:hover { background: rgba(148,163,184,.12); }
    button:disabled { opacity: .45; cursor: not-allowed; }
    input[type="range"] { width: 220px; }
    .pos { font-size: 12px; color: var(--muted); }

    .viewerBody { display: grid; grid-template-columns: auto 180px; gap: 14px; align-items: start; }
    .board { display: grid; grid-template-columns: repeat(3, var(--cell)); gap: var(--gap); justify-content: start; }
    .cell { width: var(--cell); height: var(--cell); background: rgba(17,26,46,.85); border: 1px solid var(--border); border-radius: 10px; box-sizing: border-box; position: relative; }
    .cell.empty { background: rgba(17,26,46,.55); }
    .piece { display: flex; align-items: center; justify-content: center; width: 100%; height: 100%; font-weight: 900; font-size: calc(var(--cell) * .52); transform: scale(var(--piece-scale, 1)); opacity: var(--piece-opacity, 1); text-shadow: 0 10px 24px rgba(0,0,0,.35); }
    .cell.x .piece { color: rgba(96,165,250, var(--piece-alpha, 1)); }
    .cell.o .piece { color: rgba(245,158,11, var(--piece-alpha, 1)); }
    .cell.x.vanish { border-color: rgba(96,165,250,.55); box-shadow: 0 0 0 3px rgba(96,165,250,.15) inset; }
    .cell.o.vanish { border-color: rgba(245,158,11,.55); box-shadow: 0 0 0 3px rgba(245,158,11,.15) inset; }
    .cell.lastMove::after {
      content: ""; position: absolute; inset: 6px; border-radius: 8px; border: 2px solid rgba(226,232,240,.65);
    }
    .cell.blunderMove::after {
      content: ""; position: absolute; inset: 5px; border-radius: 9px; border: 3px solid rgba(251,113,133,.80);
      box-shadow: 0 0 0 5px rgba(251,113,133,.12);
    }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); background: rgba(148,163,184,.08); font-size: 12px; color: var(--muted); }
    .pill.danger { border-color: rgba(251,113,133,.55); color: rgba(251,113,133,.95); background: rgba(251,113,133,.10); }
    .pill.ok { border-color: rgba(52,211,153,.45); color: rgba(52,211,153,.95); background: rgba(52,211,153,.10); }
    .pill.warn { border-color: rgba(245,158,11,.45); color: rgba(245,158,11,.95); background: rgba(245,158,11,.10); }

    .legendWrap { border: 1px solid var(--border); border-radius: 12px; background: rgba(2,6,23,.22); padding: 10px; }
    .legendTitle { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
    .legendGrid { --lcell: 48px; display: grid; grid-template-columns: repeat(3, var(--lcell)); gap: 8px; }
    .lcell { width: var(--lcell); height: var(--lcell); border-radius: 10px; border: 1px solid var(--border); background: rgba(17,26,46,.55); display: flex; align-items: center; justify-content: center; color: rgba(226,232,240,.85); font-weight: 800; font-size: 14px; position: relative; }
    .lcell.opt { border-color: rgba(52,211,153,.55); box-shadow: 0 0 0 3px rgba(52,211,153,.10) inset; }
    .lcell.chosen { border-color: rgba(251,113,133,.75); box-shadow: 0 0 0 3px rgba(251,113,133,.14) inset; }
    .lcell.lastMove::after { content: \"\"; position: absolute; inset: 6px; border-radius: 8px; border: 2px solid rgba(226,232,240,.65); }
    .lcell.blunderMove::after { content: \"\"; position: absolute; inset: 5px; border-radius: 9px; border: 3px solid rgba(251,113,133,.85); box-shadow: 0 0 0 5px rgba(251,113,133,.10); }
    .legendHint { margin-top: 10px; font-size: 12px; color: var(--muted); line-height: 1.25; }

    @media (max-width: 820px) {
      .viewerBody { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="wrap">
"""
    )

    parts.append(f"<h1>Replay gallery</h1>\n")
    parts.append(
        "<p>Each record has a single board view. Use arrows/slider to step through frames. White outline = last move. Red outline = agent blunder (blunder_punish + suite_blunders snapshots).</p>\n"
    )
    parts.append(
        f"<div class=\"meta\">Source: <code>{html.escape(str(src_path))}</code></div>\n"
    )
    if max_moves is not None:
        parts.append(
            f"<div class=\"meta\">NOTE: rendered with --max_moves={int(max_moves)} (games may look unfinished). Re-run without --max_moves to see full games.</div>\n"
        )

    parts.append('<div class="topbar">')
    parts.append('<label class="toggle"><input id="uniqueToggle" type="checkbox" checked /> only unique start positions</label>')
    parts.append('<span class="counts" id="counts"></span>')
    parts.append("</div>\n")

    if not records:
        parts.append("<p>No records found.</p>\n</div></body></html>")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(parts), encoding="utf-8", newline="\n")
        return

    # TOC
    parts.append("<ul class=\"toc\">")
    games_data: List[Dict[str, Any]] = []

    for i, rec in enumerate(records):
        rec = _normalize_record(rec)
        kind = str(rec.get("kind", "replay"))
        agent_id = str(rec.get("agent_id", ""))
        pill_label, _ = _result_pill_for_record(rec)
        label = f"[{i}] {kind} {agent_id} {pill_label}"
        parts.append(f"<li data-game=\"{i}\"><a href=\"#game-{i}\">{html.escape(label)}</a></li>")
    parts.append("</ul>\n")

    for i, rec in enumerate(records):
        rec = _normalize_record(rec)
        kind = str(rec.get("kind", "replay"))
        agent_id = str(rec.get("agent_id", ""))
        ckpt_name = str(rec.get("ckpt_name", ""))
        policy_mode = str(rec.get("policy_mode", ""))
        seed = rec.get("seed", None)
        agent_player = int(rec.get("agent_player", 0))
        winner = int(rec.get("winner", 0))
        max_age = int(rec.get("max_age", 3))
        max_steps = int(rec.get("max_steps", 50))

        built = _build_frames(rec, max_moves=max_moves)
        frames = list(built["frames"])
        moves_total = int(built["total_moves"])
        moves_rendered = int(built["rendered_moves"])
        truncated = bool(built["truncated"])
        rendered_done = bool(frames[-1]["done"]) if frames else False

        blunder_frame = None
        for fi, fr in enumerate(frames):
            if bool(fr.get("is_blunder", False)):
                blunder_frame = int(fi)
                break

        games_data.append(
            {
                "index": int(i),
                "kind": kind,
                "agent_id": agent_id,
                "agent_player": int(agent_player),
                "winner": int(winner),
                "result": _result_pill_for_record(rec)[0],
                "seed": seed,
                "ckpt_name": ckpt_name,
                "policy_mode": policy_mode,
                "max_age": int(max_age),
                "max_steps": int(max_steps),
                "moves_total": int(moves_total),
                "moves_rendered": int(moves_rendered),
                "truncated": bool(truncated),
                "rendered_done": bool(rendered_done),
                "blunder_frame": blunder_frame,
                "notes": rec.get("notes") if isinstance(rec.get("notes"), dict) else {},
                "moves": built.get("moves_all") if isinstance(built.get("moves_all"), list) else [],
                "frames": frames,
            }
        )

        parts.append(f"<section class=\"game\" id=\"game-{i}\">")

        res, res_cls = _result_pill_for_record(rec)
        trunc_pill = ""
        if truncated:
            trunc_pill = f' <span class="pill warn">TRUNCATED moves={moves_rendered}/{moves_total}</span>'

        parts.append(
            f"<h2>Game {i} <span class=\"pill\">{html.escape(kind)}</span> "
            f"<span class=\"pill {res_cls}\">{html.escape(res)}</span>{trunc_pill}</h2>"
        )

        if kind in ("blunder_win", "blunder_draw_to_loss"):
            parts.append(
                "<div class=\"meta\"><span class=\"pill warn\">SNAPSHOT</span> "
                "suite_blunders are single-position records (not full games). For continuation, see blunder_punish traces.</div>"
            )

        meta_bits: List[str] = []
        if agent_id:
            meta_bits.append(f"agent_id={agent_id}")
        meta_bits.append(f"agent={_player_sym(agent_player)} ({agent_player})")
        if int(agent_player) in (1, -1):
            meta_bits.append(f"opponent={_player_sym(-agent_player)} ({-agent_player})")
        if kind in ("blunder_win", "blunder_draw_to_loss"):
            try:
                meta_bits.append(f"oracle={int(rec.get('oracle_value'))}->{int(rec.get('chosen_value'))}")
            except Exception:
                pass
            if "chosen_action" in rec:
                try:
                    meta_bits.append(f"chosen_action={int(rec.get('chosen_action'))}")
                except Exception:
                    pass
            if "remaining_moves" in rec:
                try:
                    meta_bits.append(f"remaining_moves={int(rec.get('remaining_moves'))}")
                except Exception:
                    pass
        else:
            meta_bits.append(f"winner={'draw' if winner == 0 else _player_sym(winner)} ({winner})")
        if ckpt_name:
            meta_bits.append(f"ckpt_name={ckpt_name}")
        if policy_mode:
            meta_bits.append(f"policy_mode={policy_mode}")
        if seed is not None:
            meta_bits.append(f"seed={seed}")
        meta_bits.append(f"max_age={max_age}")
        meta_bits.append(f"max_steps={max_steps}")
        parts.append(f"<div class=\"meta\">{' | '.join(html.escape(x) for x in meta_bits)}</div>")

        notes = rec.get("notes")
        if isinstance(notes, dict) and notes:
            # Show a compact hint for blunder games.
            if kind in ("blunder_punish", "blunder_win", "blunder_draw_to_loss"):
                try:
                    ob = int(notes.get("oracle_before"))
                    oa = int(notes.get("oracle_after"))
                    ca = notes.get("chosen_action")
                    opt = notes.get("optimal_actions")
                    hint = f"BLUNDER: oracle {ob} -> {oa} | chosen_action={ca} | optimal_actions={opt}"
                    parts.append(f"<div class=\"meta\"><span class=\"pill danger\">{html.escape(hint)}</span></div>")
                except Exception:
                    pass

            parts.append("<details><summary>notes</summary><pre>" + html.escape(json.dumps(notes, ensure_ascii=False, indent=2)) + "</pre></details>")

        # Viewer placeholder (JS will render frames).
        parts.append(f"<div class=\"viewer\" data-game=\"{i}\">")
        parts.append("<div class=\"viewerTop\">")
        parts.append("<div class=\"frameLabel\">loading…</div>")
        parts.append("<div class=\"controls\">")
        parts.append("<button data-act=\"first\">⏮</button>")
        parts.append("<button data-act=\"prev\">◀</button>")
        parts.append(f"<input class=\"slider\" type=\"range\" min=\"0\" max=\"0\" value=\"0\" step=\"1\"/>")
        parts.append("<button data-act=\"next\">▶</button>")
        parts.append("<button data-act=\"last\">⏭</button>")
        parts.append("<button data-act=\"blunder\" disabled>Blunder</button>")
        parts.append("<span class=\"pos\"></span>")
        parts.append("</div></div>")

        parts.append('<div class="viewerBody">')

        parts.append("<div class=\"board\">")
        for _ in range(9):
            parts.append('<div class="cell empty"><span class="piece"></span></div>')
        parts.append("</div>")  # board

        parts.append('<div class="legendWrap">')
        parts.append('<div class="legendTitle">Action map (0..8)</div>')
        parts.append('<div class="legendGrid">')
        for a in range(9):
            parts.append(f'<div class="lcell" data-a="{a}">{a}</div>')
        parts.append("</div>")  # legendGrid
        parts.append('<div class="legendHint">green = optimal, red = chosen</div>')
        parts.append("</div>")  # legendWrap

        parts.append("</div>")  # viewerBody
        parts.append("</div>")  # viewer
        parts.append("</section>\n")

    # Add position grouping info.
    groups: Dict[str, List[int]] = {}
    for g in games_data:
        k = _pos_key_for_game(g)
        g["pos_key"] = k
        if not k:
            continue
        groups.setdefault(k, []).append(int(g["index"]))

    def _rep_priority(idx: int) -> tuple[int, int, int, int]:
        g = games_data[int(idx)]
        kind = str(g.get("kind", "replay"))
        if kind == "blunder_punish":
            kind_pri = 0
        elif kind == "exploit_loss":
            kind_pri = 1
        elif kind in ("blunder_win", "blunder_draw_to_loss"):
            kind_pri = 2
        else:
            kind_pri = 3

        done_pri = 0 if bool(g.get("rendered_done")) else 1
        moves_pri = -int(g.get("moves_total", 0))
        return (int(kind_pri), int(done_pri), int(moves_pri), int(idx))

    rep_by_key: Dict[str, int] = {}
    for k, ids in groups.items():
        if not ids:
            continue
        rep_by_key[k] = int(min(ids, key=_rep_priority))

    for g in games_data:
        k = str(g.get("pos_key", ""))
        ids = groups.get(k, []) if k else []
        g["pos_group_size"] = int(len(ids)) if ids else 1
        rep = rep_by_key.get(k, int(ids[0]) if ids else int(g["index"]))
        g["pos_is_first"] = bool(ids and int(g["index"]) == int(rep))

    # Embed data + JS renderer
    data_json = json.dumps(games_data, ensure_ascii=False)
    data_json = data_json.replace("</", "<\\/")
    parts.append(f'<script id="games-data" type="application/json">{data_json}</script>\n')

    parts.append(
        """
<script>
  function playerSym(p) {
    if (p === 1) return "X";
    if (p === -1) return "O";
    return String(p);
  }
  function actorLabel(actor, player, agentPlayer) {
    const a = String(actor || "").toLowerCase();
    if (a === "agent") return "Agent";
    if (a === "br" || a === "opp" || a === "opponent" || a === "best_response") return "Opponent";
    // Fallback if missing: infer by player id
    if (!a) return (player === agentPlayer) ? "Agent" : "Opponent";
    return actor;
  }

  function renderGame(game, viewerEl) {
    const labelEl = viewerEl.querySelector(".frameLabel");
    const slider = viewerEl.querySelector(".slider");
    const posEl = viewerEl.querySelector(".pos");
    const btnFirst = viewerEl.querySelector("button[data-act='first']");
    const btnPrev = viewerEl.querySelector("button[data-act='prev']");
    const btnNext = viewerEl.querySelector("button[data-act='next']");
    const btnLast = viewerEl.querySelector("button[data-act='last']");
    const btnBlunder = viewerEl.querySelector("button[data-act='blunder']");
    const cells = Array.from(viewerEl.querySelectorAll(".board .cell"));
    const lcells = Array.from(viewerEl.querySelectorAll(".legendGrid .lcell"));

    const frames = game.frames || [];
    const maxAge = Number(game.max_age || 3);
    const lastAge = Math.max(0, maxAge - 1);
    let idx = 0;

    const notes = game.notes || {};
    const chosenAction = (notes.chosen_action === null || notes.chosen_action === undefined) ? null : Number(notes.chosen_action);
    const optimalActions = Array.isArray(notes.optimal_actions) ? notes.optimal_actions.map((x) => Number(x)) : [];

    slider.min = "0";
    slider.max = String(Math.max(0, frames.length - 1));
    slider.value = "0";

    if (game.blunder_frame !== null && game.blunder_frame !== undefined) {
      btnBlunder.disabled = false;
    }

    // Static legend highlights (chosen/optimal for the blunder position, if present).
    for (let a = 0; a < lcells.length; a++) {
      const el = lcells[a];
      el.classList.remove("opt", "chosen", "lastMove", "blunderMove");
      const aa = Number(el.getAttribute("data-a") || "-1");
      if (optimalActions.includes(aa)) el.classList.add("opt");
      if (chosenAction !== null && aa === chosenAction) el.classList.add("chosen");
    }

    function clearCell(cell) {
      cell.classList.add("empty");
      cell.classList.remove("x", "o", "vanish", "lastMove", "blunderMove");
      cell.style.removeProperty("--piece-scale");
      cell.style.removeProperty("--piece-opacity");
      cell.style.removeProperty("--piece-alpha");
      const piece = cell.querySelector(".piece");
      if (piece) piece.textContent = "";
    }

    function setCell(cell, owner, age) {
      const piece = cell.querySelector(".piece");
      if (!piece) return;
      if (owner === 0) {
        clearCell(cell);
        return;
      }
      cell.classList.remove("empty");
      cell.classList.toggle("x", owner === 1);
      cell.classList.toggle("o", owner === -1);

      const sym = owner === 1 ? "X" : "O";
      piece.textContent = sym;

      const t = lastAge > 0 ? Math.max(0, Math.min(1, age / lastAge)) : 0;
      const scale = 1.0 - 0.30 * t;
      const opacity = 1.0 - 0.55 * t;
      const alpha = 1.0 - 0.35 * t;
      cell.style.setProperty("--piece-scale", scale.toFixed(3));
      cell.style.setProperty("--piece-opacity", opacity.toFixed(3));
      cell.style.setProperty("--piece-alpha", alpha.toFixed(3));

      cell.classList.toggle("vanish", (lastAge > 0) && (age >= lastAge));
    }

    function render(i) {
      if (!frames.length) {
        labelEl.textContent = "No frames.";
        cells.forEach(clearCell);
        return;
      }
      idx = Math.max(0, Math.min(i, frames.length - 1));
      const fr = frames[idx];

      // label
      const frKind = String(fr.kind || "");
      const ply = Number(fr.ply);
      const player = Number(fr.player || 0);
      const nextPlayer = Number(fr.next_player || 0);
      const actor = actorLabel(fr.actor, player, Number(game.agent_player || 0));
      const action = (fr.action === null || fr.action === undefined) ? null : Number(fr.action);
      const row = (fr.row === null || fr.row === undefined) ? null : Number(fr.row);
      const col = (fr.col === null || fr.col === undefined) ? null : Number(fr.col);
      const stepCount = Number(fr.step_count || 0);
      const done = Boolean(fr.done);
      const w = Number(fr.winner || 0);
      const isBlunder = Boolean(fr.is_blunder);

      let s = "";
      if (frKind === "start") {
        s = `Start | to_move=${playerSym(player)} | step=${stepCount}`;
      } else {
        const by = `${actor}(${playerSym(player)})`;
        const aStr = (action === null) ? "" : `a=${action} (${row},${col})`;
        s = `Frame ${idx}/${frames.length-1} | ply=${ply} | ${by} played ${aStr} | next=${playerSym(nextPlayer)} | step=${stepCount}`;
      }
      if (isBlunder) s += "  <-- AGENT BLUNDER";
      if (done) s += ` | DONE winner=${w === 0 ? "draw" : playerSym(w)}`;
      labelEl.textContent = s;

      // board
      for (let k = 0; k < 9; k++) {
        const cell = cells[k];
        cell.classList.remove("lastMove", "blunderMove");
        const owner = Number((fr.owner || [])[k] || 0);
        const age = Number((fr.age || [])[k] || 0);
        setCell(cell, owner, age);
      }
      for (const el of lcells) el.classList.remove("lastMove", "blunderMove");

      if (action !== null && action >= 0 && action < 9) {
        cells[action].classList.add("lastMove");
        if (isBlunder) cells[action].classList.add("blunderMove");
        const l = lcells[action];
        if (l) {
          l.classList.add("lastMove");
          if (isBlunder) l.classList.add("blunderMove");
        }
      }

      slider.value = String(idx);
      posEl.textContent = `frame ${idx}/${frames.length-1}`;
    }

    slider.addEventListener("input", () => render(parseInt(slider.value || "0", 10)));
    btnFirst.addEventListener("click", () => render(0));
    btnPrev.addEventListener("click", () => render(idx - 1));
    btnNext.addEventListener("click", () => render(idx + 1));
    btnLast.addEventListener("click", () => render(frames.length - 1));
    btnBlunder.addEventListener("click", () => {
      if (game.blunder_frame !== null && game.blunder_frame !== undefined) render(Number(game.blunder_frame));
    });

    render(0);
  }

  window.addEventListener("DOMContentLoaded", () => {
    const dataEl = document.getElementById("games-data");
    if (!dataEl) return;
    const games = JSON.parse(dataEl.textContent || "[]");

    // Tag DOM sections with position grouping so we can hide duplicates.
    for (const g of games) {
      const sec = document.getElementById(`game-${g.index}`);
      if (!sec) continue;
      sec.dataset.posKey = String(g.pos_key || "");
      sec.dataset.posFirst = g.pos_is_first ? "1" : "0";
      sec.dataset.posGroupSize = String(g.pos_group_size || 1);
    }

    function applyUniqueFilter() {
      const cb = document.getElementById("uniqueToggle");
      const onlyUnique = cb ? cb.checked : true;
      let shown = 0;
      let total = 0;
      for (const g of games) {
        const sec = document.getElementById(`game-${g.index}`);
        const tocLi = document.querySelector(`.toc li[data-game='${g.index}']`);
        if (!sec) continue;
        total += 1;
        const isFirst = sec.dataset.posFirst === "1";
        const visible = (!onlyUnique) || isFirst;
        sec.style.display = visible ? "" : "none";
        if (tocLi) tocLi.style.display = visible ? "" : "none";
        if (visible) shown += 1;
      }
      const countsEl = document.getElementById("counts");
      if (countsEl) countsEl.textContent = `showing ${shown}/${total} games` + (onlyUnique ? " (unique positions)" : "");
    }

    const cb = document.getElementById("uniqueToggle");
    if (cb) cb.addEventListener("change", applyUniqueFilter);
    applyUniqueFilter();

    for (const g of games) {
      const viewer = document.querySelector(`.viewer[data-game='${g.index}']`);
      if (viewer) renderGame(g, viewer);
    }
  });
</script>
"""
    )

    parts.append("</div></body></html>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8", newline="\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert replay JSONL to a visual HTML gallery (board snapshots).")
    ap.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to a .jsonl trace file OR a directory containing trace .jsonl files.",
    )
    ap.add_argument("--out", type=str, default="", help="Output HTML path (default: <file>_viz/index.html).")
    ap.add_argument(
        "--pattern",
        type=str,
        default="",
        help=(
            "When --file is a directory: comma-separated glob patterns. "
            "Default: blunder_punish_seed_*.jsonl, exploit_losses_seed_*.jsonl, suite_blunders_seed_*.jsonl "
            "(fallback: *.jsonl)."
        ),
    )
    ap.add_argument("--max_games", type=int, default=None, help="Render at most N games/records from the JSONL.")
    ap.add_argument("--max_moves", type=int, default=None, help="Render at most N moves per game.")
    ap.add_argument("--open", type=int, default=0, choices=[0, 1], help="Open the HTML after generating (default: 0).")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    src = Path(args.file)
    input_files = _collect_input_files(src, pattern=str(args.pattern))
    if not input_files:
        raise SystemExit(f"No .jsonl files found under: {src}")

    if str(args.out).strip():
        out_path = Path(args.out)
    else:
        if src.is_dir():
            out_dir = src / "replay_viz"
        else:
            out_dir = input_files[0].parent / f"{input_files[0].stem}_viz"
        out_path = out_dir / "index.html"

    records: List[Dict[str, Any]] = []
    for p in input_files:
        for rec in _read_jsonl(p):
            # Attach the origin for debugging/filtering (kept out of labels unless you open notes/json).
            if "source_file" not in rec:
                rec = dict(rec)
                rec["source_file"] = str(p)
            records.append(rec)

    if args.max_games is not None:
        records = records[: int(args.max_games)]

    _write_gallery_html(
        out_path=out_path,
        src_path=src,
        records=records,
        max_moves=args.max_moves if args.max_moves is None else int(args.max_moves),
    )
    print(str(out_path))

    if bool(int(args.open)):
        try:
            webbrowser.open(out_path.resolve().as_uri())
        except Exception:
            pass


if __name__ == "__main__":
    main()
