# `eval/` — Eval CLI + UI + Tools

`eval/` je “orodna” mapa za delo s checkpoint-i (AZ in PPO).

## UI: človek vs agent

```powershell
py -m eval.play_ui
```

UI išče checkpoint-e v:
- `./checkpoints/*.pt`
- `./experiments/**/checkpoints/*.pt`
- `./az/experiments/**/checkpoints/*.pt`
- `./ppo/experiments/**/checkpoints/*.pt`

## CLI backendi

```powershell
py -m eval.run_az --help
py -m eval.run_ppo --help
```

## Tools

```powershell
py -m eval.tools.exact_from_start_eval --help
```

