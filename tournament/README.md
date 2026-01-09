# `tournament/` — League / Round-Robin Eval

Turnir eval, ki naloži agente iz `.pt` checkpoint-ov in izvede fixture-je na vnaprej generiranih start-state-ih.

## Zagon

```powershell
py -m tournament.league --help
py -m tournament.league --ckpt_dir experiments\\<run>\\checkpoints --ckpt latest --out_dir league_out
```

