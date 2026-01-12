# Aging Tic-Tac-Toe (AZ + PPO) + Tournament + Eval

Repo je razdeljen na 4 “produkte”:
- `az/`: AlphaZero-style league (MCTS + self-play)
- `ppo/`: League PPO (GAE + self-play liga)
- `tournament/`: round-robin/league turnir eval za `.pt` checkpoint-e
- `eval/`: eval CLI + play UI + orodja (dela z AZ in PPO checkpoint-i)

## Namestitev

Python 3.10+.

```powershell
py -m pip install torch numpy pyyaml matplotlib
```

## Trening

**AZ**
```powershell
py -m az.main_train
```

**PPO**
```powershell
py -m ppo.main_train
```

`experiments/` in `*.pt` so ignorirani v `.gitignore` (ne pushaj na GitHub).

## Eval

**Play UI (človek vs agent)**
```powershell
py -m eval.play_ui
```

**Eval backend (ohranja “stari” obseg eval-a)**
```powershell
py -m eval.run_az --help
py -m eval.run_ppo --help
```

## Tournament (round-robin liga)

```powershell
py -m tournament.league --help
py -m tournament.league --ckpt_dir experiments\\<run>\\checkpoints --ckpt latest --out_dir league_out
```


## Checkpointi modelov (Hugging Face)

Naučeni checkpointi modelov so shranjeni na Hugging Face:

- Hugging Face repozitorij: https://huggingface.co/lukaJiglic/TicTacToe

