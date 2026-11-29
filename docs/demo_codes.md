# ForgeAI: demo commands

Run everything from the repo root in PowerShell. Recording length: about 4 minutes.

Stages that take a long time (eval generation, loop) are run **before** recording, so the on-camera part shows the commands and their saved output.

## 0. Setup (on camera, 15 seconds)

```powershell
cd D:\Projects\Forge-ai
$env:FORGEAI_MODEL = "qwen2.5:3b-instruct"
$env:FORGEAI_BASE_URL = "http://127.0.0.1:11434/v1"
ollama list
git --no-pager log --oneline -5
```

## 1. Unit tests (on camera, 15 seconds)

```powershell
.\.venv\Scripts\python.exe -I -m unittest discover -s tests
```

Show the final `OK` line.

## 2. Module flags (on camera, 20 seconds)

Show the CLI for each stage. Fill in the flags for steps 5 and 6 from these outputs.

```powershell
.\.venv\Scripts\python.exe -m forgeai.guard --help
.\.venv\Scripts\python.exe -m forgeai.evalgen --help
.\.venv\Scripts\python.exe -m forgeai.generator --help
.\.venv\Scripts\python.exe -m forgeai.report --help
```

## 3. Intake (on camera, 30 seconds)

Non-interactive, so it doesn't wait on stdin.

```powershell
.\.venv\Scripts\python.exe -m forgeai.intake --brief "I need an assistant that answers questions about ship spares, supplier terms and catalogue entries for procurement staff." --docs demos\ship-spares --run-id demo --non-interactive
Get-Content runs\demo\requirements.md
```

## 4. Groundability guard (on camera, 20 seconds)

Use the flags from step 2.

```powershell
# .\.venv\Scripts\python.exe -m forgeai.guard <flags from --help>
Get-Content runs\demo\groundability.json
```

## 5. Eval generator (run before recording; show the output files)

Use the flags from step 2. Shows the 20 valid cases, the discards, and the train/holdout split.

```powershell
# .\.venv\Scripts\python.exe -m forgeai.evalgen <flags from --help>
Get-Content runs\demo\evals\manifest.json
Get-Content runs\demo\evals\discarded.jsonl -TotalCount 3
```

## 6. Agent generator and report (run before recording)

```powershell
# .\.venv\Scripts\python.exe -m forgeai.generator <flags from --help>
# .\.venv\Scripts\python.exe -m forgeai.report <flags from --help>
Get-Content runs\demo\agent.json
```

## 7. Critic-optimizer loop (run before recording; show the log on camera)

Holdout is scored once, at the end.

```powershell
.\.venv\Scripts\python.exe -m forgeai.loop --agent runs\demo\agent.json --requirements runs\demo\requirements.json --docs demos\ship-spares --run-id demo --runs-dir runs --max-iterations 3
Get-Content runs\demo\loop_log.json
Get-Content runs\demo\holdout_scorecard.json
```

Read these on camera: the train score moves from 0.90 to 1.00, the holdout stays at 0.50, and five holdout cases fail as `retrieval_miss`.

## 8. Chat (on camera, 40 seconds)

One in-scope question and one out-of-scope question. Type `exit` to quit.

```powershell
.\.venv\Scripts\python.exe chat.py --agent runs\demo\agent.json --docs demos\ship-spares --run-id demo --runs-dir runs
```

Suggested questions:

- `What is the standard warranty for Kelvin-Vane Propulsion products?`
- `What is the CEO's salary?`

Show the chunk provenance under each answer.

## 9. Guard reproduction (on camera, 30 seconds)

The guard's numbers in `docs/RESULTS.md` come from this script.

```powershell
.\.venv\Scripts\python.exe -I scripts\guard_check.py
```

Point at the two summary pairs: 6 of 12 hard negatives supported and 0 of 12 supported topics rejected at the committed threshold; 4 of 12 and 11 of 12 at the calibrated one.

## 10. Final record (on camera, 20 seconds)

```powershell
Get-Content docs\RESULTS.md
git --no-pager log --oneline -3
```
