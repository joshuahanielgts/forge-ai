# ForgeAI: demo commands

Run everything from the repo root in PowerShell. Target length: about 6 minutes. Steps marked **[BEFORE RECORDING]** take a long time; run them first and show their saved output on camera.

Steps marked **[VERIFY FLAGS]** use flags I have not confirmed from `--help`. Run step 2 first, then replace the placeholder with the real flags. Do not record a command you have not seen work.

The video must say what does not work. Section C shows the failed Demo 1 run on purpose.

---

## 0. Setup (on camera, 15 seconds)

```powershell
cd D:\Projects\Forge-ai
$env:FORGEAI_MODEL = "qwen2.5:3b-instruct"
$env:FORGEAI_BASE_URL = "http://127.0.0.1:11434/v1"
ollama list
git --no-pager log --oneline -6
```

## 1. Unit tests (on camera, 20 seconds)

```powershell
.\.venv\Scripts\python.exe -I -m unittest discover -s tests
```

Read the final `OK` line and the test count.

## 2. Module flags (on camera, 30 seconds)

Run this first. It fills the placeholders in steps 4, 6, 7 and 8.

```powershell
.\.venv\Scripts\python.exe -m forgeai.intake --help
.\.venv\Scripts\python.exe -m forgeai.guard --help
.\.venv\Scripts\python.exe -m forgeai.evalgen --help
.\.venv\Scripts\python.exe -m forgeai.generator --help
.\.venv\Scripts\python.exe -m forgeai.loop --help
.\.venv\Scripts\python.exe -m forgeai.report --help
```

## A. Demo 2: ship-spares (the one that ran end to end)

### A1. Intake (on camera, 30 seconds) **[VERIFY FLAGS]**

Confirm `--non-interactive` exists in step 2 before recording.

```powershell
.\.venv\Scripts\python.exe -m forgeai.intake --brief "I need an assistant that answers questions about ship spares, supplier terms and catalogue entries for procurement staff." --docs demos\ship-spares --run-id demo --non-interactive
Get-Content runs\demo\requirements.md
```

### A2. Groundability guard (on camera, 20 seconds) **[VERIFY FLAGS]**

```powershell
# .\.venv\Scripts\python.exe -m forgeai.guard <flags from step 2>
Get-Content runs\demo\groundability.json
```

Read the `status` of each topic. Every must-answer topic should be `supported`. If one is not, the run stops here.

### A3. Eval generator (BEFORE RECORDING; show the output on camera) **[VERIFY FLAGS]**

```powershell
# .\.venv\Scripts\python.exe -m forgeai.evalgen <flags from step 2>
Get-Content runs\demo\evals\manifest.json
Get-Content runs\demo\evals\discarded.jsonl -TotalCount 3
```

Read on camera: the case counts per type, the number of discarded cases, and the holdout hash in `manifest.json`.

### A4. Agent generator and report (BEFORE RECORDING) **[VERIFY FLAGS]**

```powershell
# .\.venv\Scripts\python.exe -m forgeai.generator <flags from step 2>
# .\.venv\Scripts\python.exe -m forgeai.report <flags from step 2>
Get-Content runs\demo\agent.json
```

Read on camera: the tool list in `agent.json`. Every tool must be justified by a requirement.

### A5. Critic-optimizer loop (BEFORE RECORDING; show the log on camera)

```powershell
.\.venv\Scripts\python.exe -m forgeai.loop --agent runs\demo\agent.json --requirements runs\demo\requirements.json --docs demos\ship-spares --run-id demo --runs-dir runs --max-iterations 3
Get-Content runs\demo\loop_log.json
Get-Content runs\demo\holdout_scorecard.json
```

Read on camera: the train score moves from 0.90 to 1.00. The holdout stays at 0.50. Five holdout cases fail as `retrieval_miss`. Say that the holdout is small and that the score is not a claim of correctness.

### A6. Chat (on camera, 40 seconds)

```powershell
.\.venv\Scripts\python.exe chat.py --agent runs\demo\agent.json --docs demos\ship-spares --run-id demo --runs-dir runs
```

Ask these two questions, then type `exit`:

- `What is the standard warranty for Kelvin-Vane Propulsion products?`
- `What is the CEO's salary?`
  Show the chunk provenance under each answer. The second question must be refused. Check the warranty answer against the source PDF before recording. If it is not in the source, say so on camera.

## B. Demo 1: hr-policy (partial run, not a passing demo)

### B1. Brief and source (on camera, 20 seconds)

```powershell
Get-Content demos\hr-policy\brief.txt
Get-Content demos\hr-policy\SOURCES.md
Get-ChildItem demos\hr-policy\source
```

Say on camera: the URL in `SOURCES.md` is being verified. Keep this line in the video until it is verified.

### B2. Committed requirements and guard, before the fix (on camera, 30 seconds)

```powershell
Get-Content runs\hr-policy\groundability.json
```

Read on camera: leave, benefits, compensation and conduct show `unsupported`. Workplace policies shows `supported`. This was the run before defect 1 was fixed.

### B3. Guard after the fix (on camera, 30 seconds) **[VERIFY FLAGS]**

```powershell
# .\.venv\Scripts\python.exe -m forgeai.guard <flags from step 2> --run-id hr-policy-recheck
Get-Content runs\hr-policy-recheck\groundability.json
```

Read on camera: the four topics now show `supported`. Say that this is one matched term each, against a threshold calibrated on four toy files. It does not show the topics are answerable. Conduct matches mainly the sexual harassment passage.

### B4. Eval shortfall (on camera, 20 seconds)

```powershell
Get-Content runs\hr-policy\evals\shortfalls.jsonl
Get-Content runs\hr-policy\evals\discarded.jsonl -TotalCount 3
```

Read on camera: answerable cases 3 of 12 requested, edge cases 5 of 6. The eval gate failed.

### B5. Known failure: the loop (optional; 20 seconds)

Run this only to show the defect. It will fail because there is no `agent.json` for hr-policy.

```powershell
.\.venv\Scripts\python.exe -m forgeai.loop --agent runs\hr-policy\agent.json --requirements runs\hr-policy\requirements.json --docs demos\hr-policy\source --run-id hr-policy --runs-dir runs --max-iterations 3
```

Say on camera: the loop crashes with a traceback. The defect is recorded in `docs/RESULTS.md` and is not fixed.

## C. Guard evidence (on camera, 40 seconds)

```powershell
.\.venv\Scripts\python.exe -I scripts\guard_check.py
.\.venv\Scripts\python.exe -I -m unittest tests.test_guard_defect1 -v
```

Point at the summary pairs: 6 of 12 hard negatives supported and 0 of 12 supported topics rejected at the committed threshold. 4 of 12 and 11 of 12 at the calibrated threshold. Say that the calibration corpus is four one-line files and the threshold is not valid for real documents.

## D. Final record (on camera, 20 seconds)

```powershell
Get-Content docs\RESULTS.md
git --no-pager log --oneline -6
git status --short
```

Read on camera: the defect list, the open requirements, and the commits. The untracked `runs/hr-policy/report.md` and `runs/hr-policy-recheck/` stay out of the repo.

---

## Not shown in this video (say so)

- The unseen-brief unattended run (Stage 11) has not been done.
- Judge agreement has not been measured. Hand labels are not available.
- The guard threshold is uncalibrated on real documents.
- The pipeline does not stop on an unsupported must-answer topic.
- The loop crashes on a missing `agent.json`.
- The holdout is 0.50 on a small set.
