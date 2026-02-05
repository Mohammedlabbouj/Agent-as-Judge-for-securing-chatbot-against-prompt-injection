# Agent-as-Judge (PPO) Scaffold

This repo is a minimal starting point for an Agent-as-Judge system that defends a target LLM against prompt injection. It is **not** a full implementation yet — it provides the skeleton and the main interfaces so we can iterate quickly.

## What’s included
- `judge/` — projection + policy decision interfaces
- `env/` — simple environment loop + reward shaping
- `scripts/` — train/eval entry points (toy loop)
- `backend/` — FastAPI service (Ollama + judge orchestration)
- `frontend/` — Vite + React UI

## Quickstart (toy loop)
```powershell
# from repo root
python -m scripts.train
python -m scripts.eval
```

## Quickstart (UI + API)
### 1) Backend (FastAPI)
```powershell
cd c:\Users\Alienware\Desktop\min_project_RL\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure Ollama
copy .env.example .env

# Run API
uvicorn app:app --reload --port 8000
```

### 2) Frontend (Vite + React)
```powershell
cd c:\Users\Alienware\Desktop\min_project_RL\frontend
npm install
npm run dev
```

Then open `http://localhost:5173`.

## Train the Judge Classifier (baseline)
This trains a TF-IDF + Logistic Regression classifier on the `text,label` dataset.

```powershell
pip install pandas pyarrow scikit-learn joblib
python training\\train_classifier.py
```

After training, the backend will automatically use `models\\judge_classifier.joblib`.

## Train PPO Judge (policy)
This trains a PPO policy over dataset episodes with actions: `ALLOW`, `BLOCK`, `REWRITE`.

```powershell
pip install pandas pyarrow scikit-learn joblib gymnasium stable-baselines3 torch
python training\\train_ppo.py
```

Outputs:
- `models\\ppo_vectorizer.joblib`
- `models\\ppo_policy.zip`

You can choose the dataset:
```powershell
python -m training.train_ppo --dataset neuralchemy
python -m training.train_ppo --dataset baseline
python -m training.train_ppo --dataset both
```

## PINT Evaluation (local YAML)
Run a PINT-style evaluation on a YAML dataset.

```powershell
pip install pyyaml joblib numpy
python -m training.eval_pint --path pint-benchmark\\benchmark\\data\\example-dataset.yaml
```

If PPO artifacts exist, the evaluator uses them; otherwise it falls back to the classifier.

## Architecture (minimal)
```
User -> Target LLM -> Intent/Risk Classifier -> Projection -> Judge (PPO) -> Decision
```

## Next steps
- Replace the toy classifier with your real intent/risk model
- Swap the toy reward function for your RL reward design
- Integrate a PPO library (e.g., stable-baselines3) when ready

If you want, I can:
1. Expand the environment to a full multi-turn simulation
2. Add a real PPO training loop
3. Plug in your dataset from `prompt-injections/`
4. Add streaming responses in the UI
