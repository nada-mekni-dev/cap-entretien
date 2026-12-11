# Cap Entretien — Coach d'entretien virtuel (PDS-028)

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## LLM
- **Local (Ollama)** : installer Ollama, puis `ollama pull llama3.1:8b`
- **API** : dans `.env`, mettre `LLM_PROVIDER=openai` + clé + `OPENAI_BASE_URL` (Groq, OpenAI, Gemini compatible)

## Lancer
```bash
uvicorn backend.main:app --reload
```
Ouvrir http://localhost:8000 (la dictée vocale demande `localhost` ou HTTPS).

## Structure
- `backend/main.py` : API FastAPI, chaînes LangChain, grille d'évaluation, Whisper
- `frontend/index.html` : interface (préparation → entretien → bilan, export PDF)

## Pistes d'amélioration
SQLite (historique), suivi de progression, tests de cohérence des scores, few-shot dans `P_EVAL`.

## Qualité, CI/CD et Docker
```bash
pip install -r requirements-dev.txt
ruff check .          # lint
python -m pytest -q   # tests (le LLM est simulé : aucun modèle requis)
docker compose up --build   # exécution en conteneur
```
- `.github/workflows/ci.yml` : lint + tests (Python 3.10/3.11) → build/push de l'image sur GHCR → déploiement Render optionnel (secret `RENDER_DEPLOY_HOOK`).
- `bitbucket-pipelines.yml` : équivalent pour Bitbucket.
- Dictée vocale : `pip install -r requirements-voice.txt`.
