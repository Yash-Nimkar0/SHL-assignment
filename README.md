# SHL Assessment Recommender

A stateless FastAPI service that helps a recruiter go from a rough need to a shortlist of SHL assessments. See [APPROACH.md](APPROACH.md) for the design and [CONTRACT.md](CONTRACT.md) for the required behaviour.

## Run

```bash
cp .env.example .env   # then add your key and base URL
docker build -t shl-recommender .
docker run --env-file .env -p 8000:8000 shl-recommender
```

Without Docker (Python 3.13):

```bash
pip install -r requirements.txt pytest
set -a; source .env; set +a
uvicorn app.main:app --port $PORT
```

## Check

```bash
python -m pytest -q                      # no network, no cost
./scripts/validate_submission.sh         # needs Docker, no cost
set -a; source .env; set +a
python -m scripts.evaluate               # real model calls against localhost:8000
```

## Layout

| Path | Purpose |
|---|---|
| `app/main.py` | Routes |
| `app/agent.py` | Conversation rules enforced by code |
| `app/prompt.py` | System prompt |
| `app/llm.py` | The model call and its time limit |
| `app/catalog.py` | Catalog loading and name/URL lookup |
| `app/search.py` | Keyword fallback when the model is down |
| `scripts/evaluate.py` | Recall@5, simulated user and probes |
