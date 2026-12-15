# Running PlateReco with Docker

## Requirements
- Docker Desktop running
- A `.env` file at the project root (see `.env.example`): `GEMINI_API_KEY`, `JWT_SECRET`, `GEMINI_MODEL`, ...

## Start everything
```powershell
docker stop tlpr-postgres            # the standalone dev database uses the same data volume
docker compose up -d --build
docker compose ps
```
- Website: http://localhost:8080
- API docs (Swagger): http://localhost:8000/docs

The first start downloads the Valley embedding model (bge-m3, ~2.3 GB) into the `hf_cache` volume:
the API is ready when `docker compose logs -f api` shows `Application startup complete`.

## Useful commands
```powershell
docker compose logs -f api           # follow the API logs
docker compose down                  # stop (data is kept in the volumes)
docker compose exec api python -m src.rag.index   # rebuild the Valley index (CPU: ~10-20 min)
```

## Architecture
| Service | Image | Role |
|---|---|---|
| `db` | pgvector/pgvector:pg17 | users, feedbacks, Valley vectors |
| `api` | built from `Dockerfile` (Python 3.11, PyTorch CPU) | FastAPI: /predict, /auth, /feedback, /valley |
| `frontend` | built from `frontend/Dockerfile` (Node build → Nginx) | React site; Nginx proxies `/api/*` to the API |
