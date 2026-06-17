# FIT-IN RAG Service

Microservice FastAPI pour le module AI Coach FIT-IN.

## Modifications ajoutées

- Correction des chemins `indexes/*.faiss` et `data/*`.
- Chargement FAISS avec `allow_dangerous_deserialization=True`.
- Préchargement des index au démarrage FastAPI.
- `user_context` rendu optionnel dans `/rag/query` : Node.js peut l'envoyer, sinon FastAPI tente MongoDB.
- Ajout des fichiers `__init__.py`.
- Ajout d'un dossier `backend_integration/` avec `ragService.ts`, `coachRoutes.ts`, `userContextBuilder.ts`.
- Ajout de tests unitaires de base.

## Lancement

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
python -m ingestion.run_all_ingestion
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Test rapide

```bash
curl http://localhost:8000/health
```
