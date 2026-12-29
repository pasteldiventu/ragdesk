.PHONY: up down logs test test-db lint format demo sample

up:            ## Build and start everything (first run downloads the models)
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api worker

test:          ## Unit tests only, no database needed
	pytest

test-db:       ## All tests, using the db container
	docker compose up -d db
	TEST_DATABASE_URL=postgresql+psycopg://ragdesk:ragdesk@localhost:5432/ragdesk_test pytest

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

sample:        ## Index the small sample document
	curl -s -X POST http://localhost:8000/documents/upload -F file=@data/sample/ragdesk.md

demo:          ## Index the FastAPI documentation (first 60 pages)
	docker compose exec api python scripts/load_fastapi_docs.py --limit 60
