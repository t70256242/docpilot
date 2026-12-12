.PHONY: install up down db migrate ingest run test lint fmt eval eval-agent

install:          ## install with dev tools
	pip install -e ".[dev]"

up:               ## full stack: API + Postgres + Prometheus + Grafana
	docker compose up --build -d

down:
	docker compose down

db:               ## just Postgres/pgvector (for running the API locally)
	docker compose up -d db

migrate:
	alembic upgrade head

ingest:           ## load the sample documents
	python -m scripts.ingest data/sample_docs

run:
	uvicorn app.main:app --reload

test:             ## uses a separate docpilot_test DB (tables are dropped/recreated)
	TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/docpilot_test pytest -v

lint:
	ruff check . && ruff format --check .

fmt:
	ruff check . --fix && ruff format .

eval:
	python -m evaluation.run_eval --mode rag --judge

eval-agent:
	python -m evaluation.run_eval --mode agent --judge
