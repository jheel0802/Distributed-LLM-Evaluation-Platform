.PHONY: dev test lint up down
dev:
	uvicorn app.api:app --reload
test:
	pytest -q
lint:
	ruff check .
up:
	docker compose up --build
down:
	docker compose down
