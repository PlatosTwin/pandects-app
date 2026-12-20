SHELL := /bin/bash

# caffeinate keeps a Mac awake during long runs. It exists only on macOS, so
# other systems run the same commands without it.
CAFFEINATE := $(shell command -v caffeinate >/dev/null 2>&1 && echo caffeinate -i)

BACKEND_PYTHON := backend/venv/bin/python
# Relative to etl/.
ETL_VENV := .venv
# Pinned in three places: here, backend-quality.yml and etl-quality.yml.
# Change all three together.
RUFF := uv tool run ruff@0.17.7

.PHONY: help backend-test backend-test-one backend-typecheck api-check regen-api dev-backend-safe \
	frontend-test frontend-typecheck frontend-lint dev-frontend docs-build \
	etl-typecheck etl-test etl-lint backend-lint env-docs-check changelog-render ci-local

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make backend-test         Run backend unit tests in public-safe mode' \
		'  make backend-test-one T=backend.tests.test_x[.Class.test_name]  Run one backend test module or test' \
		'  make backend-typecheck    Run backend basedpyright checks' \
		'  make api-check            Check the committed OpenAPI specs and frontend API types are current' \
		'  make regen-api            Regenerate the OpenAPI specs, frontend API types and docs API pages' \
		'  make dev-backend-safe     Run the Flask backend with main DB reflection disabled' \
		'  make frontend-test        Run frontend tests' \
		'  make frontend-typecheck   Run frontend TypeScript checks' \
		'  make frontend-lint        Run frontend ESLint' \
		'  make dev-frontend         Start the frontend dev server' \
		'  make docs-build           Build the docs site (run yarn install --frozen-lockfile in docs/ first)' \
		'  make etl-typecheck        Run ETL basedpyright checks' \
		'  make etl-test             Run ETL unit tests' \
		'  make etl-lint             Run ruff on etl/' \
		'  make backend-lint         Run ruff on backend/ and bulk/' \
		'  make env-docs-check       Check ENVIRONMENT.md against the code' \
		'  make changelog-render     Render the changelog and fail if the rendered files change' \
		'  make ci-local             Run the main CI checks above, in CI order'

backend-test:
	$(CAFFEINATE) env SKIP_MAIN_DB_REFLECTION=1 $(BACKEND_PYTHON) -m unittest discover -s backend/tests -t . -v

# The dotted name imports the backend.tests package first, so the test env
# guard (backend/tests/support/env.py) loads before backend.app.
backend-test-one:
	@test -n "$(T)" || { echo 'Usage: make backend-test-one T=backend.tests.test_x[.Class.test_name]'; exit 2; }
	@case "$(T)" in backend.tests.*) ;; *) echo 'T must start with backend.tests.'; exit 2;; esac
	$(CAFFEINATE) env SKIP_MAIN_DB_REFLECTION=1 $(BACKEND_PYTHON) -m unittest -v $(T)

# CI reads the JSON report instead; both fail on errors and pass on warnings.
backend-typecheck:
	$(CAFFEINATE) $(BACKEND_PYTHON) -m basedpyright -p backend/pyrightconfig.json

api-check:
	$(CAFFEINATE) env SKIP_MAIN_DB_REFLECTION=1 $(BACKEND_PYTHON) -m backend.scripts.export_openapi --check
	cd frontend && $(CAFFEINATE) npm run check:api

# Writes what api-check checks, plus the docs API pages. Needs npm ci in
# frontend/ and yarn install in docs/ first.
regen-api:
	$(CAFFEINATE) ./update.sh

dev-backend-safe:
	$(CAFFEINATE) env SKIP_MAIN_DB_REFLECTION=1 FLASK_APP=backend.app backend/venv/bin/flask run --port 5113

frontend-test:
	cd frontend && $(CAFFEINATE) npm test

frontend-typecheck:
	cd frontend && $(CAFFEINATE) npm run typecheck

frontend-lint:
	cd frontend && $(CAFFEINATE) npm run lint

dev-frontend:
	cd frontend && $(CAFFEINATE) npm run dev

docs-build:
	cd docs && $(CAFFEINATE) yarn build

etl-typecheck:
	cd etl && $(CAFFEINATE) $(ETL_VENV)/bin/basedpyright -p .

# Some tests read files by paths relative to etl/.
etl-test:
	cd etl && $(CAFFEINATE) $(ETL_VENV)/bin/python -m unittest discover -s tests

etl-lint:
	$(CAFFEINATE) $(RUFF) check etl

backend-lint:
	$(CAFFEINATE) $(RUFF) check backend bulk

env-docs-check:
	python3 scripts/check_env_docs.py

changelog-render:
	$(CAFFEINATE) $(BACKEND_PYTHON) bulk/changelog/render_changelog.py render
	git diff --exit-code bulk/changelog/CHANGELOG.md docs/docs/guides/changelog.md

ci-local: env-docs-check backend-typecheck api-check backend-test frontend-lint frontend-typecheck frontend-test \
	etl-lint backend-lint etl-typecheck etl-test changelog-render docs-build
