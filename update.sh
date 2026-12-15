#!/usr/bin/env bash
# Regenerate every file that comes from the backend API schemas: the two
# OpenAPI specs, the frontend API types and the docs API pages.
# Run it from anywhere, or with `make regen-api`.
set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PYTHON="$PROJECT_ROOT/backend/venv/bin/python"
FRONTEND_DIR="$PROJECT_ROOT/frontend"
DOCS_DIR="$PROJECT_ROOT/docs"
OPENAPI_FRONTEND_PATH="$FRONTEND_DIR/public/openapi.yaml"

if [[ ! -x "$BACKEND_PYTHON" ]]; then
  echo "Error: backend Python not found at $BACKEND_PYTHON. Create backend/venv first." >&2
  exit 1
fi

# ── Generate OpenAPI specs ───────────────────────────────────────────────────
# Writes frontend/public/openapi.yaml (public spec, read by docs/) and
# backend/openapi/ui-openapi.json (UI spec, read by `npm run gen:api`).
echo "🔧 Generating the OpenAPI specs..."
(cd "$PROJECT_ROOT" && "$BACKEND_PYTHON" -m backend.scripts.export_openapi)
if [[ ! -f "$OPENAPI_FRONTEND_PATH" ]]; then
  echo "Error: $OPENAPI_FRONTEND_PATH not found" >&2
  exit 1
fi

# ── Regenerate frontend API types ────────────────────────────────────────────
# Writes frontend/shared/api.gen.ts from backend/openapi/ui-openapi.json.
echo "🧩 Regenerating frontend API types in $FRONTEND_DIR..."
if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is required to regenerate the frontend API types." >&2
  exit 1
fi
(cd "$FRONTEND_DIR" && npm run gen:api)

# ── Regenerate docs API pages ────────────────────────────────────────────────
echo "📚 Regenerating docs API pages in $DOCS_DIR..."
if ! command -v yarn >/dev/null 2>&1; then
  if command -v corepack >/dev/null 2>&1; then
    echo "🧶 Enabling Corepack so yarn is available for Docusaurus..."
    corepack enable
  fi
fi

if ! command -v yarn >/dev/null 2>&1; then
  echo "Error: yarn is required to run docs generation. Install it or enable Corepack." >&2
  exit 1
fi

(cd "$DOCS_DIR" && yarn clean-api && yarn gen-api)

# ── Done ─────────────────────────────────────────────────────────────────────
echo "✅ Done! OpenAPI specs, frontend API types and docs API pages regenerated."
