#!/usr/bin/env bash
# Names the set of agreement pages that this checkout needs: the data release,
# and the code that writes the pages. The agreement-pages and deploy-frontend
# workflows compare it.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
release=$(jq -r '.[0].sha256' frontend/scripts/published-dumps.json)
code=$(cat backend/services/agreements/*.py backend/services/reference_labels.py \
  backend/scripts/export_agreement_pages.py | sha256sum | cut -c1-12)
echo "$release-$code"
