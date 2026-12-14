#!/usr/bin/env bash
# Fail when a Fly app has a Machine outside the primary_region in its fly.toml.
#
# Usage: scripts/fly-check-regions.sh <path/to/fly.toml>
#
# Every Pandects app runs in one region. `flyctl deploy` updates each existing
# Machine in place, wherever it runs, so a Machine added by hand in another
# region (as two sjc frontend Machines were in Sep and Oct 2026) stays on every
# later deploy. The deploy workflows run this check first so such a Machine
# stops the deploy instead of living on unnoticed.
set -euo pipefail

config="${1:?usage: $0 <path/to/fly.toml>}"

read_key() {
  sed -nE "s/^$1[[:space:]]*=[[:space:]]*['\"]([^'\"]+)['\"].*/\1/p" "$config" | head -1
}

app="$(read_key app)"
region="$(read_key primary_region)"
if [[ -z "$app" || -z "$region" ]]; then
  echo "error: $config needs both app and primary_region" >&2
  exit 1
fi

machines="$(flyctl machines list --app "$app" --json)"
stray="$(jq -r --arg r "$region" \
  '.[] | select(.region != $r) | "\(.id) \(.region) \(.state)"' <<<"$machines")"

if [[ -n "$stray" ]]; then
  echo "error: $app has Machines outside primary_region $region:" >&2
  echo "$stray" | sed 's/^/  /' >&2
  echo "Destroy them (flyctl machine destroy <id> --app $app --force)," >&2
  echo "or change primary_region in $config if the app should move." >&2
  exit 1
fi

count="$(jq length <<<"$machines")"
echo "$app: all $count Machines are in $region"
