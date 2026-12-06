#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test -s deploy/azure/.env || { echo 'Private deploy/azure/.env is missing.' >&2; exit 1; }
chmod 600 deploy/azure/.env
compose=(docker compose --env-file deploy/azure/.env -f deploy/azure/compose.yml)
if [ -s deploy/azure/.issue.env ]; then
  chmod 600 deploy/azure/.issue.env
  compose+=(-f deploy/azure/compose.llm.yml)
fi
"${compose[@]}" config --quiet
"${compose[@]}" up --build -d --wait --wait-timeout 300
"${compose[@]}" ps
