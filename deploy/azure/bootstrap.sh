#!/usr/bin/env bash
set -euo pipefail
# Run once on the new Ubuntu demo VM. Uses the distribution's package registry.
if [ "$(id -u)" -ne 0 ]; then
  echo 'Run with sudo on the demo VM.' >&2
  exit 1
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y docker.io docker-compose-v2
systemctl enable --now docker
