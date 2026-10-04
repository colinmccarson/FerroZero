#!/usr/bin/bash
set -euo pipefail

docker build -f worker.Dockerfile -t worker:latest . && docker compose up
