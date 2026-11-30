#!/usr/bin/env bash
# Start the AutoAnalyst web app (e.g. in GitHub Codespaces):   bash run_app.sh
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "First create the .env file with your key:  cp .env.example .env   (then paste the key)"
  exit 1
fi

pip install -q -r requirements.txt

# Build the sandbox image once (offline, from pinned library files).
if ! docker image inspect autoanalyst-sandbox:latest > /dev/null 2>&1; then
  echo "Building the sandbox image (first time only, about a minute)..."
  pip download -q -r sandbox/requirements.txt -d sandbox/wheels \
      --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp
  docker build -q -t autoanalyst-sandbox:latest sandbox/
fi

# The two server flags let file uploads work through the Codespaces port forwarding.
streamlit run app.py --server.headless true \
    --server.enableXsrfProtection false --server.enableCORS false
