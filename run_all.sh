#!/usr/bin/env bash
# One command to do everything (in GitHub Codespaces):   bash run_all.sh
# 1) install libraries, 2) build the sandbox image, 3) run the tests,
# 4) evaluate the agent on all 12 datasets with the real LLM.
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "First create the .env file with your key:  cp .env.example .env   (then paste the key)"
  exit 1
fi

echo "== 1/4 Installing libraries =="
pip install -q -r requirements.txt

echo "== 2/4 Building the Docker sandbox image =="
# Download the pinned libraries here first (for Python 3.12 on Linux), then build
# the image from those files offline. The build itself needs no internet.
pip download -q -r sandbox/requirements.txt -d sandbox/wheels \
    --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp
docker build --progress=plain -t autoanalyst-sandbox:latest sandbox/

echo "== 3/4 Running the tests =="
python -m pytest -q

echo "== 4/4 Evaluating the agent on all datasets (about 20-40 minutes) =="
python -m eval.run_eval "$@"

echo
echo "Done. Results: results/*/summary.md   Web app: streamlit run app.py"
