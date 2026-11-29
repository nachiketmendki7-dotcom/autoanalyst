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
# --network host: lets the BUILD download the libraries (running code still gets no network)
docker build --network host --progress=plain -t autoanalyst-sandbox:latest sandbox/

echo "== 3/4 Running the tests =="
python -m pytest -q

echo "== 4/4 Evaluating the agent on all datasets (about 20-40 minutes) =="
python -m eval.run_eval "$@"

echo
echo "Done. Results: results/*/summary.md   Web app: streamlit run app.py"
