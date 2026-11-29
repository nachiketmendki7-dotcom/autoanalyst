"""A fake, local "LLM" that speaks the OpenAI chat API. FOR TESTS ONLY.

It lets us test the whole agent (real HTTP calls, real Docker sandbox,
real validation) without an API key and without spending quota. It reads
the target column and problem type out of the prompt and replies with a
scripted answer depending on the scenario:

  good          correct script on the first try
  buggy_first   first script has a bug (KeyError); the fix is correct
  timeout_first first script runs forever; the fix is correct
  network_first first script tries to download data; the fix is correct
  always_bad    every script is broken (tests the retry limit)
  rate_limit    first HTTP request gets "429 Too Many Requests"

Its scores are meaningless as results: the "model" is a fixed template.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GOOD_SCRIPT = '''import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET, TASK = "{target}", "{task}"
train = pd.read_csv("/data/train.csv")
test = pd.read_csv("/data/test.csv")
X, y = train.drop(columns=[TARGET]), train[TARGET]
for df in (X, test):
    for c in df.select_dtypes("bool").columns:
        df[c] = df[c].astype(int)
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", max_categories=20,
                                           sparse_output=False))]), cat)])
model = HistGradientBoostingClassifier(random_state=42) if TASK == "classification" \\
    else HistGradientBoostingRegressor(random_state=42)
pipe = Pipeline([("prep", prep), ("model", model)])
scoring = "f1_macro" if TASK == "classification" else "r2"
cv = cross_val_score(pipe, X, y, cv=5, scoring=scoring, n_jobs=1).mean()
print(f"CV_SCORE: {{cv:.4f}}")
pipe.fit(X, y)
pd.DataFrame({{"prediction": pipe.predict(test)}}).to_csv("/output/predictions.csv", index=False)
json.dump({{"model": "HistGradientBoosting", "cv_score": float(cv), "top_features": [],
           "notes": ["template script"]}}, open("/output/insights.json", "w"))
'''

BUGGY_SCRIPT = '''import pandas as pd
train = pd.read_csv("/data/train.csv")
X = train.drop(columns=["{target}", "customer_id"])  # bug: no such column
'''
TIMEOUT_SCRIPT = "import time\nwhile True:\n    time.sleep(1)\n"
NETWORK_SCRIPT = ('import urllib.request\n'
                  'urllib.request.urlopen("https://example.com/extra_data.csv", timeout=5)\n')
REPORT = ("## Data overview\nTest report.\n## Approach\nTemplate.\n## Performance\nSee CV.\n"
          "## Key drivers\nn/a\n## Caveats and next steps\nThis is a fake model.")


class FakeLLM:
    def __init__(self, scenario="good", port=0):
        self.scenario = scenario
        self.requests = 0
        handler = self._make_handler()
        self.server = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.server.shutdown()

    def reply_for(self, messages):
        last = messages[-1]["content"]
        if "findings report" in messages[0]["content"] or "findings report" in last:
            return REPORT
        task_text = next(m["content"] for m in messages if "target column" in m["content"])
        target = re.search(r'target column "([^"]+)"', task_text).group(1)
        task = re.search(r"Problem type: (\w+)", task_text).group(1)
        good = GOOD_SCRIPT.format(target=target, task=task)
        is_fix = "did not work" in last
        bad = {"buggy_first": BUGGY_SCRIPT.format(target=target), "timeout_first": TIMEOUT_SCRIPT,
               "network_first": NETWORK_SCRIPT, "always_bad": BUGGY_SCRIPT.format(target=target)}
        if self.scenario == "always_bad":
            return f"```python\n{bad['always_bad']}```"
        if self.scenario in bad and not is_fix:
            return f"```python\n{bad[self.scenario]}```"
        return f"Here is the script.\n```python\n{good}```"

    def _make_handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                fake.requests += 1
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if fake.scenario == "rate_limit" and fake.requests == 1:
                    return self._send(429, {"error": {"message": "Too many requests", "code": 429}})
                text = fake.reply_for(body["messages"])
                prompt_chars = sum(len(m["content"]) for m in body["messages"])
                usage = {"prompt_tokens": prompt_chars // 4, "completion_tokens": len(text) // 4,
                         "total_tokens": prompt_chars // 4 + len(text) // 4}
                self._send(200, {"id": "fake", "object": "chat.completion", "created": 0,
                                 "model": body["model"],
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": text}}],
                                 "usage": usage})

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler


if __name__ == "__main__":  # python -m tests.fake_llm_server good 8765
    import sys
    s = FakeLLM(sys.argv[1] if len(sys.argv) > 1 else "good",
                int(sys.argv[2]) if len(sys.argv) > 2 else 8765)
    print(f"Fake LLM ({s.scenario}) on {s.base_url}")
    s.server.serve_forever()
