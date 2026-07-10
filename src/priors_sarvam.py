#!/usr/bin/env python3
"""priors_sarvam.py: elicit one {gain, cost} prior per (row, column) edge from Sarvam-M, cached.

  export SARVAM_API_KEY=...            # from dashboard.sarvam.ai
  python src/priors_sarvam.py --spec configs/grid_spec_spooky.yaml

Endpoint/model are env-configurable in case the API surface differs from the default:
  SARVAM_BASE_URL (default https://api.sarvam.ai/v1)   SARVAM_MODEL (default sarvam-m)
Auth is sent BOTH as Bearer and as api-subscription-key; Sarvam accepts one of them.
Total calls for a 5x7 grid: 35. Priors land in out/<task>_priors.json.
"""
import argparse, json, os, re, time
import requests, yaml
from pathlib import Path

SYS = ("You are an ML engineering expert. Given an algorithm description and a data operation, "
       "predict the effect on 5-fold CV multiclass logloss for the Kaggle spooky-author task "
       "(19.6k short sentences by Poe, Lovecraft, Mary Shelley). Reply ONLY with JSON: "
       '{"expected_gain_pct": <float, % logloss reduction vs baseline column, negative if harmful>, '
       '"expected_cost_s": <float, relative training seconds>, "rationale": "<one sentence>"}')

def call(prompt):
    url = os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai/v1") + "/chat/completions"
    key = os.environ["SARVAM_API_KEY"]
    hdr = {"Authorization": f"Bearer {key}", "api-subscription-key": key, "Content-Type": "application/json"}
    body = {"model": os.environ.get("SARVAM_MODEL", "sarvam-m"),
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
            "temperature": 0.2, "max_tokens": 300}
    for attempt in range(4):
        r = requests.post(url, headers=hdr, json=body, timeout=60)
        if r.status_code == 200:
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                try: return json.loads(m.group(0))
                except json.JSONDecodeError: pass
        time.sleep(3 * (attempt + 1))
    return {"expected_gain_pct": 0.0, "expected_cost_s": 60.0, "rationale": "elicitation failed; neutral prior"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); a = ap.parse_args()
    spec = yaml.safe_load(open(a.spec)); task = spec["task"]
    out = Path(f"out/{task}_priors.json")
    priors = json.loads(out.read_text()) if out.exists() else {}
    for rname, r in spec["rows"].items():
        for cname, c in spec["columns"].items():
            k = f"{rname}__{cname}"
            if k in priors: continue
            priors[k] = call(f"Algorithm: {rname} = {json.dumps(r)}\nData operation: {cname} = {json.dumps(c)}\n"
                             f"Baseline column is D0_baseline. Predict for THIS algorithm on THIS data state.")
            print(k, "->", priors[k]); out.write_text(json.dumps(priors, indent=1))
    print(f"{len(priors)} priors cached at {out}")

if __name__ == "__main__":
    main()
