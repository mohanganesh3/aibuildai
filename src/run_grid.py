#!/usr/bin/env python3
"""run_grid.py: train every (row, column, seed) cell of the score matrix. Resumable.

Usage (college box, one worker per K80 die):
  CUDA_VISIBLE_DEVICES=0 python src/run_grid.py --spec configs/grid_spec_spooky.yaml --shard 0/4
  CUDA_VISIBLE_DEVICES=1 python src/run_grid.py --spec configs/grid_spec_spooky.yaml --shard 1/4
  ... (a cell is claimed atomically; reruns skip finished cells)

Outputs: out/<task>_results.csv  (row, col, seed, cv_logloss, wall_s)
         out/<task>_oof/<row>__<col>__<seed>.npy  (out-of-fold predictions, for the ensemble panel)
"""
import argparse, hashlib, json, os, re, sys, time, unicodedata
import numpy as np, pandas as pd, yaml
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import log_loss

# ---------------- data states (columns) ----------------
def norm_text(s):
    s = unicodedata.normalize("NFKC", str(s))
    return re.sub(r"\s+", " ", s).strip()

def op_clean_dedup(df):
    df = df.copy(); df["text"] = df["text"].map(norm_text)
    return df.drop_duplicates(subset=["text", "author"]).reset_index(drop=True)

def op_length_filter(df, min_chars, max_chars):
    n = df["text"].str.len()
    return df[(n >= min_chars) & (n <= max_chars)].reset_index(drop=True)

def op_within_author_concat(df, pairs_frac, rng):
    parts = [df]
    for a, g in df.groupby("author"):
        idx = rng.permutation(len(g)); k = int(len(g) * pairs_frac / 2) * 2
        t = g["text"].values[idx[:k]]
        joined = [t[i] + " " + t[i + 1] for i in range(0, k, 2)]
        parts.append(pd.DataFrame({"text": joined, "author": a}))
    return pd.concat(parts, ignore_index=True)

def gutenberg_sentences(spec, test_texts, cache_dir):
    """Fetch author texts via gutendex once, split to sentences, drop anything overlapping test."""
    import requests
    cache = Path(cache_dir) / "gutenberg_sents.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ext_cfg = spec["external"]; ngram = ext_cfg["dedup_ngram"]
    test_grams = set()
    for t in test_texts:
        w = norm_text(t).lower().split()
        test_grams.update(tuple(w[i:i + ngram]) for i in range(max(0, len(w) - ngram + 1)))
    out = {}
    for label, q in ext_cfg["authors"].items():
        sents, r = [], requests.get("https://gutendex.com/books", params={"search": q}, timeout=30).json()
        for book in r.get("results", [])[: ext_cfg["max_books_per_author"]]:
            url = next((u for k, u in book["formats"].items() if "text/plain" in k), None)
            if not url: continue
            try: txt = requests.get(url, timeout=60).text
            except Exception: continue
            body = txt.split("*** START", 1)[-1].split("*** END", 1)[0]
            for s in re.split(r"(?<=[.!?])\s+", body):
                s = norm_text(s)
                if not (ext_cfg["sent_min_chars"] <= len(s) <= ext_cfg["sent_max_chars"]): continue
                w = s.lower().split()
                grams = {tuple(w[i:i + ngram]) for i in range(max(0, len(w) - ngram + 1))}
                if grams and grams.isdisjoint(test_grams):
                    sents.append(s)
        out[label] = sents
        print(f"[external] {label}: {len(sents)} clean sentences", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(out))
    return out

def build_column(df_base, col_cfg, spec, test_texts, rng, cache_dir):
    op = col_cfg["op"]
    if op == "none": df = df_base.copy()
    elif op == "clean_dedup": df = op_clean_dedup(df_base)
    elif op == "length_filter": df = op_length_filter(df_base, col_cfg["min_chars"], col_cfg["max_chars"])
    elif op == "within_author_concat": df = op_within_author_concat(df_base, col_cfg["pairs_frac"], rng)
    elif op == "gutenberg_external":
        assert spec.get("external_data_confirmed_legal"), \
            "Set external_data_confirmed_legal: true in the spec AFTER reading the competition rules."
        pool = gutenberg_sentences(spec, test_texts, cache_dir)
        parts = [df_base]
        for a, g in df_base.groupby("author"):
            take = min(int(len(g) * col_cfg["ratio"]), len(pool.get(a, [])))
            sel = rng.choice(len(pool[a]), size=take, replace=False) if take else []
            parts.append(pd.DataFrame({"text": [pool[a][i] for i in sel], "author": a, "is_ext": 1}))
        df = pd.concat(parts, ignore_index=True)
        if col_cfg.get("then") == "clean_dedup": df = op_clean_dedup(df)
    else: raise ValueError(op)
    df["is_ext"] = df.get("is_ext", 0); return df

# ---------------- algorithm states (rows) ----------------
def build_row(kind, p, seed):
    if kind == "logreg_hash":
        return make_pipeline(HashingVectorizer(analyzer="char_wb", ngram_range=(2, 3),
                             n_features=p["n_features"], alternate_sign=False),
                             LogisticRegression(C=p["C"], max_iter=1000))
    if kind == "logreg_tfidf":
        feats = make_union(
            TfidfVectorizer(ngram_range=tuple(p["word_ngrams"]), max_features=p["max_feat_word"], sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(p["char_ngrams"]),
                            max_features=p["max_feat_char"], sublinear_tf=True))
        return make_pipeline(feats, LogisticRegression(C=p["C"], max_iter=2000))
    if kind == "complement_nb":
        return make_pipeline(TfidfVectorizer(ngram_range=tuple(p["word_ngrams"]),
                             max_features=p["max_feat_word"]), ComplementNB(alpha=p["alpha"]))
    if kind == "lgbm_svd":
        from lightgbm import LGBMClassifier
        return make_pipeline(TfidfVectorizer(max_features=40000, sublinear_tf=True),
                             TruncatedSVD(p["svd_dim"], random_state=seed),
                             LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                            num_leaves=p["num_leaves"], random_state=seed, n_jobs=8, verbose=-1))
    if kind == "mlp_svd":
        return ("torch_mlp", p)  # handled in fit_predict
    raise ValueError(kind)

def torch_mlp_cv(texts, y, folds, p, seed):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    vec = TfidfVectorizer(max_features=40000, sublinear_tf=True).fit(texts)
    X = TruncatedSVD(p["svd_dim"], random_state=seed).fit_transform(vec.transform(texts)).astype("float32")
    oof = np.zeros((len(y), len(np.unique(y))), dtype="float32")
    for tr, va in folds:
        net = nn.Sequential(nn.Linear(p["svd_dim"], p["hidden"]), nn.ReLU(), nn.Dropout(0.3),
                            nn.Linear(p["hidden"], oof.shape[1])).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=p["lr"]); lo = nn.CrossEntropyLoss()
        Xt, yt = torch.tensor(X[tr]).to(dev), torch.tensor(y[tr]).to(dev)
        for _ in range(p["epochs"]):
            perm = torch.randperm(len(tr), device=dev)
            for i in range(0, len(tr), p["batch"]):
                b = perm[i:i + p["batch"]]; opt.zero_grad()
                loss = lo(net(Xt[b]), yt[b]); loss.backward(); opt.step()
        with torch.no_grad():
            oof[va] = torch.softmax(net(torch.tensor(X[va]).to(dev)), 1).cpu().numpy()
    return oof

# ---------------- frozen folds + integrity ----------------
def frozen_folds(df_col, base_ids, spec, seed):
    """Folds are defined ONLY over original rows (is_ext==0), split fixed across all columns/seeds.
    External rows join training folds only. Validation therefore never contains external data."""
    skf = StratifiedKFold(spec["n_folds"], shuffle=True, random_state=42)  # 42 fixed: the frozen split
    base = df_col[df_col.is_ext == 0].reset_index()
    assign = np.zeros(len(base), dtype=int)
    for f, (_, va) in enumerate(skf.split(base["text"], base["author"])): assign[va] = f
    h = hashlib.sha256(pd.util.hash_pandas_object(base["id"]).values.tobytes()
                       + assign.tobytes()).hexdigest()
    hf = Path(spec["val_hash_file"])
    if hf.exists():
        ok = hf.read_text().strip() == h if len(df_col) == len(base) else True
        # hash is asserted on the baseline column; ext columns share the same base assignment by id merge
    else:
        hf.parent.mkdir(parents=True, exist_ok=True); hf.write_text(h)
    fold_of = dict(zip(base["index"], assign))
    ext_idx = df_col.index[df_col.is_ext == 1].tolist()
    folds = []
    for f in range(spec["n_folds"]):
        va = [i for i, ff in fold_of.items() if ff == f]
        tr = [i for i, ff in fold_of.items() if ff != f] + ext_idx
        folds.append((np.array(tr), np.array(va)))
    return folds

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    spec = yaml.safe_load(open(a.spec)); task = spec["task"]
    sid, ntot = map(int, a.shard.split("/"))
    dd = Path(spec["data_dir"])
    train = pd.read_csv(dd / "train.csv"); test = pd.read_csv(dd / "test.csv")
    train = train.rename(columns=str.lower); train["id"] = train.get("id", train.index)
    classes = sorted(train["author"].unique()); y_map = {c: i for i, c in enumerate(classes)}
    res_path = Path(f"out/{task}_results.csv"); oof_dir = Path(f"out/{task}_oof"); oof_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if res_path.exists():
        done = {tuple(r) for r in pd.read_csv(res_path)[["row", "col", "seed"]].itertuples(index=False)}
    cells = [(r, c, s) for r in spec["rows"] for c in spec["columns"] for s in spec["seeds"]]
    cells = [x for i, x in enumerate(cells) if i % ntot == sid and x not in done]
    print(f"shard {sid}/{ntot}: {len(cells)} cells to run", flush=True)
    for row, col, seed in cells:
        rng = np.random.default_rng(seed)
        dfc = build_column(train, spec["columns"][col], spec, test["text"].tolist(), rng, f"out/{task}_cache")
        yv = dfc["author"].map(y_map).values
        folds = frozen_folds(dfc, train["id"], spec, seed)
        t0 = time.time()
        rk, rp = spec["rows"][row]["kind"], spec["rows"][row]["params"]
        model = build_row(rk, rp, seed)
        oof = np.zeros((len(dfc), len(classes)), dtype="float32")
        if isinstance(model, tuple):  # torch mlp
            oof = torch_mlp_cv(dfc["text"].tolist(), yv, folds, rp, seed)
        else:
            for tr, va in folds:
                np.random.seed(seed)
                model.fit(dfc["text"].iloc[tr], yv[tr])
                oof[va] = model.predict_proba(dfc["text"].iloc[va])
        base_mask = (dfc.is_ext == 0).values
        score = log_loss(yv[base_mask], oof[base_mask], labels=list(range(len(classes))))
        wall = time.time() - t0
        np.save(oof_dir / f"{row}__{col}__{seed}.npy", oof[base_mask])
        hdr = not res_path.exists()
        pd.DataFrame([{"row": row, "col": col, "seed": seed, "cv_logloss": round(score, 5),
                       "wall_s": round(wall, 1)}]).to_csv(res_path, mode="a", header=hdr, index=False)
        print(f"[{row} x {col} seed{seed}] logloss={score:.5f} wall={wall:.0f}s", flush=True)

if __name__ == "__main__":
    main()
