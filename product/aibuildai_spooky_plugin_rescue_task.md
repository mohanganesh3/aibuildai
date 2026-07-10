# AIBuildAI artifact rescue: one confined CPU text classifier

This is a tightly bounded artifact-only rescue after the primary product run failed. Start by writing
the deliverable; do not perform environment setup.

Hard operational rules:

- Do not install, download, upgrade, or configure any package.
- Do not run `pip`, `apt`, `conda`, `venv`, `virtualenv`, `curl`, or `wget`.
- Do not modify shell profiles, environment files, source data, or anything outside the run output.
- The filesystem enforces these boundaries. Do not try to bypass them.
- For a tiny import/fit check, use exactly
  `/home/mohanganesh/aibuildai/pilot/.venv/bin/python`.
- Do not inspect or use `test.csv`. Do not run broad model searches or cross-validation.
- Spend the limited turns on a valid artifact, not package or hardware discovery.

Your required deliverable is exactly `aibuildai_candidate.py` in the run output directory. It must:

- define `build_model(seed, threads)` and return a fresh scikit-learn-compatible estimator exposing
  `fit(texts, integer_labels)` and `predict_proba(texts)`;
- use only Python standard math/collections, NumPy, SciPy, scikit-learn, or LightGBM imports;
- be CPU-only, honor `seed` and `threads` where supported, and perform no work at module import time;
- contain no data loading, filesystem/network/subprocess access, test-data assumptions, fitting at
  import time, hard-coded predictions, or external-data retrieval;
- keep all preprocessing inside the returned estimator so every fold fits it from training text only;
- return probability columns in estimator `classes_` order.

Use a robust sparse word+character TF-IDF design with a deterministic linear classifier. Prefer a
simple valid implementation over tuning. You may inspect only a few training rows if essential, but
the task specification already contains enough information to implement the artifact directly.

After writing the candidate, use the specified project Python for one tiny training-only deterministic
fit/probability check. Also write `candidate_notes.md` describing the design. The evaluator will
independently AST-audit and SHA-256-pin the plugin; a contract violation rejects the artifact rather
than being silently repaired.
