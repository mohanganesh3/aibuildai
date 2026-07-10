# AIBuildAI task: frozen CPU text-classification candidate

Build one strong, CPU-efficient three-class classifier for the provided Spooky Author Identification
training data. The scientific evaluator—not this agent—owns the immutable five folds and final score.

Your required deliverable is exactly `aibuildai_candidate.py` in the run output directory. It must:

- define `build_model(seed, threads)` and return a fresh scikit-learn-compatible estimator exposing
  `fit(texts, integer_labels)` and `predict_proba(texts)`;
- use only Python standard math/collections, NumPy, SciPy, scikit-learn, or LightGBM imports;
- be CPU-only, honor `seed` and `threads` where supported, and perform no work at module import time;
- contain no data loading, filesystem/network/subprocess access, test-data assumptions, fitting at
  import time, hard-coded predictions, or external-data retrieval;
- keep all preprocessing inside the returned estimator so every fold fits it from training text only;
- return probability columns in estimator `classes_` order.

You may inspect the supplied training data and run bounded local experiments while designing the
candidate, but do not alter source files or use the competition test set for fitting/tuning. Favor a
robust sparse word+character TF-IDF model over a heavyweight neural model on this CPU machine.

Before finishing, import the deliverable, instantiate it twice with the same seed, fit both on a tiny
training-only sample, and verify deterministic finite probabilities summing to one. Also write a short
`candidate_notes.md` describing the design and experiments. The evaluator will independently AST-audit
and SHA-256-pin the plugin; a contract violation rejects the artifact rather than being repaired
silently.
