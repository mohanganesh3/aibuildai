# Data-agent task: fixed-algorithm training-row transform

The algorithm is frozen and identified by a supplied SHA-256. Propose one deterministic data-side
state for short-text classification as `datamaster_loader_plugin.py`.

The module must define `transform_training_rows(rows, rng)`. `rows` is a list of dictionaries with
exactly these string fields: `original_id`, `text`, `label`, `source`, `parent_ids`. It contains only
one fold's training rows. Return a non-empty list with the same exact fields.

Allowed behavior:

- normalize Unicode/whitespace and remove exact same-label duplicates;
- filter only clearly malformed/extreme-length training rows;
- add deterministic same-label concatenations or minority duplicates using the supplied `rng`;
- preserve an original row's ID, label, `source="original"`, and self-parent;
- mark a new row `source="synthetic"`, give it a unique deterministic ID, and list only training IDs
  of the same label in `parent_ids` separated by `|`.

Forbidden behavior:

- importing/constructing/fitting/tuning any model or vectorizer;
- file, network, subprocess, environment, validation, test, or external-data access;
- relabeling an original, unknown parents, random state outside `rng`, or output over 3× input size.

Use only standard `collections`, `math`, `re`, `typing`, `unicodedata`, and NumPy imports. Do not
include prose or markdown in the Python file. A separate `loader_plan.json` may explain the operation,
expected benefit, failure modes, and row-count multiplier. The adapter executes the plugin twice under
the same seed and rejects any byte-level row-manifest difference or algorithm drift.
