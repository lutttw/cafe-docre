# Exposure lists

- `q1val_val100.json`: the 100-document random sample read by the Q1/Q2 exploration line before the
  preregistration (2026-11-26). Documents were matched to the official validation file by entity-name
  tuples; 16 fall in the batch-2 range [200,318) and 37 in the batch-3 range [318,500).
- Exemplar (few-shot prompt) documents: official validation indices 190, 202, 204.
- The removed-document index lists and the removed-vs-retained comparison are in
  `outputs/retained_representativeness.json`.
