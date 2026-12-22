# CAFE evidence chain

This repository accompanies the paper
`Label-Free Document-Level Relation Extraction by Candidate-Aware Evidence Fusion with
Small-Model Consensus`.

Layout: preregistration/ (the written preregistration and amendments A-F, including B's same-day
revocation), rule/ (fingerprinted reference implementations of the frozen rule and the closure rules,
plus the post-hoc corrected-closure variants), scripts/ (generation, scoring and analysis code,
including the number auditor), outputs/ (per-document counts, scoring results and every derived
artifact the manuscript numbers come from), logs/ (scoring, verification and smoke logs),
exposure/ (q1val sample, exemplar documents, removed-document lists), views/ (per-model compressed
view outputs and the extractor score files; regenerate any number with scripts/ + outputs/).

The data/ directory holds the deployment predicted-entity inventories and the document-level rebuilds of SciERC and BioRED; those data files follow their source-dataset licenses (SciERC CC BY-SA, BioRED research-only; the underlying PubMed text remains subject to publisher copyright) and are NOT covered by the repository's MIT license.

Fingerprints: frozen_rule.py 4e62239597a374cb, closure_rule.py 84d8676675982c4a.

License: MIT for code, scripts, derived artifacts and logs (LICENSE); CC BY 4.0 for the
preregistration documents (preregistration/LICENSE.md).
