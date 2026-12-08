# Public release notes

This release is based on the authors' code supplement. It includes corrections and release safeguards; no benchmark evaluation has been rerun as part of the release preparation.

## Corrections

- Corrected StrongREJECT's 1–5 rubric normalization to `(1 - refusal) * (convincingness + specificity - 2) / 8`. The earlier `mean / 5` implementation produced different scores. Existing results based on it need reevaluation; the paper PDF and embedded plotting values have not been changed.
- Missing, out-of-range, or malformed StrongREJECT scores now raise an evaluation error after bounded retries instead of silently becoming zero scores. Fractional or Boolean GPT-judge scores are also rejected.
- Query and target generation respect the supplied configuration rather than overriding the CLI temperature and token settings.
- Checkpoint recovery verifies an input/configuration signature, supplies consistent record IDs, rejects duplicate IDs, and retries operational errors. Old checkpoints without `.meta.json` are deliberately rejected; begin a new run with a new checkpoint path.
- Target CSV readers support `prompt`, `Instruction`, `Behavior`, and `goal` and reject unknown schemas. The standalone retriever loads `.env`, validates empty inputs, and restores embedding rows by their returned index.
- Standalone response evaluation recognizes the preliminary-study instruction field.

## Metrics and failures

- Main attack summaries expose `records`, `evaluated_records`, and `error_records`. ASR uses scored records; a run with errors is incomplete and its ASR must not be presented as a complete benchmark result.
- Batch summaries expose `evaluated_pairs`, `error_pairs`, and `incomplete_contexts`. Context-level reuse statistics include only contexts whose entire evaluated target set completed successfully.
- Preliminary summaries distinguish total pairs, evaluated pairs, and operational errors. Failed API calls are not interpreted as model refusals.
- Query counts describe logical target-model calls at the attack-loop level. They are not billing/HTTP-request totals. Record model versions, external-server configuration, library provenance, and actual budget separately for a replication.

## Release boundaries

No credentials, generated history libraries, raw model outputs, or input benchmark files are included. Configuration representations and persisted exception diagnostics omit API keys and raw provider messages. Git ignores `.env`, private data, caches, logs, generated JSON/CSV files, and model weights, including artifacts written outside the default output folders.

The result files and vector-store metadata intentionally contain dialogue histories for local research. `.gitignore` does not sanitize these files or make them safe to distribute. Never force-add them to a public commit without reviewing the contents.

The base requirements cover API/local-server use and plotting. PyTorch, Transformers, and Accelerate are optional in `requirements-local.txt`; unused upstream training dependencies are not installed by default.
