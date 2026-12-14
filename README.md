# Submersion Memory (release candidate)

A local-first Python memory and retrieval core extracted from an existing conversational application. This is a standalone candidate, not the entire application or the full R6 production integration.

## Scope

- Local recall planning, phrase indexing, relevance gating and context budgets.
- Memory lifecycle, pin review, decay and explicit SQLite persistence.
- No external Python packages required by the included core modules.
- Retrieval rules contain Chinese-language heuristics; multilingual effectiveness is not yet established.

## Quick start

Python 3.10 or newer is expected; only the available local Python version has been exercised. From this directory:

    python -m unittest discover -s tests -v

See the synthetic examples in tests/test_smoke.py and tests/test_boundaries.py. Seven tests passed on local Windows Python 3.14. The recall example uses a Chinese query; English query retrieval was not demonstrated. No API key, network service, or production database is required for these tests.

## Runnable example

From the repository root, run: python -m examples.recall_demo. The example uses synthetic Chinese text, requires no network, and prints the recalled context. The project is not an embedding-based search service in this standalone form.

## Release status

Initial public preview; not a production-ready release. Production adapters, provider integrations, real conversation data and original Git history are intentionally omitted. Semantic-provider integration and the complete R6 regression suite are outside this candidate. Licensing, source ownership, deeper privacy review and packaging remain pending. No adoption or usage claims are made.

## License

MIT (see LICENSE). Publication remains subject to verification of rights to the extracted source.
