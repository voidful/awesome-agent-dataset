<div align="center">

# 🤖 awesome-agent-dataset

**A curated catalog of agent-training datasets — *plus* a working toolkit that normalizes, filters, and deduplicates them into one canonical schema.**

[![CI](https://github.com/voidful/awesome-agent-dataset/actions/workflows/ci.yml/badge.svg)](https://github.com/voidful/awesome-agent-dataset/actions/workflows/ci.yml)
[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-voidful%2Fagent--sft-orange)](https://huggingface.co/datasets/voidful/agent-sft)

*Most "agent dataset" lists stop at links. This one ships the pipeline too —*
*so you get **clean, deduplicated, schema-unified data**, not a pile of incompatible formats.*

[**📚 Full Catalog**](CATALOG.md) · [**🤗 Output Dataset**](https://huggingface.co/datasets/voidful/agent-sft) · [**🚀 Quickstart**](#-quickstart) · [**🧩 Schema**](#-canonical-schema) · [**🤝 Contributing**](CONTRIBUTING.md)

</div>

---

[Dataset catalog](CATALOG.md) · [Examples](examples) · [Package metadata](pyproject.toml) · [Tests](tests)

## Why this exists

For fine-tuning an agent model, **finding tokens is not the bottleneck** — public agent data already far exceeds what a 30B FT needs. The real bottlenecks are:

1. **Format chaos** — every dataset uses a different shape (xLAM `query/answers`, Glaive flat-text, Hermes XML tags, ToolACE Python-call DSL, OpenHands event streams, WebArena action grammars, the new HF `agent-traces` format…).
2. **Massive overlap** — the same GitHub issue appears across 5 SWE datasets; xLAM/Glaive/ToolACE get re-packaged a dozen times. Naively concatenating **severely overestimates** your real data volume.
3. **Quality variance** — valid JSON ≠ a successful task; you need stratification.
4. **Coding-agent skew** — SWE/terminal data is so abundant it drowns general agent ability if unbalanced.

`agentds` solves all four: **one normalizer per format → group-level dedup → quality tiers → balanced mixture**, producing [`voidful/agent-sft`](https://huggingface.co/datasets/voidful/agent-sft) in a **standard, model-agnostic OpenAI-style schema** — train any model on it (Qwen, Llama, Gemma, GPT, …).

## ✨ Output dataset

[**🤗 voidful/agent-sft**](https://huggingface.co/datasets/voidful/agent-sft) — a model-agnostic agent/tool-use SFT dataset, produced entirely by this repo from the wired sources.

<!-- STATS:START -->
**309,322 rows** from 27 wired sources, deduplicated (incl. against a schema-compatible reference dataset).

| Tier | Rows | Share |
|---|--:|--:|
| 🛠️ function_calling | 171,910 | 56% |
| 💻 swe_terminal | 61,153 | 20% |
| 💬 general | 41,470 | 13% |
| 🌐 web | 27,830 | 9% |
| 🧵 agent_traces | 6,959 | 2% |
| **Total** | **309,322** | |

**Quality:** 147,238 high (48%) · 161,580 medium (52%) · 504 low (0.2%)
**Dedup removed 99,492 candidates (24%)** — 43,914 SWE-group (same GitHub issue across SWE datasets) · 46,725 near-dup (MinHash) · 8,853 exact, *plus* dedup against a schema-compatible reference dataset. (E.g. `ansulev/DeepSeek-v4-Pro-Agent` → **0 kept**, fully collapsed into its `TeichAI` twin.)
**`agentds audit`:** 0 CoT leakage · 0 schema corruption · 0 id collisions · 0 foreign-marker leaks.

Coding-heavy data (swe_terminal + agent_traces) is held to **~22%** so general agent ability isn't drowned. See [CATALOG.md](CATALOG.md) for per-source counts.
<!-- STATS:END -->

```python
import json
from datasets import load_dataset

ds = load_dataset("voidful/agent-sft", split="train")
hi = ds.filter(lambda r: json.loads(r["quality"])["tier"] == "high")   # high-quality SFT subset
ex = hi[0]
messages = json.loads(ex["messages"])   # OpenAI-style turns — feed to any chat template
tools    = json.loads(ex["tools"])      # function definitions
# schema-compatible with voidful/gemma4-agent-sft, so you can concatenate them
```

## Combine two local files offline

From a checkout, install `xxhash` and `PyYAML` or use the full package
below. Try these synthetic examples without a token, remote dataset,
tool execution or upload.

```sh
python -m agentds.cli local examples/local/openai.jsonl examples/local/sharegpt.jsonl --check
python -m agentds.cli local examples/local/openai.jsonl examples/local/sharegpt.jsonl examples/local/invalid.jsonl --out clean.jsonl
```

The first command checks the inputs without writing files. The second prints
`read=5 kept=2 duplicates=1 rejected=2`. It reports a duplicate in
`sharegpt.jsonl` and two rejected rows in `invalid.jsonl`, each with a
one-based line number on stderr. An existing output is never replaced.

Use UTF-8 JSON Lines with either [OpenAI messages](examples/local/openai.jsonl)
or [ShareGPT conversations](examples/local/sharegpt.jsonl) per row.
Declare functions in `tools`. Arguments may be objects or JSON-encoded
objects. The local command checks user and assistant turns, declared names,
required argument keys and unexpected keys for schemas listing properties.
It does not validate all JSON Schema types or prove a tool response is correct.
A quality score is a heuristic.

By default, valid conversations without a call (such as the greeting) are retained.
To build a batch of tool calls only, add `--require-calls` to either mode.
It counts valid no-call rows as `filtered`, separately from errors.

```sh
python -m agentds.cli local examples/local/openai.jsonl examples/local/sharegpt.jsonl --require-calls --out calls.jsonl
# read=3 kept=1 duplicates=1 rejected=0 filtered=1
```

A local row may supply a license label in `license` or `metadata.license`
(`metadata` may be an object or a JSON object string). The label is copied
to the output metadata. Other input metadata is not copied. Conflicting
labels in a single row cause a rejection. A duplicate with a different label,
including a label present on only one copy, stops the entire operation
without writing an output file. Review the source terms before combining
these records. Missing labels stay missing.

For matching labels the first occurrence wins across files. IDs are based on the
normalized messages and complete tool definitions, including parameter
schemas. This path uses exact matches and keeps a digest and license label per unique
record in memory. The source filename and line are retained for review.
Output uses the JSON-string columns shown below. Inspect your data for
private information before sharing it.

`--check` exits 1 on rejected records. `--out` writes the valid unique
records even when others fail. Both modes exit 1 when nothing is usable,
and no empty output is created.

## 🚀 Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

agentds catalog                       # regenerate CATALOG.md from the registry
agentds validate --tier function_calling -n 30   # normalize LIVE rows, sanity-check
agentds run --tier function_calling --tier agent_traces   # stream → normalize → dedup → shards
agentds stats                         # composition + dedup + quality report
agentds audit                         # quantify data-quality defects (quality gate)
agentds push --repo you/your-agent-sft --public          # to a new HF dataset repo
```

Pick tiers (`function_calling`, `agent_traces`, `swe_terminal`, `web`, `general`) or individual
sources (`--key apigen swe_gym`). `--limit N` caps rows/subset for a quick dry run.

## 🧩 Canonical schema

A standard, **model-agnostic** OpenAI-style chat-with-tools schema (works with any model's chat template). Wire-compatible with [`voidful/gemma4-agent-sft`](https://huggingface.co/datasets/voidful/gemma4-agent-sft), so shards concatenate cleanly:

| field | type | description |
|---|---|---|
| `id` | str | `{source}_{config}_{hash16}` |
| `source` | str | normalized source key |
| `source_subset` | str | `config/split` within the source |
| `messages` | str (JSON) | `list[{role, content, tool_calls?, tool_responses?}]` |
| `tools` | str (JSON) | `list[{type:"function", function:{name, description, parameters}}]` |
| `tool_names` | list[str] | declared tool names |
| `quality` | str (JSON) | `{tier, score, curated, signals}` |
| `metadata` | str (JSON) | `{hf_id, license, dedup_group, instance_id, …}` |

- `tool_calls[].function.arguments` are **objects** (string-encoded args parsed).
- Chain-of-thought (`<think>…</think>`, `reasoning_content`) and foreign chat-template markers are stripped.
- `parameters` coerced to a JSON-schema `object` (xLAM/Hermes flat styles wrapped; `str`/`int` → `string`/`integer`).

<details><summary>Example normalized row</summary>

```json
{
  "id": "local_f93f186890a80ebd7ff19333bae43c1912c586f64eb29b0dc7584e1072ae11ae",
  "source": "openai_messages",
  "source_subset": "openai.jsonl",
  "messages": "[{\"role\":\"user\",\"content\":\"台北天氣？\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"function\":{\"name\":\"city_weather\",\"arguments\":{\"city\":\"台北\"}}}]}]",
  "tools": "[{\"type\":\"function\",\"function\":{\"name\":\"city_weather\",\"description\":\"Look up the weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]",
  "tool_names": [
    "city_weather"
  ],
  "quality": "{\"tier\":\"medium\",\"score\":0.7,\"curated\":false,\"signals\":{\"n_turns\":2,\"n_tool_calls\":1,\"multi_turn\":false,\"valid_arg_ratio\":1.0}}",
  "metadata": "{\"source_line\":1}"
}
```
</details>

## 📚 Catalog

**[→ Full catalog of 60+ datasets, by tier, with normalization status (CATALOG.md)](CATALOG.md)**

| Tier | What it teaches | Wired sources (sample) |
|---|---|---|
| 🛠️ **function_calling** | when/how to call tools, schema grounding, when *not* to call | apigen(xLAM), glaive, toolace, when2call, hermes, hermes_reasoning, toolmind |
| 🧵 **agent_traces** | real `claude_code`/`pi` coding-agent sessions (HF `format: agent-traces`, decoded via `teich`) | DeepSeek-v4-Pro, synthtraces, qwen3.7-max-pi, minimax-m3, ml-intern |
| 💻 **swe_terminal** | SWE repair, shell/terminal, long-horizon coding (streamed + sampled) | swe_gym, swe_rebench, swe_zero, swe_smith, coderforge, nemotron-terminal |
| 🌐 **web** | observation→action loops (DOM/AXTree as text) | weblinx, mind2web, nnetnav |
| 💬 **general** | retention — keep natural-answer ability, avoid over-tool-calling | openhermes, smoltalk2 |

Adding a dataset = an entry in [`configs/registry.yaml`](configs/registry.yaml) (+ a normalizer if it's a new format). See [CONTRIBUTING.md](CONTRIBUTING.md).

## ⚙️ How it works

```
                        configs/registry.yaml  (single source of truth)
                                  │
   HF source ──stream──▶ normalize ──▶ validate ──▶ group-dedup ──▶ quality ──▶ parquet shards ──▶ 🤗 push
  (streaming=True,     (per-format)   (schema     (exact + SWE-     (tiers)
   never fully          │             well-formed) provenance +
   downloaded)          │                          MinHash near-dup,
                        │                          incl. vs reference)
                  agentds/normalizers.py     agentds/dedup.py   agentds/quality.py
```

- **Normalizers** ([`agentds/normalizers.py`](agentds/normalizers.py)) — one per format family: xLAM, ShareGPT (incl. Glaive `function_call`/`observation`), Hermes `<tool_call>` XML, ToolACE BFCL `[Func(k=v)]` (paren/space/path-style names), When2Call `<TOOLCALL>` + appropriate-refusal rows, native OpenHands SWE trajectories, Nemotron terminal transcripts, WebLINX/Mind2Web/WebArena action grammars, and the HF `agent-traces` format. Tools are synthesized from observed calls when a source ships no schema.
- **Group-level dedup** ([`agentds/dedup.py`](agentds/dedup.py)) — (1) exact xxhash of normalized content; (2) **SWE-provenance** key so the same GitHub issue across SWE-Zero/nebius/SWE-Gym/SWE-smith/CoderForge collapses to one (real `repo-NNNN` ids by issue number; synthetic ids at full granularity); (3) **MinHash + LSH** near-dup over assistant action/tool-schema shingles. Stateful across the whole run + can preload any reference dataset's hashes (`--dedup-against`).
- **Quality** ([`agentds/quality.py`](agentds/quality.py)) — `{tier: high|medium|low, score, curated, signals}`; rewards multi-turn, schema-valid, observation-grounded tool use; folds in source success signals (SWE `resolved`, CoderForge `reward`); penalizes degenerate trajectories.

## 🧪 Recommended training recipe

- **Stage A — agentic continued post-training** (10–30B tok): SWE/terminal 55% · tool-use 20% · web 15% · general 10%.
- **Stage B — high-quality agent SFT** (1–3B tok): filter to `quality.tier == "high"` + verified successes.
- **Stage C — RL / rejection sampling**: use executable/verified subsets (`reward==1`, `resolved`).

Recommended loss mask:

```
system / user / tool-schema / tool-observation : 0
assistant natural language / final answer      : 1.0
assistant tool-call JSON                        : 1.5
assistant recovery-after-error action           : 2.0
```

## 🤝 Contributing

PRs that **add datasets** or **wire up catalog-only entries** are the most valuable — see [CONTRIBUTING.md](CONTRIBUTING.md). The bar: it must normalize cleanly (`agentds validate` green) and declare a `dedup_group`.

## 🧪 Tests

```bash
.venv/bin/python -m tests.test_normalizers   # offline, fixture-based
```

## 📄 License & citation

Code: [MIT](LICENSE). **Each dataset keeps its upstream license**. See `metadata.license` when supplied and review the original terms before downstream use (sources span apache-2.0 / mit / cc-by-4.0 and restricted terms like cc-by-nc-sa-4.0).

```bibtex
@misc{awesome-agent-dataset,
  title  = {awesome-agent-dataset: a catalog and normalization toolkit for agent-training data},
  author = {voidful},
  year   = {2026},
  url    = {https://github.com/voidful/awesome-agent-dataset}
}
```

## 🙏 Acknowledgements

Built on the open datasets catalogued here and the HuggingFace `datasets` / `teich` / `datasketch` ecosystems. Schema is compatible with [`voidful/gemma4-agent-sft`](https://huggingface.co/datasets/voidful/gemma4-agent-sft).
