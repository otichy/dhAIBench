### 🔗 [Check our LLM benchmarks on linguistic annotation tasks](https://dhaibench.silent3.ff.cuni.cz/)
- If you want your linguistic annotation benchmarked, either send us the dataset ([ondrej.tichy@ff.cuni.cz](ondrej.tichy@ff.cuni.cz)) or use this tool.
- In either case, we would love to show the results as part of the results above to help others assess what is (im)possible with LLMs.

# LLM Linguistic Classification Benchmark Agent

Python tooling for benchmarking large language models on linguistic classification tasks. The agent loads semicolon-delimited datasets, queries the selected provider, and writes predictions, metrics, charts, and prompt logs.

- End-to-end benchmark runs across one or many CSV inputs
- Metrics-only recompute from existing output files
- Provider-aware auth and request controls
- Static browser GUI for building CLI commands
- Static browser dashboard for exploring metrics artifacts
- Optional external validator protocol for large label spaces

## Quick Start

Install the required packages:

```bash
python -m pip install openai matplotlib
```

Prepare credentials in `.env` or your shell environment. By default the agent reads `OPENAI_API_KEY`, and it can also infer custom provider variables such as `REQUESTY_API_KEY` and `REQUESTY_BASE_URL`.

To run with a paid Claude subscription, select `--provider claude-code` or **Claude Code (subscription)** in the GUI. Follow the [Claude Code setup and run example](docs/providers.md#claude-code-subscription).

To run with your ChatGPT plan, select `--provider codex` or **Codex (subscription)** in the GUI. Follow the [Codex setup and run example](docs/providers.md#codex-subscription).

To run with your Google AI plan, select `--provider antigravity` or **Antigravity CLI (subscription)** in the GUI. Follow the [Antigravity CLI setup and run example](docs/providers.md#antigravity-cli-subscription).

The bundled `example_input.csv` contains the first 100 data rows of the prepositions task, with a gold label on every row. The task is to correct the node preposition in a transcribed learner dialogue: return the correct preposition, or `0` if it should be omitted. This sample targets `in`: 83 labels retain `in`, and 17 mark omission with `0`. The `speakerID` column is preserved as metadata.

Run the example with the task's system prompt (shown on one line for the command):

```bash
python benchmark_agent.py \
  --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0." \
  --model gpt-4o-mini \
  --temperature 0.0 \
  --top_p 1.0 \
  --output data/output/
```

A task-specific system prompt is required for model runs. Missing or blank prompts and the former generic default cause an error before any API requests. Prompts can also be restored via `--resume` or `--load_params`; metrics-only and maintenance commands do not require one.

The command uses POSIX `\` line continuation. In PowerShell, use a backtick (`` ` ``) instead, or put the command on one line.

## Workflow

The Python runner annotates examples, optionally validates responses, and saves predictions. Resume an interrupted run or retry unclassified predictions as needed. Step 4 calculates metrics and saves them as JSON files; step 5 loads those files in the browser dashboard for comparison and inspection.

[![dhAIBench workflow: input and setup, LLM annotation, optional validation, saving predictions and calculating metrics JSONs, and browser analysis, with resume and retry paths](docs/figures/dhaibench-workflow.svg)](docs/figures/dhaibench-workflow.svg)

[PDF](docs/figures/dhaibench-workflow.pdf) · [PNG](docs/figures/dhaibench-workflow.png) · [Figure details and regeneration instructions](docs/figures/dhaibench-workflow.md)

## Documentation

Start here depending on what you need:

- [Docs Home](docs/README.md)
- [Getting Started](docs/getting-started.md)
- [Common Examples](docs/examples.md)
- [Providers and Authentication](docs/providers.md)
- [GUI Command Builder](docs/gui.md)
- [Metrics Dashboard](docs/metrics-dashboard.md)
- [Validators](docs/validators.md)
- [Outputs and Metrics](docs/outputs-and-metrics.md)
- [CLI Reference](docs/cli-reference.md)

## Repository Layout

- `benchmark_agent.py`: main benchmark runner and evaluation logic
- `validator_client.py`: external validator protocol client used by the runner
- `config_gui.html`: static command builder for the CLI
- `config_models.js`: model catalog consumed by the GUI
- `validators/`: reference validator implementations
- `web/`: static metrics dashboard
- `scripts/pricing/`: shared pricing catalog update and audit tools

Update the pricing catalog from the repository root with
`python scripts/pricing/update_model_prices.py`. See the
[pricing tools guide](scripts/pricing/README.md) for options and audit commands.

## Notes

- Input files are semicolon-delimited CSVs with at least `ID` and `node`.
- Additional columns are preserved in the output CSV even if they are not used in the prompt.
- Metrics artifacts are written under `data/metrics`, prompt logs under `data/logs`, and session logs under `data/logs/sessions`.
- Set `DHAIBENCH_DATA_ROOT` to move the default `data/` root.


### Decision models

Select **E-INFRA (OpenAI proxy)** with `vllm-sr-d3-flash`, **Requesty** with a Jev model such as `typesafe/jev-1.13.0`, or **OpenRouter** with `typesafe/jev-1.14`. The GUI changes **System Prompt** to **Choice question** and displays a **Choices** editor. Enter at least two unique, nonempty labels with descriptions. Use **+ Add choice** and **−** to add or remove rows. Include `unclassified` explicitly if the task permits abstention. OpenRouter also accepts `~typesafe/jev-latest`. Use a versioned Jev ID for reproducible runs. [OpenRouter Jev guide](https://openrouter.ai/docs/guides/community/jev)

The GUI encodes choices in `--decision_criteria_b64`, a base64-encoded UTF-8 JSON object mapping labels to descriptions. `--system_prompt` or `--system_prompt_b64` supplies the question. The question and criteria are saved for browser reloads, metrics configuration imports, `--load_params`, and `--resume`.

Requesty uses `REQUESTY_API_KEY` and sends a user message with the example, plus the choice question in `response_format.questions`. OpenRouter uses `OPENROUTER_API_KEY` and posts the example text as `state` with the choice question in `questions` at `/api/alpha/decisions`. [Requesty Decisions](https://docs.requesty.ai/features/decisions) · [OpenRouter Decisions API](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request)

For `--provider e-infra --model vllm-sr-d3-flash`, use `E-INFRA_API_KEY`. The default base is `https://llm.ai.e-infra.cz/v1`. The benchmark posts `state` and `questions` to `/systemone` under that base and records the model's token usage. D3 Flash accepts up to 255 choices per question. [e-INFRA API](https://docs-ng.cerit.io/en/docs/ai-as-a-service/ai-api) · [vLLM D3 Flash](https://recipes.vllm.ai/vllm-sr/d3-flash)

Decision models support one example per request, optional few-shot examples, and the existing concurrent execution and evaluation. For these runs, leave prompt batching, external validators, timeout probes, explanations, CoT, token log probabilities, generation controls, and explicit cache controls off. The GUI disables those controls where applicable. The CLI leaves explanations empty and rejects incompatible flags.

The output `confidence` is the selected choice's probability. Run metadata records `confidence_source=choice_probability`, and the response and parsed-answer logs retain the full probability distribution and the provider's confidence. Token-level `labelProbability` and span echo fields are blank. Metadata records `span_verification=unavailable`. Accuracy and confidence calibration use the existing evaluation pipeline. Normalization and lemmatization tasks require a defined candidate inventory. [TypeSafe confidence semantics](https://docs.typesafe.ai/confidence)
