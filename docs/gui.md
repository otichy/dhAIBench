# GUI Command Builder

## Command Builder GUI

Open `config_gui.html` in a modern browser. The page runs locally and does not submit your dataset or prompts to a server.

Use it to configure:

- model and sampling settings
- prompt controls such as CoT and system prompt
- input, labels, and output paths
- plotting options
- validator path plus dedicated validator lexicon, max distance, retry increment, and max suggestions fields
- provider-specific controls that map to the CLI

The GUI generates a `python benchmark_agent.py ...` command that you can paste into a terminal.

For a paid Claude subscription, select **Claude Code (subscription)**. Choose a
suggested full model ID or enter one directly. Set **Claude Effort** if needed,
then run the generated command in a terminal. [Claude Code setup and model refresh](providers.md#claude-code-subscription)

For a ChatGPT plan, select **Codex (subscription)**. Select a Codex model
and set **Reasoning Effort** if needed, then run the generated command in a
terminal. [Codex setup and model refresh](providers.md#codex-subscription)

For a Google AI plan, select **Antigravity CLI (subscription)**. Select a
model and set **Model Effort** if needed, then run the generated command
in a terminal. [Antigravity setup and model refresh](providers.md#antigravity-cli-subscription)

In Metrics only mode, leave the existing output CSV field empty to generate a command that refreshes the agreement summary, agreement clusters and compact metrics catalogue.

## System Prompt Handling

Run and Run & Validate require a task-specific system prompt defining the classification task and allowed labels. Until one is entered, the GUI shows an error and disables copying the command. Resume recovers the saved prompt from the run artifacts; the CLI rejects resumes without a usable prompt. Metrics only does not require a prompt.

The GUI chooses the prompt flag automatically:

- single-line prompt -> `--system_prompt`
- multiline prompt -> `--system_prompt_b64`

That keeps generated commands portable across shells.

## Model Suggestions

Model suggestions are populated from `config_models.js`. Type into **Model
Name** to filter the cached models, or select **Browse** to see all cached
models for the current provider. Use the arrow keys and Enter to choose a model,
or enter a model ID manually. Cached pricing summaries appear alongside the
model IDs when available.

Refresh it when provider offerings change:

```bash
python benchmark_agent.py --update-models
```

To refresh an individual subscription catalog, run
`python benchmark_agent.py --update --models-providers <provider>` with
`claude-code`, `codex`, or `antigravity`.
Then click **Refresh Model List** in the GUI. Before you set up Claude Code,
the suggestions come from Anthropic's public model catalog.

For the separate metrics browser, see [Metrics Dashboard](metrics-dashboard.md).
