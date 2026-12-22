# Providers And Authentication

## Default Behavior

`--provider` selects the credential namespace and provider-specific request behavior. If omitted, the default provider is `openai`.

Credential lookup order is:

1. Explicit CLI overrides via `--api_key_var` and `--api_base_var`
2. Provider-aware defaults inferred from the provider slug
3. `.env`
4. Existing shell environment

When using `--load_params`, saved credential mappings are retained for the same
provider. If an explicit `--provider` selects a different provider, the saved
`api_key_var` and `api_base_var` mappings are discarded so the new provider's
defaults apply. Explicit `--api_key_var` and `--api_base_var` arguments still win.

Examples:

- `OPENAI_API_KEY`
- `REQUESTY_API_KEY`
- `REQUESTY_BASE_URL`
- `CUSTOMROUTER_ACCESS_TOKEN`
- `CUSTOMROUTER_BASE_URL`

## Claude Code subscription

Select `--provider claude-code` to run the official Claude Code CLI with your
own paid subscription. Claude Code runs on the machine that runs Python and
sends the benchmark prompts to Anthropic. It owns the sign-in and credential
storage. The provider requires Claude Code 2.1.248 or later and uses the CLI
directly through Python's standard library. [Claude subscription usage](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)

In an interactive Windows terminal, the benchmark offers to install a missing
CLI with WinGet. It can use the executable in WinGet's package directory when
the `claude` launcher is missing. Once installed, it offers to launch
`claude auth login` if needed. Choose your Claude subscription in Anthropic's
browser sign-in. When the checks pass, the original command continues. Use
Anthropic's installer instructions on Linux, macOS, or Windows without WinGet.
[Claude Code installation](https://code.claude.com/docs/en/setup#install-claude-code)

On Windows, discovery also recognizes npm's native `claude.exe` behind its
`.cmd` launcher, following PATH order. This prevents an older WinGet copy
from supplying a different model list than the npm installation in your terminal.
Model refresh logs the selected executable and version.

On a remote Jupyter server, install Claude Code on the server and run
`claude auth login` from JupyterLab's Terminal or SSH under the same Linux
account and environment as the notebook kernel. Open the link in your own
browser and paste the one-time code back into the remote terminal if prompted.
Check the sign-in with `claude auth status`, then run the benchmark from the
notebook. Non-interactive runs and runs using `--no-claude-code-setup` report
missing prerequisites and exit before classification. [Claude Code sign-in](https://code.claude.com/docs/en/authentication#log-in-to-claude-code)

```bash
python benchmark_agent.py --provider claude-code --model claude-sonnet-5-5 --effort high --input example_input.csv --request_timeout_seconds 120 --system_prompt "Correct the marked preposition in context. Return the corrected preposition, or 0 if it should be omitted."
```

To find a full model ID such as `claude-sonnet-5-5` or `claude-opus-5-5`,
use Anthropic's model overview. The `/model` picker in Claude Code shows
the choices for the current sign-in. [Anthropic model IDs](https://platform.claude.com/docs/en/models/overview)

Run this command to load Claude model suggestions into the GUI.

```bash
python benchmark_agent.py --update-models --models-providers claude-code
```

In the GUI, select **Claude Code (subscription)**, click **Refresh Model List**,
and choose a full ID in **Model Name**. The update reads the signed-in Claude
Code picker's resolved IDs when available. Before setup it uses Anthropic's
public model IDs as suggestions. Access to those models depends on your
subscription. You can also enter a full ID directly. If you update the catalog
remotely and open the GUI locally, put the generated `config_models.js` next
to your local `config_gui.html`.

The optional `--effort` flag supports `low`, `medium`, `high`, `xhigh`, and `max` where
the model allows them. Reports record the requested effort. Anthropic account
settings can constrain the applied effort. The provider rejects sampling
controls, logprobs, service tiers, and HTTP credential overrides. [Claude Code effort levels](https://code.claude.com/docs/en/model-config#adjust-effort-level)

The default is one fresh Claude Code session per example. Existing prompt
batching also works. Logs and metrics record the CLI version, observed model,
and reported token usage. Claude Code can supply additional context, so compare
these runs as a distinct benchmark condition. If the run stops on a quota or
sign-in error, continue with `python benchmark_agent.py --resume --output <partial.csv>`.
Anthropic can draw on enabled usage credits at pay-as-you-go rates after the
included allowance runs out. The dashboard shows an API-equivalent estimate
based on the reported token counts and the pricing catalog.
[Claude Code programmatic mode](https://code.claude.com/docs/en/headless) · [Anthropic usage credits](https://support.claude.com/en/articles/12429409-manage-usage-credits-for-paid-claude-plans)

## Codex subscription

Select `--provider codex` to run the official Codex CLI under your ChatGPT
account. Install the CLI on the machine that runs Python and use `codex login`
to sign in with ChatGPT. Codex manages its credentials and uses your ChatGPT
plan allowance. Check the active sign-in with `codex login status`.
[Codex CLI](https://learn.chatgpt.com/docs/codex-cli) · [Authentication](https://learn.chatgpt.com/docs/auth)

In an interactive Windows terminal, the benchmark offers a WinGet installation
when the standalone CLI is missing. It can use the executable in WinGet's
package directory when the launcher is unavailable. In interactive terminals
it can also launch the Codex browser sign-in. For Jupyter or SSH, sign in under the same
user as the benchmark with `codex login --device-auth`. Use `--no-codex-setup`
to check the prerequisites without interactive setup.

On Windows, discovery checks native CLI, WinGet, npm, and installed VS Code
Codex extension binaries. When several copies exist, it uses the newest
working CLI version. The model refresh log identifies the executable and version;
its sign-in must belong to the same user and credential directory as Python.

```bash
python benchmark_agent.py --update --models-providers codex
python benchmark_agent.py --provider codex --model gpt-6.2-sol --reasoning_effort low --input example_input.csv --request_timeout_seconds 120 --system_prompt "Correct the marked preposition in context. Return the corrected preposition, or 0 if it should be omitted."
```

In the GUI, select **Codex (subscription)** and click **Refresh Model List**
after running the update. The model picker uses Codex's catalog and shows
the reasoning effort levels each model advertises. Access depends on your
ChatGPT plan. You can also enter a model ID manually. If Codex can list its
local catalog before sign-in, the update saves those suggestions.

Each example or batch uses a fresh ephemeral thread in an isolated
directory. Codex receives the benchmark instructions and input separately
and returns structured JSON. The provider accepts `--reasoning_effort`
according to the selected model and rejects API credentials, sampling
controls, logprobs, and service tiers.

Logs and metrics record the Codex CLI version, resolved model, applied
reasoning effort, and reported token usage. A model change, quota error,
or sign-in failure stops the run and preserves completed predictions.
Continue with `python benchmark_agent.py --resume --output <partial.csv>`.
The dashboard shows an API-equivalent cost estimate for Codex runs.
Codex can add agent context to the request.
Your plan allowance and any enabled usage credits determine billing.
[Codex App Server](https://learn.chatgpt.com/docs/app-server) · [ChatGPT and Codex usage limits](https://help.openai.com/en/articles/20001625-understanding-chatgpt-and-codex-usage-limits)

## Antigravity CLI subscription

Select `--provider antigravity` to use the official Antigravity CLI through a
Google Account. Install `agy` 1.5.28 or newer on the machine that runs Python
and run `agy login` with the account that has your Google AI Pro or Ultra plan.
The benchmark can offer Google's Windows Command Prompt installer and Google
sign-in in an interactive terminal. Use `--no-antigravity-setup` to check setup
without prompts. On a headless machine, `agy acp --login` starts the terminal
sign-in flow. [Installation](https://antigravity.google/docs/getting-started/?tab=cli) · [Account authentication](https://antigravity.google/docs/install/?tab=cli)

```bash
python benchmark_agent.py --update --models-providers antigravity
python benchmark_agent.py --provider antigravity --model gemini-4-hydrogen-medium --input example_input.csv --request_timeout_seconds 120 --system_prompt "Correct the marked preposition in context. Return the corrected preposition, or 0 if it should be omitted."
```

In the GUI, choose **Antigravity CLI (subscription)** and click **Refresh Model
List** after the update. The update lists single-model IDs from `agy models`
when signed in. It offers IDs from Google's documentation during setup. Use
`--effort` with an eligible model and choose a level that matches any effort
already specified in the model ID. [Model selection](https://antigravity.google/docs/models/)

Each example or batch uses a new headless conversation in a temporary working
directory, with a restricted classification agent and structured JSON output.
Antigravity manages its account, quota, and conversation history. The benchmark
records the reported model selection, CLI version, and token usage. A quota
or sign-in error preserves finished rows for `--resume`. Dashboard estimates
use API rates for the selected underlying model when available.
[Headless mode](https://antigravity.google/docs/cli/headless/) · [Headless use and account terms](https://antigravity.google/docs/faq/)

## Request Controls

Use only the controls supported by your target provider:

- `--reasoning_effort` for OpenAI-style reasoning. API providers accept
  `low`, `medium`, `high`, and `xhigh`. Codex offers the selected model's
  advertised levels.
- `--service_tier {standard,flex,priority}` for providers with throughput tiers
  (OpenAI, OpenRouter, and Gemini/Vertex expose all three. Compatible Claude
  API endpoints can use `standard` or `priority`). OpenRouter receives the selected tier as the
  top-level `service_tier` request field; support depends on the selected model.
- `--verbosity {low,medium,high}` for GPT output detail
- `--thinking_level {minimal,low,medium,high}` for Gemini thinking configuration
- `--effort {low,medium,high,max}` for Claude-style effort. Claude Code and
  Antigravity CLI also expose `xhigh` on supported models. Antigravity can use
  `none` where the model supports it.
- `--prompt_cache_key` for OpenAI-style cache routing
- `--openai_cache_breakpoint` for the OpenAI-compatible explicit system-prefix boundary
- `--openrouter_cache_control` for explicit Gemini caching through OpenRouter
- `--cache_warmup_delay_seconds` for multithreaded cache propagation
- `--gemini_cached_content` or `--create_gemini_cache` for Gemini context caching
- `--requesty_auto_cache` for Requesty automatic caching
- `--strict_control_acceptance` to fail when requested controls are dropped

For prompt-caching experiments, start with `--prompt_layout compact`.

## OpenRouter Service Tiers

The run commands below use the bundled, fully labeled preposition-correction sample and its task prompt. Every model run requires a task-specific prompt, including runs demonstrating provider controls.

OpenRouter service tiers use the normal model ID plus the top-level
`service_tier` field. For example:

```bash
python benchmark_agent.py --provider openrouter --model openai/gpt-5 \
  --service_tier flex --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0."
```

`flex` is available only on selected models. OpenRouter restricts a flex request
to flex endpoints when they exist; if the model has no flex endpoints, it may
route at the standard tier instead. Check the response metadata and OpenRouter's
model-endpoints listing when validating billing or routing.

## OpenRouter Prompt Caching

For models with automatic prompt caching, keep the shared prefix stable and use:

```bash
python benchmark_agent.py --provider openrouter --model openai/gpt-5 \
  --prompt_layout compact --prompt_cache_key benchmark-prefix-v1 \
  --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0."
```

The cache key is sent as the top-level `prompt_cache_key` field. When no
`session_id` is present, OpenRouter uses it as the sticky-routing key so repeated
requests stay on the same provider endpoint. It does not itself create an
explicit cache breakpoint.

For supporting OpenAI models that expose explicit prompt caching (for example,
GPT-5.6+), add a boundary after the static system/developer prompt:

```bash
python benchmark_agent.py --provider openrouter --model openai/gpt-5.6 \
  --prompt_layout compact --prompt_cache_key benchmark-prefix-v1 \
  --openai_cache_breakpoint --threads 10 --cache_warmup_delay_seconds 5 \
  --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0."
```

`--openai_cache_breakpoint` adds `prompt_cache_breakpoint: {"mode":"explicit"}`
to the last text block of the system/developer message and sends
`prompt_cache_options: {"mode":"explicit","ttl":"30m"}`. This keeps the
row-specific user message outside the explicit cache boundary.

When caching is enabled with multiple threads, the first work item is sent
synchronously. If its usage metadata reports cache-write/create tokens, the
runner waits `--cache_warmup_delay_seconds` (5 seconds by default) before starting
the remaining threads. Set the delay to `0` to disable this barrier. No delay is
applied when the first response reports no cache write.

Cache reads and writes are preserved from
`usage.prompt_tokens_details.cached_tokens` and `cache_write_tokens`. OpenRouter's
top-level `cache_discount` is also retained in each prompt-log response's
`usage_metadata`.

Models with other provider-specific `cache_control` formats still need their own
cache controls; `--openai_cache_breakpoint` is specifically for the
OpenAI-compatible explicit breakpoint format.

### Gemini through OpenRouter

Do not use `--create_gemini_cache` or `--gemini_cached_content` through
OpenRouter. Those controls create or attach a Google/Vertex CachedContent
resource and therefore require a direct Google/Vertex endpoint. OpenRouter
creates and manages Gemini caches from an explicit content breakpoint:

```bash
python benchmark_agent.py --provider openrouter \
  --model google/gemini-3.5-flash \
  --prompt_cache_key prepositions-example \
  --openrouter_cache_control --threads 10 \
  --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0."
```

`--openrouter_cache_control` places
`cache_control: {"type":"ephemeral"}` on the stable system/developer content
block. Do not combine it with `--openai_cache_breakpoint`.

## System Prompt Encoding

Use `--system_prompt` for normal single-line prompts. For multiline or shell-sensitive prompts, use `--system_prompt_b64`.

The browser GUI switches automatically:

- one-line prompt -> `--system_prompt`
- multiline prompt -> `--system_prompt_b64`

## Vertex

For `--provider vertex`, authentication is OAuth access-token based rather than static API-key based.

Relevant environment variables:

- `VERTEX_ACCESS_TOKEN_COMMAND`
- `VERTEX_ACCESS_TOKEN`
- `VERTEX_BASE_URL`
- `VERTEX_MODELS_BASE_URL`
- `VERTEX_ACCESS_TOKEN_REFRESH_SECONDS`
- `VERTEX_AUTO_ADC_LOGIN`
- `VERTEX_ADC_LOGIN_COMMAND`

### Browser-Capable Workstation

Recommended setup:

```bash
VERTEX_BASE_URL=https://us-central1-aiplatform.googleapis.com/v1/projects/<PROJECT_ID>/locations/us-central1/endpoints/openapi
VERTEX_AUTO_ADC_LOGIN=true
VERTEX_ACCESS_TOKEN_COMMAND=gcloud auth application-default print-access-token
```

- If ADC is missing, the agent can trigger `gcloud auth application-default login`.
- If Vertex reports a quota-project 403, set it once with `gcloud auth application-default set-quota-project <PROJECT_ID>`.
- The same auth flow is used for normal benchmark runs and `--update-models`.

### CLI-Only Or Remote Environments

Disable browser auto-login:

```bash
VERTEX_AUTO_ADC_LOGIN=false
```

Then use one of:

- a non-interactive `VERTEX_ACCESS_TOKEN_COMMAND`
- pre-provisioned ADC on the machine or runtime identity
- a manually provided short-lived `VERTEX_ACCESS_TOKEN`

CLI equivalents:

- `--no-vertex_auto_adc_login`
- `--vertex_access_token_refresh_seconds N`

### Model Catalog Fallback

When `--update-models` is used, the agent first tries `<MODELS_BASE_URL>/models`, where `<MODELS_BASE_URL>` is:

- `VERTEX_MODELS_BASE_URL` when set
- otherwise `VERTEX_BASE_URL`

If `/models` returns 404, the agent falls back to:

`https://aiplatform.googleapis.com/v1beta1/publishers/google/models`

This allows separate runtime and catalog endpoints.

## Updating `config_models.js`

Regenerate the model catalog consumed by the GUI:

```bash
python benchmark_agent.py --update-models
```

The default refresh includes Claude model suggestions. Select
`--models-providers claude-code` to refresh those suggestions on their own.
Use `--models-providers codex` or `--models-providers antigravity` for their
CLI pickers. `--update` is an alias for `--update-models`.

Useful flags:

- `--models-providers` to limit the provider list
- `--models-output` to change the output path

## Custom Providers

Custom OpenAI-compatible providers do not need hardcoded support as long as you provide:

- a provider slug via `--provider`
- credentials in `<PROVIDER>_API_KEY` or `<PROVIDER>_ACCESS_TOKEN`
- a base URL in `<PROVIDER>_BASE_URL`

Example:

```bash
python benchmark_agent.py \
  --provider myrouter \
  --model some-model \
  --input example_input.csv \
  --system_prompt "You are a meticulous annotator focusing on grammatical errors in the use of prepositions. You will receive a short excerpt of a transcribed dialogue where the node word is a preposition. Decide whether it is a correct preposition given the context. Return the correct preposition (even if it already is correct). If the preposition should be omitted (i.e. the grammatical correct solution is leaving it out), return 0."
```

with environment variables:

```bash
MYROUTER_API_KEY=...
MYROUTER_BASE_URL=https://example.com/v1
```
