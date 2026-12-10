const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

// Load the actual command builders without starting the browser UI.
const source = fs.readFileSync(path.join(__dirname, "..", "config_gui_shared.js"), "utf8");
const context = vm.createContext({
  document: { readyState: "loading", addEventListener() {}, getElementById() { return null; } },
  window: { btoa: (text) => Buffer.from(text, "binary").toString("base64") },
});
vm.runInContext(source.replace(/\}\)\(\);\s*$/, `
  globalThis.builders = { buildCommandClassic, buildCommandPreview };
})();`), context);
const { buildCommandClassic, buildCommandPreview } = context.builders;
const prompt = "Classify grammatical number. Use singular or plural.";
const legacy = "You are a linguistic classifier that excels at semantic disambiguation.";
const data = (systemPrompt) => new Map([
  ["provider", "openai"], ["model", "test-model"], ["input_path", "example_input.csv"],
  ["include_explanations", true], ["system_prompt", systemPrompt],
]);

test("run and validator commands reject absent, blank and former default prompts", () => {
  for (const value of [undefined, "", " \n\t", legacy]) {
    for (const activeMode of ["run", "validator"]) {
      assert.throws(() => buildCommandPreview({ activeMode }, data(value)), /task-specific system prompt/);
    }
    assert.throws(() => buildCommandClassic(data(value)), /task-specific system prompt/);
  }
});

test("both builders emit explicit plain and multiline prompt flags", () => {
  for (const build of [buildCommandClassic, (values) => buildCommandPreview({ activeMode: "run" }, values)]) {
    const plain = build(data(prompt));
    assert.ok(plain.flags.includes("--system_prompt"));
    const multilinePrompt = prompt + "\nUse the context.";
    const multiline = build(data(multilinePrompt));
    const index = multiline.args.indexOf("--system_prompt_b64");
    assert.ok(index >= 0);
    assert.equal(Buffer.from(multiline.args[index + 1], "base64").toString("utf8"), multilinePrompt);
  }
});

test("metrics and resume modes can generate commands without a prompt", () => {
  for (const activeMode of ["metrics", "resume"]) {
    const result = buildCommandPreview({ activeMode }, data(""));
    assert.ok(result.flags.includes(activeMode === "metrics" ? "--metrics_only" : "--resume"));
    assert.ok(!result.flags.includes("--system_prompt"));
  }
  const metrics = data("");
  metrics.set("metrics_only", true);
  assert.ok(buildCommandClassic(metrics).flags.includes("--metrics_only"));
});

test("Claude Code command builders omit the API settings stored in the form", () => {
  for (const build of [buildCommandClassic, (values) => buildCommandPreview({ activeMode: "run" }, values)]) {
    const form = data(prompt);
    for (const [key, value] of Object.entries({
      provider: "claude-code", model: "claude-sonnet-5-5", effort: "xhigh",
      temperature: "0", top_p: "0.5", top_k: "5", logprobs: true,
      service_tier: "priority", api_key_var: "ANTHROPIC_API_KEY", api_base_var: "ANTHROPIC_BASE_URL",
    })) {
      form.set(key, value);
    }
    const { args, flags } = build(form);
    assert.equal(args[args.indexOf("--provider") + 1], "claude-code");
    assert.equal(args[args.indexOf("--effort") + 1], "xhigh");
    for (const flag of ["--temperature", "--top_p", "--top_k", "--logprobs", "--service_tier", "--api_key_var", "--api_base_var"]) {
      assert.ok(!flags.includes(flag), flag);
    }
  }
});

test("Codex command builders use reasoning effort and discard API controls", () => {
  for (const build of [buildCommandClassic, (values) => buildCommandPreview({ activeMode: "run" }, values)]) {
    const form = data(prompt);
    for (const [key, value] of Object.entries({
      provider: "codex", model: "gpt-6.2-sol", reasoning_effort: "ultra",
      effort: "max", temperature: "0", logprobs: true, api_key_var: "OPENAI_API_KEY",
    })) {
      form.set(key, value);
    }
    const { args, flags } = build(form);
    assert.equal(args[args.indexOf("--provider") + 1], "codex");
    assert.equal(args[args.indexOf("--reasoning_effort") + 1], "ultra");
    for (const flag of ["--effort", "--temperature", "--logprobs", "--api_key_var"]) {
      assert.ok(!flags.includes(flag), flag);
    }
  }
});

test("Antigravity command builders pass model effort and omit Gemini API settings", () => {
  for (const build of [buildCommandClassic, (values) => buildCommandPreview({ activeMode: "run" }, values)]) {
    const form = data(prompt);
    for (const [key, value] of Object.entries({
      provider: "antigravity", model: "gemini-4-hydrogen-medium", effort: "medium",
      thinking_level: "high", reasoning_effort: "high", temperature: "0",
      api_key_var: "GOOGLE_API_KEY", logprobs: true,
    })) {
      form.set(key, value);
    }
    const { args, flags } = build(form);
    assert.equal(args[args.indexOf("--provider") + 1], "antigravity");
    assert.equal(args[args.indexOf("--effort") + 1], "medium");
    for (const flag of ["--thinking_level", "--reasoning_effort", "--api_key_var", "--temperature", "--logprobs"]) {
      assert.ok(!flags.includes(flag), flag);
    }
  }
});

vm.runInContext(fs.readFileSync(path.join(__dirname, "..", "web", "pricing.js"), "utf8"), context);
const { estimateRunCost } = context.window.DHAIBenchPricing;
const standardRates = (input, cached, output, cacheWrite) => ({
  service_tiers: {
    standard: {
      input_usd_per_mtokens: input,
      cached_input_usd_per_mtokens: cached,
      output_usd_per_mtokens: output,
      cache_write_usd_per_mtokens: cacheWrite,
    },
  },
});

test("Claude Code uses native standard prices for uncached input, cache reads and writes, and output", () => {
  const result = estimateRunCost({
    providers: {
      anthropic: { models: { "claude-sonnet-5-5": standardRates(2, 0.1, 10, 2.5) } },
      openrouter: { models: { "anthropic/claude-sonnet-5.5": standardRates(3, 0.3, 15) } },
    },
  }, {
    provider: "claude-code", model: "claude-sonnet-5-5", serviceTier: "flex",
    inputTokensTotal: 1_000_000, cachedInputTokensTotal: 200_000, outputTokensTotal: 100_000,
    usageSummary: { cache_write_tokens_total: 500_000 },
  });
  assert.equal(result.providerKey, "anthropic");
  assert.equal(result.pricingTier, "standard");
  assert.equal(result.pricingBasis, "api_equivalent");
  assert.ok(Math.abs(result.estimatedCostUsd - 2.87) < 1e-12);
  const components = result.pricingCalculation.components;
  assert.equal(components.find((item) => item.type === "input").tokens, 300_000);
  assert.equal(components.find((item) => item.type === "cache_write").tokens, 500_000);
});

test("Subscription estimates fall back to OpenRouter, then Requesty for the same model", () => {
  const router = standardRates(2, 0.1, 10);
  const catalog = {
    providers: {
      anthropic: { models: { "claude-sonnet-5-5": standardRates(2, null, 10) } },
      openrouter: { models: { "anthropic/claude-sonnet-5.5": router } },
      requesty: { models: { "anthropic/claude-sonnet-5-5": standardRates(3, 0.3, 15) } },
    },
  };
  const run = {
    provider: "claude-code", model: "claude-sonnet-5-5",
    inputTokensTotal: 20_000, cachedInputTokensTotal: 10_000, outputTokensTotal: 2_000,
  };
  const openrouter = estimateRunCost(catalog, run);
  assert.equal(openrouter.providerKey, "openrouter");
  assert.equal(openrouter.resolvedKey, "anthropic/claude-sonnet-5.5");
  router.service_tiers.standard.cached_input_usd_per_mtokens = null;
  assert.equal(estimateRunCost(catalog, run).providerKey, "requesty");
});

test("Codex estimates use the observed model and require reported tokens", () => {
  const catalog = {
    providers: { openai: { models: { "gpt-6.1-terra": standardRates(1, 0.05, 5) } } },
  };
  const run = {
    provider: "codex", model: "default",
    modelDetails: { model_observed: "gpt-6.1-terra" },
  };
  const withUsage = estimateRunCost(catalog, { ...run, inputTokensTotal: 7419, outputTokensTotal: 353 });
  assert.equal(withUsage.providerKey, "openai");
  assert.ok(Math.abs(withUsage.estimatedCostUsd - 0.009184) < 1e-12);
  assert.equal(estimateRunCost(catalog, run).status, "usage_missing");
});

test("Antigravity prices the publisher model represented by an effort-specific ID", () => {
  const catalog = {
    providers: { google: { models: { "models/gemini-4-hydrogen": standardRates(1, 0.1, 5) } } },
  };
  const result = estimateRunCost(catalog, {
    provider: "antigravity", model: "gemini-4-hydrogen-medium",
    inputTokensTotal: 1_000_000, outputTokensTotal: 100_000,
  });
  assert.equal(result.estimatedCostUsd, 1.5);
  assert.equal(result.providerKey, "google");
  assert.equal(result.pricingBasis, "api_equivalent");
});
