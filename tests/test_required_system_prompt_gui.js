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

test("Claude subscription usage has no API cost estimate", () => {
  vm.runInContext(fs.readFileSync(path.join(__dirname, "..", "web", "pricing.js"), "utf8"), context);
  const { estimateRunCost } = context.window.DHAIBenchPricing;
  const result = estimateRunCost({ providers: {} }, {
    provider: "claude-code", model: "claude-sonnet-5-5", inputTokensTotal: 42, outputTokensTotal: 14,
  });
  assert.equal(result.estimatedCostUsd, null);
  assert.equal(result.status, "subscription");
});
