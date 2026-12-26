const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "config_gui_shared.js"), "utf8");
const context = vm.createContext({
  document: { readyState: "loading", addEventListener() {}, getElementById() { return null; } },
  window: {},
});
vm.runInContext(source.replace(/\}\)\(\);\s*$/, `
  globalThis.builders = { buildCommandClassic, buildCommandPreview };
})();`), context);
const { buildCommandClassic, buildCommandPreview } = context.builders;

const validatorData = (timeout) => new Map([
  ["provider", "openai"], ["model", "test-model"], ["input_path", "example_input.csv"],
  ["system_prompt", "Classify grammatical number as singular or plural."],
  ["validator_enable", true], ["validator_cmd", "validators/lemmatization_validator.py"],
  ["validator_timeout", timeout],
]);

for (const [name, build] of [
  ["classic", buildCommandClassic],
  ["mode-first", (values) => buildCommandPreview({ activeMode: "validator" }, values)],
]) {
  test(`${name} validator command includes default and custom timeouts`, () => {
    for (const timeout of ["5.0", "5", "0.1", "30", " 12.5 "]) {
      const { args, flags } = build(validatorData(timeout));
      assert.equal(flags.filter((flag) => flag === "--validator_timeout").length, 1);
      assert.equal(args[args.indexOf("--validator_timeout") + 1], timeout.trim());
    }
  });

  test(`${name} validator command omits unset timeouts and requires a validator path`, () => {
    for (const timeout of [undefined, "", " \t "]) {
      assert.ok(!build(validatorData(timeout)).flags.includes("--validator_timeout"));
    }
    for (const validatorPath of [undefined, "", " \t "]) {
      const values = validatorData("30");
      values.set("validator_cmd", validatorPath);
      assert.ok(!build(values).flags.includes("--validator_timeout"));
    }
  });
}

test("mode-first commands omit validator flags outside Run & Validate", () => {
  for (const activeMode of ["run", "resume", "metrics"]) {
    const { flags } = buildCommandPreview({ activeMode }, validatorData("30"));
    assert.ok(!flags.includes("--validator_timeout"));
    assert.ok(!flags.includes("--validator_cmd"));
  }
});

test("classic command omits validator timeout when validation is disabled", () => {
  const values = validatorData("30");
  values.set("validator_enable", false);
  assert.ok(!buildCommandClassic(values).flags.includes("--validator_timeout"));
});
