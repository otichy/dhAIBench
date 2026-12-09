(function initModelMetadata(global) {
  "use strict";

  const PRODUCERS = [
    [/^claude/, "Anthropic"],
    [/^(?:gemini|gemma)/, "Google"],
    [/^(?:gpt(?:\d|oss)|o[134](?:mini|pro|preview|$))/, "OpenAI"],
    [/^deepseek/, "DeepSeek"],
    [/^glm\d/, "Z.ai"],
    [/^kimi/, "Moonshot AI"],
    [/^qwen/, "Alibaba"],
    [/^jev\d/, "TypeSafe AI"],
    [/^mercury\d/, "Inception Labs"],
    [/^(?:mac1)?inkling/, "Thinking Machines Lab"],
    [/^ergo(?:\d|$)/, "Amazon"],
    [/^muse(?:ember|spark|wonder)/, "Meta"],
  ];

  // Known releases also cover older runs that lack a publication-status tag.
  const OPEN_WEIGHT_RELEASES = new Set([
    "deepseek-v3.2", "deepseek-v3.2-thinking", "deepseek-v4-pro",
    "deepseek-v4-pro-thinking", "deepseek-v4.1-flash", "deepseek-v4.1-flash-thinking",
    "gemma-4-26b-a4b-it", "glm-4.7", "glm-5", "glm-5.1", "glm-5.2", "glm-5.3",
    "gpt-oss-20b", "gpt-oss-120b", "kimi-k2.5", "kimi-k2.6", "kimi-k2.7", "kimi-k2.7-code",
    "kimi-k3", "kimi-k3.1-pro", "qwen3.5", "qwen3.5-397b-a17b", "qwen3.6-35b-a3b",
    "qwen3.8-27b", "qwen3.8-flash-next", "inkling-2-mini", "inkling-2-small",
    "MAC1.Inkling-2-Small-oQ4e", "ergo-1.0",
  ].map(modelKey));

  function modelKey(value) {
    if (typeof value !== "string") {
      return "";
    }
    return value.trim().split("/").pop().split(":")[0].toLowerCase().replace(/[^a-z0-9]/g, "");
  }

  function describeModel(run) {
    const details = run.modelDetails || {};
    const metadata = details.model_metadata || {};
    const identifiers = [
      run.model,
      details.model_requested,
      details.model_for_requests,
      metadata.litellm_model,
      metadata.model_source,
      run.fileModelSlug,
    ].map(modelKey);
    const match = identifiers.map((key) => PRODUCERS.find(([pattern]) => pattern.test(key))).find(Boolean);
    const taggedOpenWeights = (run.tags || []).some((tag) => {
      const name = tag.trim().toLowerCase().replace(/[-_\s]+/g, " ");
      return name === "open weights" || name === "open source";
    });
    const explicitStatus = details.open_weights ?? metadata.open_weights;
    const explicitProducer = [details.producer, metadata.producer]
      .find((producer) => typeof producer === "string" && producer.trim());
    return {
      producer: explicitProducer?.trim() || match?.[1] || "Unknown",
      openWeights: typeof explicitStatus === "boolean"
        ? explicitStatus
        : taggedOpenWeights || identifiers.some((key) => OPEN_WEIGHT_RELEASES.has(key)),
    };
  }

  global.DHAIBenchModelMetadata = { describeModel };
})(window);
