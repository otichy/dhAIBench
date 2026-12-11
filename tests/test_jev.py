import argparse
import base64
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
import unittest
from unittest.mock import Mock, patch

import benchmark_agent as ba


CRITERIA = {"NOUN": "A noun", "VERB": "A verb"}

def encoded(value):
    return base64.b64encode(json.dumps(value, ensure_ascii=False).encode()).decode()


class JevTests(unittest.TestCase):
    def test_requesty_base_url_allows_inline_env_comments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(
                'REQUESTY_BASE_URL=https://router.requesty.ai/v1 #heslinki/v1\n'
                'OTHER_BASE_URL="https://example.test/v1" # alternative "endpoint"\n'
                "OPTION='literal # value' # comment\n"
                "TOKEN=some#token\n"
                "EMPTY= # unset\n",
                encoding="utf-8",
            )
            env_map = ba.parse_env_file(str(env_path))

        self.assertEqual(
            env_map,
            {
                "REQUESTY_BASE_URL": "https://router.requesty.ai/v1",
                "OTHER_BASE_URL": "https://example.test/v1",
                "OPTION": "literal # value",
                "TOKEN": "some#token",
                "EMPTY": "",
            },
        )

    def test_criteria_validation(self):
        self.assertEqual(ba.decode_decision_criteria(encoded(CRITERIA)), CRITERIA)
        for invalid in ({}, {"NOUN": "noun"}, {"": "noun", "V": "verb"},
                        {"N": "noun", "V": 2}, ["N", "V"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ba.decode_decision_criteria(encoded(invalid))
        duplicate = base64.b64encode(b'{"N": "noun", " N ": "other"}').decode()
        with self.assertRaises(ValueError):
            ba.decode_decision_criteria(duplicate)

    def test_prediction_and_wire_request(self):
        answer = {"classification": {"type": "choice", "choice": "NOUN",
                  "confidence": 0.99, "probabilities": {"NOUN": 0.7, "VERB": 0.3}}}
        connector = ba.OpenAIConnector.__new__(ba.OpenAIConnector)
        connector.decision_criteria = CRITERIA
        connector._provider = "requesty"
        connector.client_type = "chat_v1"
        connector._request_timeout_seconds = 20
        connector._refresh_access_token_if_needed = Mock()
        connector._throttle_request_if_needed = Mock()
        usage = SimpleNamespace(prompt_tokens=30, completion_tokens=10, total_tokens=40,
                                model_dump=lambda: {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40})
        create = Mock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))], usage=usage))
        connector._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        prediction, logs = ba.classify_example(
            connector=connector, example=ba.Example("1", "the", "cat", "sleeps", truth="SECRET_TRUTH"),
            model="typesafe/jev-1.13.0", temperature=None, top_p=None, top_k=None,
            verbosity=None, service_tier="standard", include_logprobs=False,
            reasoning_effort=None, thinking_level=None, effort=None,
            system_prompt="Which part of speech is the marked node?", enable_cot=False,
            include_explanation=False, prompt_layout="standard", few_shot_context=None,
            max_retries=2, retry_delay=0, prompt_log_detail="full")
        self.assertEqual(prediction.label, "NOUN")
        self.assertEqual(prediction.confidence, 0.7)
        self.assertEqual(prediction.explanation, "")
        self.assertIsNone(prediction.node_echo)
        self.assertIsNone(prediction.span_source)
        self.assertEqual(prediction.total_tokens, 40)
        self.assertEqual(json.loads(prediction.raw_response), answer)
        self.assertEqual(create.call_count, 1)
        request = create.call_args.kwargs
        self.assertEqual(set(request), {"model", "messages", "response_format", "timeout"})
        self.assertEqual([m["role"] for m in request["messages"]], ["user"])
        self.assertNotIn("SECRET_TRUTH", json.dumps(request))
        self.assertEqual(request["response_format"]["questions"]["classification"]["criteria"], CRITERIA)
        self.assertEqual(logs[0]["span_verification"], "unavailable")
        self.assertEqual(logs[0]["parsed_payload"]["decision"]["confidence"], 0.99)

    def test_openrouter_prediction_and_wire_request(self):
        answer = {
            "type": "choice", "choice": "NOUN", "confidence": 0.99,
            "probabilities": {"NOUN": 0.7, "VERB": 0.3},
        }
        response = {
            "answers": {"classification": answer},
            "model": "typesafe/jev-1.14-20261014",
            "usage": {"input_tokens": 30, "output_tokens": 12, "cost": 0.00000126},
        }
        client = Mock()
        client.post.return_value = response
        openai = SimpleNamespace(OpenAI=Mock(return_value=client))
        with patch.dict(sys.modules, {"openai": openai}):
            connector = ba.OpenAIConnector(
                "test-key", "https://example.test/proxy/api/v1/", provider="openrouter",
                request_timeout_seconds=20,
            )
        connector.decision_criteria = CRITERIA
        prediction, logs = ba.classify_example(
            connector=connector, example=ba.Example("1", "", "kočka", "", truth="SECRET_TRUTH"),
            model="typesafe/jev-1.14", temperature=None, top_p=None, top_k=None,
            verbosity=None, service_tier=None, include_logprobs=False,
            reasoning_effort=None, thinking_level=None, effort=None,
            system_prompt="Which class?", enable_cot=False, include_explanation=False,
            prompt_layout="compact", few_shot_context=[ba.Example("2", "", "pes", "", truth="NOUN")],
            max_retries=1, retry_delay=0, prompt_log_detail="full",
        )

        self.assertEqual(openai.OpenAI.call_args.kwargs["timeout"], 20)
        client.chat.completions.create.assert_not_called()
        client.post.assert_called_once()
        self.assertEqual(client.post.call_args.args, ("https://example.test/proxy/api/alpha/decisions",))
        request = client.post.call_args.kwargs["body"]
        self.assertEqual(set(request), {"model", "state", "questions"})
        self.assertEqual(request["model"], "typesafe/jev-1.14")
        self.assertEqual(request["questions"], {"classification": {
            "type": "choice", "instructions": "Which class?", "criteria": CRITERIA,
        }})
        self.assertIn("kočka", request["state"])
        self.assertIn("NOUN", request["state"])
        self.assertNotIn("SECRET_TRUTH", request["state"])
        self.assertEqual(logs[0]["request"], request)
        self.assertEqual(prediction.label, "NOUN")
        self.assertEqual(prediction.confidence, 0.7)
        self.assertEqual(prediction.total_tokens, 42)
        self.assertEqual(json.loads(prediction.raw_response), response)
        self.assertEqual(logs[0]["parsed_payload"]["decision"], answer)
        self.assertEqual(logs[0]["response"]["usage_metadata"]["usage"], response["usage"])

    def test_einfra_d3_flash_wire_request_and_usage(self):
        answer = {
            "type": "choice", "choice": "VERB", "confidence": 0.9,
            "probabilities": {"NOUN": 0.1, "VERB": 0.9},
        }
        client = Mock()
        client.post.return_value = {
            "object": "structured_decision",
            "model": "vllm-sr-d3-flash",
            "answers": {"classification": answer},
            "usage": {"input_tokens": 120, "output_tokens": 0},
        }
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=Mock(return_value=client))}):
            connector = ba.OpenAIConnector("test-key", "https://example.test/proxy/v1/", provider="e-infra")
        connector.decision_criteria = CRITERIA
        prediction, logs = ba.classify_example(
            connector=connector, example=ba.Example("1", "they", "run", "daily", truth="SECRET_TRUTH"),
            model="Vllm-sr-d3-flash", temperature=None, top_p=None, top_k=None,
            verbosity=None, service_tier=None, include_logprobs=False,
            reasoning_effort=None, thinking_level=None, effort=None,
            system_prompt="Which class?", enable_cot=False, include_explanation=False,
            prompt_layout="standard", few_shot_context=None,
            max_retries=1, retry_delay=0, prompt_log_detail="full",
        )

        request = logs[0]["request"]
        client.post.assert_called_once_with("https://example.test/proxy/v1/systemone", cast_to=Dict[str, Any], body=request)
        client.chat.completions.create.assert_not_called()
        self.assertEqual(set(request), {"model", "state", "questions"})
        self.assertEqual(request["model"], "vllm-sr-d3-flash")
        self.assertEqual(request["questions"], {"classification": {
            "type": "choice", "instructions": "Which class?", "criteria": CRITERIA,
        }})
        self.assertNotIn("SECRET_TRUTH", request["state"])
        self.assertEqual((prediction.label, prediction.confidence), ("VERB", 0.9))
        self.assertEqual(
            (prediction.prompt_tokens, prediction.completion_tokens, prediction.total_tokens), (120, 0, 120)
        )
        self.assertEqual(logs[0]["parsed_payload"]["decision"], answer)
        self.assertEqual(logs[0]["confidence_source"], "choice_probability")
        self.assertEqual(logs[0]["span_verification"], "unavailable")

    def test_decision_response_parsing_with_real_openai_sdk(self):
        try:
            import httpx
            from openai import OpenAI
        except ImportError:
            self.skipTest("OpenAI SDK and httpx are required for response parsing regression test")

        answer = {"type": "choice", "choice": "VERB",
                  "probabilities": {"NOUN": 0.1, "VERB": 0.9}}
        for provider, model, path in (
            ("e-infra", "vllm-sr-d3-flash", "/v1/systemone"),
            ("openrouter", "typesafe/jev-1.14", "/alpha/decisions"),
        ):
            with self.subTest(provider=provider):
                response = {"model": model, "answers": {"classification": answer},
                            "usage": {"input_tokens": 120, "output_tokens": 0}}
                requests = []

                def respond(request):
                    requests.append(request)
                    return httpx.Response(200, json=response)

                # Exercise the SDK's HTTP response decoder; mocking post() hides
                # failures caused by an unparameterized cast_to=dict.
                with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
                    with OpenAI(api_key="test-key", base_url="https://example.test/v1",
                                http_client=http_client, max_retries=0) as client:
                        with patch("openai.OpenAI", return_value=client):
                            connector = ba.OpenAIConnector(
                                "test-key", "https://example.test/v1", provider=provider)
                        request = ba.build_system_one_request(model, "run", {"questions": {
                            "classification": {"type": "choice", "instructions": "Which class?",
                                               "criteria": CRITERIA}}})
                        result = connector._complete_system_one(
                            ba.system_one_endpoint(provider, model, "https://example.test/v1"), request)

                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0].method, "POST")
                self.assertEqual(requests[0].url.path, path)
                self.assertEqual(json.loads(requests[0].content), request)
                self.assertEqual(json.loads(result.text), response)
                parsed = ba.parse_decision_answer(result.text, CRITERIA, ba.decision_model_name(model))
                self.assertEqual((parsed["label"], parsed["confidence"]), ("VERB", 0.9))
                self.assertEqual((result.prompt_tokens, result.completion_tokens, result.total_tokens),
                                 (120, 0, 120))
                self.assertEqual(result.usage_metadata, {"usage": response["usage"]})
                self.assertEqual(result.model_observed, model)

    def test_einfra_d3_flash_model_details_point_to_default_decision_endpoint(self):
        details = ba.build_run_model_details("e-infra", "Vllm-sr-d3-flash", None, None, None, None)
        self.assertEqual(details["model_for_requests"], "vllm-sr-d3-flash")
        self.assertEqual(details["decisions_endpoint"], "https://llm.ai.e-infra.cz/v1/systemone")
        self.assertNotIn("chat_completions_endpoint", details)
        self.assertEqual(ba.einfra_d3_api_base("https://chat.ai.e-infra.cz/api"), "https://llm.ai.e-infra.cz/v1")

    def test_bad_probability_is_rejected(self):
        for probs in ({"NOUN": 2, "VERB": -1}, {"NOUN": 0.4},
                      {"NOUN": 0.1, "VERB": 0.2}, {"NOUN": True, "VERB": 0},
                      {"NOUN": 0.7, "VERB": 0.289}, {"NOUN": 0.7, "VERB": 0.311},
                      {"NOUN": float("nan"), "VERB": 0.3},
                      {"NOUN": float("inf"), "VERB": 0.3}):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                ba.parse_jev_answer(json.dumps({"classification": {
                    "type": "choice", "choice": "NOUN", "probabilities": probs}}), CRITERIA)

    def test_probability_rounding_boundaries(self):
        for other_probability in (0.29, 0.3, 0.31):
            with self.subTest(other_probability=other_probability):
                answer = {"type": "choice", "choice": "NOUN",
                          "probabilities": {"NOUN": 0.7, "VERB": other_probability}}
                parsed = ba.parse_jev_answer(json.dumps({"classification": answer}), CRITERIA)
                self.assertEqual(parsed["confidence"], 0.7)
                self.assertEqual(parsed["decision"], answer)

    def test_invalid_answer_retries_then_falls_back_or_recovers(self):
        valid = {"type": "choice", "choice": "NOUN",
                 "probabilities": {"NOUN": 0.7, "VERB": 0.3}}
        invalid_answers = [
            {**valid, "probabilities": {"NOUN": 0.1, "VERB": 0.2}},
            {**valid, "choice": "UNKNOWN"},
            {"type": "choice", "choice": "NOUN"},
            {"type": "unknown"},
        ]
        for invalid in invalid_answers:
            for recover in (False, True):
                with self.subTest(invalid=invalid, recover=recover):
                    responses = [json.dumps({"classification": answer})
                                 for answer in (invalid, valid if recover else invalid)]
                    connector = SimpleNamespace(
                        decision_criteria=CRITERIA,
                        request_timeout_seconds=30.0,
                        complete=Mock(side_effect=[ba.CompletionResult(
                            text=raw, prompt_tokens=30, completion_tokens=10, total_tokens=40)
                            for raw in responses]))
                    prediction, logs = ba.classify_example(
                        connector=connector, example=ba.Example("671", "the", "cat", "sleeps"),
                        model="typesafe/jev-1.13.0", temperature=None, top_p=None, top_k=None,
                        verbosity=None, service_tier="standard", include_logprobs=False,
                        reasoning_effort=None, thinking_level=None, effort=None,
                        system_prompt="Which class?", enable_cot=False,
                        include_explanation=False, prompt_layout="standard", few_shot_context=None,
                        max_retries=2, retry_delay=0, prompt_log_detail="full")
                    self.assertEqual(connector.complete.call_count, 2)
                    self.assertEqual(len(logs), 2)
                    self.assertEqual(logs[0]["error_type"], "JevAnswerValidationError")
                    self.assertEqual(prediction.raw_response, responses[-1])
                    self.assertEqual(prediction.total_tokens, 40)
                    if recover:
                        self.assertEqual(prediction.label, "NOUN")
                        self.assertEqual(prediction.confidence, 0.7)
                    else:
                        self.assertEqual(prediction.label, "unclassified")
                        self.assertIsNone(prediction.confidence)
                        self.assertEqual(prediction.validator_status, "accepted_after_parse_error")
                        self.assertTrue(prediction.validator_reason)

    def test_load_params_restores_decision_settings_before_execution(self):
        config = {"system_prompt": "Which class?", "decision_criteria_b64": encoded(CRITERIA),
                  "input": ["example_input.csv"]}
        class StopBeforeExecution(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "metrics.json"
            for provider, model in (
                ("requesty", "typesafe/jev-1.13.0"),
                ("openrouter", "~typesafe/jev-latest"),
                ("e-infra", "vllm-sr-d3-flash"),
            ):
                with self.subTest(provider=provider):
                    source.write_text(json.dumps({
                        "run_config": dict(config, provider=provider, model=model),
                    }), encoding="utf-8")
                    with patch.object(ba, "ensure_data_layout", side_effect=StopBeforeExecution), \
                         patch.object(ba, "build_run_config_snapshot", wraps=ba.build_run_config_snapshot) as snapshot:
                        with self.assertRaises(StopBeforeExecution):
                            ba.main(["--load_params", str(source)])
                        args = snapshot.call_args.args[0]
                        self.assertTrue(args.no_explanation)
                        self.assertEqual(args.model, model)
                        self.assertEqual(ba.decode_decision_criteria(args.decision_criteria_b64), CRITERIA)
                        self.assertEqual(args.system_prompt, "Which class?")
                        self.assertEqual(args._run_config_snapshot["confidence_source"], "choice_probability")

    def test_config_recovers_criteria_and_confidence_source(self):
        args = argparse.Namespace(model="typesafe/jev-1.13.0", system_prompt="Which class?",
                                  decision_criteria_b64=encoded(CRITERIA))
        snapshot = ba.build_run_config_snapshot(args)
        self.assertEqual(snapshot["confidence_source"], "choice_probability")
        recovered = ba.normalize_resume_run_config(snapshot)
        self.assertEqual(ba.decode_decision_criteria(recovered["decision_criteria_b64"]), CRITERIA)


if __name__ == "__main__":
    unittest.main()
