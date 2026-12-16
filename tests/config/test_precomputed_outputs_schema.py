from __future__ import annotations

import pytest
from google.protobuf import json_format

from harness_evals.agent_config import AgentConfigError, decode_agent_configuration
from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb

pytestmark = pytest.mark.unit

_OUTPUTS = {
    "datasets": [
        {
            "datasetRef": "support-questions",
            "outputsByItemId": {"case-1": {"text": "Reset it"}, "case-2": {"text": "Contact billing", "n": 2}},
        },
        {"datasetRef": "adversarial", "outputsByItemId": {"case-1": {"text": "No"}}},
    ]
}


def _agent_file(agent: dict) -> dict:
    return {"apiVersion": "harness.ai/evals/v1alpha1", "kind": "AgentEvaluationConfiguration", "agent": agent}


def test_precomputed_agent_round_trips_through_json() -> None:
    msg = json_format.ParseDict(_OUTPUTS, pb.PrecomputedAgent())

    assert [d.dataset_ref for d in msg.datasets] == ["support-questions", "adversarial"]
    assert msg.datasets[0].outputs_by_item_id["case-2"]["text"] == "Contact billing"
    assert json_format.MessageToDict(msg) == _OUTPUTS


def test_precomputed_output_must_be_an_object() -> None:
    bad = {"datasets": [{"datasetRef": "d", "outputsByItemId": {"case-1": "plain text"}}]}

    with pytest.raises(json_format.ParseError):
        json_format.ParseDict(bad, pb.PrecomputedAgent())


def test_agent_file_can_carry_a_precomputed_agent() -> None:
    cfg = decode_agent_configuration(_agent_file({"identifier": "a", "name": "A", "precomputed": _OUTPUTS}))

    assert cfg.agent.HasField("precomputed")
    assert not cfg.agent.HasField("request")
    assert cfg.agent.precomputed.datasets[1].dataset_ref == "adversarial"


def test_live_agent_has_no_precomputed_field() -> None:
    cfg = decode_agent_configuration(
        _agent_file({"identifier": "a", "name": "A", "request": {"method": "POST"}, "response": {"path": "$.text"}})
    )

    assert not cfg.agent.HasField("precomputed")


def test_precomputed_output_in_an_agent_file_must_be_an_object() -> None:
    bad = {"datasets": [{"datasetRef": "d", "outputsByItemId": {"case-1": "plain text"}}]}

    with pytest.raises(AgentConfigError):
        decode_agent_configuration(_agent_file({"identifier": "a", "name": "A", "precomputed": bad}))
