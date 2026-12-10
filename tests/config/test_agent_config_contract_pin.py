"""Pin the portable agent-configuration schema's semantic descriptor.

This is not a metric behavior test. An intentional schema change needs a
coordinated update of consumers' pins and a separate integration check.
"""

import hashlib

import pytest
from google.protobuf import descriptor_pb2

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb

pytestmark = pytest.mark.unit

CONTRACT_SHA256 = "6f5863e63e32d466210c7323b1b248567b26827bd15c91b34c5a8d2c85db3674"


def _normalized_descriptor() -> descriptor_pb2.FileDescriptorProto:
    descriptor = descriptor_pb2.FileDescriptorProto.FromString(pb.DESCRIPTOR.serialized_pb)
    descriptor.ClearField("source_code_info")

    def normalize(message: descriptor_pb2.DescriptorProto) -> None:
        for field in message.field:
            if not field.HasField("json_name"):
                parts = field.name.split("_")
                field.json_name = parts[0] + "".join(part[:1].upper() + part[1:] for part in parts[1:])
        for nested in message.nested_type:
            normalize(nested)

    for message in descriptor.message_type:
        normalize(message)
    return descriptor


def test_agent_configuration_descriptor_contract() -> None:
    descriptor = _normalized_descriptor()
    assert hashlib.sha256(descriptor.SerializeToString(deterministic=True)).hexdigest() == CONTRACT_SHA256
