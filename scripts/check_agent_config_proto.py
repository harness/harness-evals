"""Check or regenerate the packaged agent-config protobuf binding."""

import argparse
from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/harness_evals/agent_config"
PROTO_ROOT = PACKAGE / "proto"
PROTO = Path("harness/ai/evals/config/v1alpha1/agent_evaluation_configuration.proto")
BINDING = PACKAGE / "agent_evaluation_configuration_pb2.py"
ORIGINAL_MODULE = b"harness.ai.evals.config.v1alpha1.agent_evaluation_configuration_pb2"
PACKAGE_MODULE = b"harness_evals.agent_config.agent_evaluation_configuration_pb2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the generated binding")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        run(
            [
                executable,
                "-m",
                "grpc_tools.protoc",
                f"-I{PROTO_ROOT}",
                f"--python_out={directory}",
                str(PROTO_ROOT / PROTO),
            ],
            check=True,
        )
        generated = (Path(directory) / PROTO.with_name(f"{PROTO.stem}_pb2.py")).read_bytes()
        if generated.count(ORIGINAL_MODULE) != 1:
            raise SystemExit("Generated protobuf module name changed; review the generation step")
        generated = generated.replace(ORIGINAL_MODULE, PACKAGE_MODULE)
        if args.write:
            BINDING.write_bytes(generated)
        elif generated != BINDING.read_bytes():
            raise SystemExit("Agent configuration protobuf binding is out of date; rerun with --write")
    print("Agent configuration protobuf binding matches its source")


if __name__ == "__main__":
    main()
