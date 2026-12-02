# SPDX-License-Identifier: Apache-2.0
"""Restore single-turn TOWER development requests from hash-only camera archives.

This tool prepares model inputs. It does not call a model or score physical success.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

CAMERAS = ("left_back_camera", "right_front_camera", "left_wrist_camera", "back_wrist_camera")
VISIBLE_FIELDS = frozenset(
    ("robot_state", "task_command", "completed_phases", "recent_actions", "previous_command_result")
)
ROBOT_FIELDS = frozenset(
    (
        "simulation_time_s",
        "remaining_time_s",
        "arm_order",
        "coordinate_frame",
        "joint_encoder_rad",
        "gripper_width_m",
        "grasp_center_encoder_base_m",
        "gripper_orientation_encoder_base_rpy_deg",
    )
)


def restore_request(interaction: Path, expected_request_sha256: str) -> tuple[dict, dict]:
    """Verify the archive and return the original API payload with an input receipt."""
    inputs = {}

    def read(name):
        raw = (interaction / name).read_bytes()
        inputs[name] = hashlib.sha256(raw).hexdigest()
        return raw

    request_bytes = read("request.inspect.json")
    if inputs["request.inspect.json"] != expected_request_sha256:
        raise ValueError("Archived request digest differs from the pinned request")
    request = json.loads(request_bytes)
    visible = json.loads(read("input-state-command.json"))
    metadata = json.loads(read("metadata.json"))
    if set(visible) != VISIBLE_FIELDS or set(visible["robot_state"]) != ROBOT_FIELDS:
        raise ValueError("Archived observation fields differ from the RGB/proprioception contract")
    if metadata.get("input_allowlist_passed") is not True or set(metadata["images"]) != set(CAMERAS):
        raise ValueError("Missing camera or input-boundary receipt")
    messages = request["messages"]
    if len(messages) != 2 or [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Only the archived single-turn request format is supported")
    content = messages[1]["content"]
    if len(content) != 1 + 2 * len(CAMERAS) or content[0]["type"] != "text":
        raise ValueError("Expected one state and four labeled camera images")
    if json.loads(content[0]["text"]) != visible:
        raise ValueError("Request state differs from the separately recorded observation")
    if metadata.get("model") != request["model"]:
        raise ValueError("Model identity differs between request and metadata")
    if metadata["simulation_time_s"] != visible["robot_state"]["simulation_time_s"]:
        raise ValueError("Simulation time differs between request and metadata")
    for index, camera in enumerate(CAMERAS):
        label, part = content[1 + 2 * index : 3 + 2 * index]
        if label != {"type": "text", "text": "Robot camera: " + camera}:
            raise ValueError("Camera labels or order differ from the archived contract")
        if part.get("type") != "image_url" or set(part["image_url"]) != {"sha256"}:
            raise ValueError("Expected an image digest, not an external image address")
        raw = read(camera + ".png")
        digest = inputs[camera + ".png"]
        if digest != part["image_url"]["sha256"] or digest != metadata["images"][camera]:
            raise ValueError("Camera bytes differ from the request or metadata receipt")
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Archived camera is not a PNG")
        part["image_url"] = {"url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")}
    receipt = {
        "kind": "archived_request_restoration",
        "diagnostic_only": True,
        "formal_eligible": False,
        "physical_success_evaluated": False,
        "source": str(interaction.resolve()),
        "restoration_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": inputs,
        "model": request["model"],
        "simulation_time_s": metadata["simulation_time_s"],
    }
    return request, receipt


def export_request(interaction: Path, output: Path, expected_request_sha256: str) -> dict:
    """Create a new output directory after validation; never overwrite existing evidence."""
    if output.resolve().is_relative_to(interaction.resolve()):
        raise ValueError("Output must be outside the source interaction")
    request, receipt = restore_request(interaction, expected_request_sha256)
    payload = (json.dumps(request, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    receipt["request_sha256"] = hashlib.sha256(payload).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "request.json").open("xb") as stream:
        stream.write(payload)
    with (output / "receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interaction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-request-sha256", required=True)
    args = parser.parse_args()
    receipt = export_request(args.interaction, args.output, args.expected_request_sha256)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
