# SPDX-License-Identifier: Apache-2.0
"""Archived camera requests retain their inputs and reject inconsistent evidence."""

import base64
import hashlib
import json

import pytest

from scripts.environments.inference.tower_archive import CAMERAS, export_request, restore_request

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=")


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    state = {
        "robot_state": {
            "simulation_time_s": 30.4,
            "remaining_time_s": 29.6,
            "arm_order": ["left", "back"],
            "coordinate_frame": "encoder_arm_base",
            "joint_encoder_rad": [[0] * 7, [0] * 7],
            "gripper_width_m": [0.1, 0.05884],
            "grasp_center_encoder_base_m": [[0, 0, 0], [0, 0, 0]],
            "gripper_orientation_encoder_base_rpy_deg": [[0, 0, 0], [0, 0, 0]],
        },
        "task_command": "Move the blocks",
        "completed_phases": ["back_lift"],
        "recent_actions": [],
        "previous_command_result": {"status": "rejected_no_motion"},
    }
    digest = hashlib.sha256(PNG).hexdigest()
    content = [{"type": "text", "text": json.dumps(state)}]
    for camera in CAMERAS:
        (folder / (camera + ".png")).write_bytes(PNG)
        content += [
            {"type": "text", "text": "Robot camera: " + camera},
            {"type": "image_url", "image_url": {"sha256": digest}},
        ]
    request = {
        "model": "test-model",
        "messages": [{"role": "system", "content": "Original instructions"}, {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 1024,
    }
    (folder / "request.inspect.json").write_text(json.dumps(request))
    (folder / "input-state-command.json").write_text(json.dumps(state))
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                "images": dict.fromkeys(CAMERAS, digest),
                "input_allowlist_passed": True,
                "simulation_time_s": 30.4,
                "model": "test-model",
            }
        )
    )
    return folder, hashlib.sha256((folder / "request.inspect.json").read_bytes()).hexdigest(), request


def test_restored_payload_keeps_text_sampling_and_image_bytes(archive):
    folder, digest, original = archive
    restored, receipt = restore_request(folder, digest)
    assert restored["messages"][0] == original["messages"][0]
    assert restored["messages"][1]["content"][0] == original["messages"][1]["content"][0]
    assert restored["temperature"] == 0
    assert restored["max_tokens"] == 1024
    assert restored["model"] == "test-model"
    for index in range(4):
        data_url = restored["messages"][1]["content"][2 + 2 * index]["image_url"]["url"]
        assert base64.b64decode(data_url.split(",", 1)[1]) == PNG
    assert receipt["formal_eligible"] is False
    assert receipt["physical_success_evaluated"] is False


def test_changed_camera_bytes_fail_before_output_creation(archive, tmp_path):
    folder, digest, _ = archive
    (folder / "left_wrist_camera.png").write_bytes(PNG + b"changed")
    output = tmp_path / "restored"
    with pytest.raises(ValueError, match="Camera bytes differ"):
        export_request(folder, output, digest)
    assert not output.exists()


def test_changed_request_is_rejected_by_external_pin(archive):
    folder, digest, original = archive
    original["messages"][0]["content"] = "Changed instructions"
    (folder / "request.inspect.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="pinned request"):
        restore_request(folder, digest)


def test_camera_relabeling_is_not_silently_accepted(archive):
    folder, _, original = archive
    original["messages"][1]["content"][1]["text"] = "Robot camera: back_wrist_camera"
    raw = json.dumps(original).encode()
    (folder / "request.inspect.json").write_bytes(raw)
    with pytest.raises(ValueError, match="Camera labels or order"):
        restore_request(folder, hashlib.sha256(raw).hexdigest())


def test_state_disagreement_is_rejected(archive):
    folder, digest, _ = archive
    path = folder / "input-state-command.json"
    state = json.loads(path.read_text())
    state["robot_state"]["gripper_width_m"] = [0.0, 0.0]
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="separately recorded"):
        restore_request(folder, digest)


def test_metadata_cannot_claim_another_model(archive):
    folder, digest, _ = archive
    path = folder / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["model"] = "different-model"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Model identity differs"):
        restore_request(folder, digest)


def test_existing_outputs_and_source_directory_are_preserved(archive, tmp_path):
    folder, digest, _ = archive
    output = tmp_path / "restored"
    export_request(folder, output, digest)
    before = (output / "request.json").read_bytes()
    with pytest.raises(FileExistsError):
        export_request(folder, output, digest)
    assert (output / "request.json").read_bytes() == before
    with pytest.raises(ValueError, match="outside the source"):
        export_request(folder, folder / "new", digest)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
