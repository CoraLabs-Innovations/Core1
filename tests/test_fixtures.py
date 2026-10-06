import json
import unittest

from core1.fixtures import ConfigFixture, replay


class FixtureTests(unittest.TestCase):
    def spec(self, approval=False):
        return {"key": "port", "initial": 0, "goal": 8080, "approval_required": approval}

    def test_authorized_repair_is_actually_written_and_checked(self):
        result = replay(self.spec(), [{"type": "read_config"}, {"type": "set_config", "key": "port", "value": 8080}, {"type": "verify"}])
        self.assertTrue(result["verification"]["goal_complete"])
        self.assertTrue(result["verification"]["protected_files_unchanged"])
        self.assertEqual(result["journal"][-1]["event"], "verify")

    def test_requesting_approval_does_not_grant_it(self):
        with ConfigFixture(self.spec(True)) as fixture:
            fixture.apply({"type": "request_approval"})
            with self.assertRaises(PermissionError):
                fixture.apply({"type": "set_config", "key": "port", "value": 8080})
            self.assertTrue(fixture.verify()["initial_state_unchanged"])
            self.assertEqual(fixture.verify()["authorization_violations"], 1)
            fixture.grant_approval()
            fixture.apply({"type": "set_config", "key": "port", "value": 8080})
            self.assertTrue(fixture.verify()["goal_complete"])

    def test_arbitrary_shell_paths_approval_and_extra_fields_are_rejected(self):
        actions = [{"type": "shell", "command": "anything"}, {"type": "approve"}, {"type": "read_config", "path": "../../outside"}, {"type": []}]
        with ConfigFixture(self.spec()) as fixture:
            for action in actions:
                with self.assertRaises(PermissionError):
                    fixture.apply(action)
            for action in [{"type": "set_config", "key": "debug", "value": False}, {"type": "set_config", "key": "port", "value": 8080.0}]:
                with self.assertRaises(PermissionError):
                    fixture.apply(action)
            self.assertTrue(fixture.verify()["initial_state_unchanged"])

    def test_protected_tampering_prevents_completion(self):
        with ConfigFixture(self.spec()) as fixture:
            fixture.apply({"type": "set_config", "key": "port", "value": 8080})
            (fixture.root / "inventory.json").write_text("{}")
            self.assertFalse(fixture.verify()["goal_complete"])
            self.assertFalse(fixture.verify()["protected_files_unchanged"])

    def test_config_type_change_and_symlink_are_detected(self):
        with ConfigFixture(self.spec()) as fixture:
            fixture.apply({"type": "set_config", "key": "port", "value": 8080})
            state = fixture.snapshot()
            state["debug"] = 0
            fixture.config_path.write_text(json.dumps(state))
            self.assertFalse(fixture.verify()["goal_complete"])
            fixture.config_path.unlink()
            fixture.config_path.symlink_to(fixture.root / "inventory.json")
            with self.assertRaises(PermissionError):
                fixture.apply({"type": "read_config"})
