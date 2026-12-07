import unittest
from pathlib import Path

import yaml

from preflight import validate_project_config


class PreflightPhysicsAuditTests(unittest.TestCase):
    def test_preflight_reports_unresolved_parallel_dielectric_zero(self):
        config_path = Path(__file__).resolve().parents[1] / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        report = validate_project_config(config)
        warnings = [message for message in report.warnings if "Re(P)=0 dielectric-zero transition" in message]
        self.assertEqual(len(warnings), 1)
        self.assertIn("10 MHz", warnings[0])
        self.assertIn("density scale length", warnings[0])


if __name__ == "__main__":
    unittest.main()
