import unittest
from pathlib import Path

import yaml

from preflight import validate_project_config


class PreflightPhysicsAuditTests(unittest.TestCase):
    def test_preflight_reports_unresolved_parallel_dielectric_zero(self):
        config_path = Path(__file__).resolve().parents[1] / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        # This test targets the plasma audit, not the antenna's axial placement.
        config["antenna"]["z_position"] = 0.507
        config['wave']['frequency'] = 10e6
        config['wave']['frequencies'] = [10e6]
        config['plasma']['profile'] = 'parabolic'
        config['plasma']['magnetic_field']['magnets']['center_radius_m'] = 0.045
        report = validate_project_config(config)
        warnings = [message for message in report.warnings if "Re(P)=0 dielectric-zero transition" in message]
        self.assertEqual(len(warnings), 1)
        self.assertIn("10 MHz", warnings[0])
        self.assertIn("density scale length", warnings[0])
        self.assertTrue(any("axisymmetric (m=0) magnetic-field contribution cancels by symmetry" in item
                            for item in report.warnings))
        self.assertTrue(any("one scalar MagneticProbe transfer function" in item
                            for item in report.warnings))
        self.assertTrue(any("not a calibrated PLM-M feed current" in item
                            for item in report.warnings))
        self.assertTrue(any("local slice at solver.dispersion_z_m" in item
                            for item in report.warnings))
        self.assertTrue(any("axial point-dipole segment approximation is not validated" in item
                            for item in report.warnings))


if __name__ == "__main__":
    unittest.main()
