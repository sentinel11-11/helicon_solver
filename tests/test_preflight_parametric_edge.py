import unittest
from pathlib import Path

import yaml

from preflight import validate_project_config


class PreflightParametricEdgeTests(unittest.TestCase):
    def load_config(self):
        path = Path(__file__).resolve().parents[1] / "config.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        # Keep this test focused on the radial edge; move the provisional
        # antenna source 1 mm inside the axial boundary for preflight validation.
        config["antenna"]["z_position"] = 0.507
        return config

    def test_parametric_edge_is_explicitly_unmeasured_and_thermal_scales_are_reported(self):
        config = self.load_config()
        config["plasma"]["profile"] = "parabolic_exponential_edge"
        config["plasma"]["edge_scale_length_m"] = 1.0e-3
        report = validate_project_config(config)
        self.assertTrue(any("unmeasured sensitivity parameter" in item for item in report.warnings))
        self.assertTrue(any("Debye length" in item and "local and cold" in item
                            for item in report.warnings))

    def test_edge_scale_is_required_for_parametric_profile(self):
        config = self.load_config()
        config["plasma"]["profile"] = "parabolic_exponential_edge"
        config["plasma"].pop("edge_scale_length_m", None)
        with self.assertRaisesRegex(ValueError, "edge_scale_length_m is required"):
            validate_project_config(config)


if __name__ == "__main__":
    unittest.main()
