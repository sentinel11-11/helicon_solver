import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from equilibrium_diagnostics import save_equilibrium, section_gaps

class EquilibriumDiagnosticsTests(unittest.TestCase):
    def config(self):
        return {
            "plasma":{"radius":.035,"length":.608,"profile":"parabolic",
                      "density_axial":{"model":"uniform"},
                      "magnetic_field":{"model":"plmm_assembly","solenoid":{"windings":[
                          {"first_turn_z_m":.008135,"turn_count":34,"turn_spacing_m":.00819},
                          {"first_turn_z_m":.321595,"turn_count":35,"turn_spacing_m":.00819},
                          {"first_turn_z_m":.812,"turn_count":7,"turn_spacing_m":.006}]}}},
            "domain":{"axial_buffer_after_m":.03},
            "grid":{"Nr":24,"Nz":80,"radial_extent":.0525,"pml_r":2,"pml_z":3},
            "antenna":{"z_position":.502,"length":.1},
            "scan":{"z_positions":[.25,.3,.35]},
            "output":{"dpi":40,"equilibrium_r_positions_m":[0,.01,.02,.03]}
        }

    def test_gap_coordinates_from_discrete_windings(self):
        g=section_gaps(self.config())
        np.testing.assert_allclose(g[0],[.278405,.321595],atol=1e-12)
        self.assertAlmostEqual(sum(g[0])/2,.3)
        self.assertEqual(len(g),2)

    def test_plot_and_export_use_actual_arrays(self):
        cfg=self.config()
        r=(np.arange(24)+.5)*.0525/24
        z=(np.arange(80)+.5)*.638/80
        br=np.broadcast_to(r[:,None]*.01,(24,80)).copy()
        bz=np.broadcast_to(.025+.002*np.cos(z[None,:]*20),(24,80)).copy()
        ne=1e18*np.maximum(0,1-(r[:,None]/.035)**2)*np.ones((1,80))
        # Deliberately impose a local density feature that is not in the
        # analytic config; export must use provided data, not recompute it.
        ne[0,38]*=1.5
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            meta=save_equilibrium(cfg,r,z,br,bz,ne,root)
            for name in ("equilibrium_overview.png","static_magnetic_field.png",
                         "equilibrium_profiles.csv","equilibrium_metadata.json"):
                self.assertGreater((root/name).stat().st_size,0)
            with (root/"equilibrium_profiles.csv").open(newline="",encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            data=[x for x in rows if x["profile"]=="axial"]
            self.assertEqual(len(data),4*80)
            for x in data:
                i=int(np.argmin(abs(r-float(x["r_m"]))))
                j=int(np.argmin(abs(z-float(x["z_m"]))))
                self.assertEqual(float(x["ne_m3"]),ne[i,j])
                self.assertEqual(float(x["B0_abs_T"]),np.hypot(br,bz)[i,j])
                self.assertEqual(int(x["physical_axial"]),int(z[j]<=.608))
            self.assertEqual(meta["grid"],[24,80])
            self.assertTrue(any(x["physical_axial"]=="0" for x in data))
            self.assertTrue(meta["density_is_prescribed"])

    def test_reject_inconsistent_array_grid(self):
        cfg=self.config()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                save_equilibrium(cfg,[.01,.02],[.01,.02],np.zeros((2,2)),
                                 np.zeros((2,2)),np.zeros((2,2)),d)
