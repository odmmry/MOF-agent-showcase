import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mof_agent.thermal import (DescriptorError, NativeGeometryError, ThermalPredictor,
                               geometry, map_rac_name, number, require_features, symmetric_rac_input)


class ThermalContractTests(unittest.TestCase):
    def test_rac_retry_requires_a_single_ordered_symmetry_expanded_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            cif = Path(folder) / "symmetric.cif"
            cif.write_text("""data_example
_cell_length_a 10
_cell_length_b 12
_cell_length_c 14
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P -1'
loop_
_space_group_symop_operation_xyz
'x,y,z'
'-x,-y,-z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.13 0.2 0.27 1
O1 O 0.3 0.35 0.4 1
""")
            log = Path(folder) / "rac.log"
            traceback = 'File "/env/molSimplify/Classes/mol3D.py", line 3532, in getBondedAtomsSmart\n'
            error = "IndexError: index 2 is out of bounds for axis 0 with size 2\n"
            log.write_text(traceback + error)
            self.assertEqual(len(symmetric_rac_input(cif, log)), 4)
            log.write_text(traceback + error.replace("size 2", "size 1"))
            self.assertIsNone(symmetric_rac_input(cif, log))
            log.write_text(error)
            self.assertIsNone(symmetric_rac_input(cif, log))
            log.write_text(traceback + error)
            cif.write_text(cif.read_text().replace("0.3 0.35 0.4 1", "0.3 0.35 0.4 0.5"))
            self.assertIsNone(symmetric_rac_input(cif, log))

    def test_native_algorithm_failure_is_not_treated_as_a_cif_format_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); cif = root / "input.cif"; cif.write_text("fixture")
            model = ThermalPredictor.__new__(ThermalPredictor)
            model.runtime, model.names = root, []
            model.manifest = {"revision": "fixture", "zeopp_source": {}}
            with patch("mof_agent.thermal.geometry", side_effect=NativeGeometryError("pd", -6)), \
                    patch("mof_agent.cif_native.native_cif_text") as serialize:
                result = model.predict(cif, root / "result")
            serialize.assert_not_called()
            self.assertEqual(result["status"], "failed")
            self.assertNotIn("thermal_stability_C", result)
            self.assertIn("returncode=-6", result["error"])
            self.assertEqual(result["geometry_random_policy"]["name"], "platform-native")

    def test_missing_or_nonfinite_features_cannot_be_silently_imputed(self):
        for features in [{"a": 1.0}, {"a": 1.0, "b": float("nan")}]:
            with self.assertRaises(DescriptorError):
                require_features(features, ["a", "b"])

    def test_failed_external_command_is_preserved_and_stops_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("mof_agent.thermal.subprocess.run", return_value=subprocess.CompletedProcess([], -6)):
                with self.assertRaisesRegex(DescriptorError, "returncode=-6"):
                    geometry(Path("network"), Path("fixture.cif"), root)
            self.assertEqual(json.loads((root / "geometry_commands.json").read_text())[0]["returncode"], -6)

    def test_voronoi_check_is_reported_only_for_the_terminal_abort_signature(self):
        failure = ("Volume check:\n  Total domain volume  = 2440.373243\n"
                   "  Total Voronoi volume = 222096.624516\nExiting...\nNOTICE: calling abort()\n")
        for trailing in ("", "Some unrelated diagnostics\n"):
            with self.subTest(trailing=trailing), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)

                def aborted(args, stdout, **kwargs):
                    stdout.write(failure + trailing)
                    return subprocess.CompletedProcess(args, -6)

                with patch("mof_agent.thermal.subprocess.run", side_effect=aborted):
                    with self.assertRaises(NativeGeometryError) as error:
                        geometry(Path("network"), Path("fixture.cif"), root)
                self.assertEqual(error.exception.phase, "pd")
                self.assertEqual(error.exception.volume_check, None if trailing else
                    {"domain_volume_A3": 2440.373243, "voronoi_volume_A3": 222096.624516})

    def test_zero_exit_with_empty_output_also_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("mof_agent.thermal.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
                with self.assertRaises(DescriptorError):
                    geometry(Path("network"), Path("fixture.cif"), Path(folder))

    def test_numeric_parser_handles_units_and_rejects_absent_fields(self):
        self.assertEqual(number("ASA_m^2/g: 1.23e+3 NASA_m^2/g: 9", "ASA_m^2/g"), 1230)
        with self.assertRaises(DescriptorError):
            number("Density: nan", "Density")
        with self.assertRaises(DescriptorError):
            number("NASA_m^2/g: 123", "ASA_m^2/g")

    def test_rac_component_scopes_keep_their_meanings(self):
        self.assertEqual(map_rac_name("f-sbu-chi-0"), "f-chi-0-all")
        self.assertEqual(map_rac_name("f-link-chi-0"), "f-lig-chi-0")
        self.assertEqual(map_rac_name("D_lc-I-3"), "D_lc-I-3-all")
        self.assertEqual(map_rac_name("D_lc-I-3-all"), "D_lc-I-3-all")


if __name__ == "__main__":
    unittest.main()
