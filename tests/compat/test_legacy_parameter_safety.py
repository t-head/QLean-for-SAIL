# Copyright (c) 2025-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""In-repository parameter and access-order regression; it does not replace scale parsing, the CLI or a bit-exact model comparison."""

from copy import deepcopy
import fnmatch
import importlib.util
from pathlib import Path
import unittest


# Markers are optional so these files also run under plain unittest.
try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = [pytest.mark.unit, pytest.mark.cpu]


def load_rules():
    path = Path(__file__).resolve().parents[2] / "src/qlean/core/legacy_rules.py"
    spec = importlib.util.spec_from_file_location("legacy_parameter_safety_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LegacyParameterSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules()

    def test_fp8_stage_parameters_are_independent_and_inputs_unchanged(self):
        dequant = {"scheme": "W8A8", "ignore": [], "targets": ["Linear"]}
        quant = {"scheme": "W8A8", "ignore": ["lm_head", "re:model\\.layers\\.0\\..*"]}
        before = deepcopy((dequant, quant))
        params = self.rules.normalize_fp8_chain_params(dequant, quant)
        self.assertEqual(params["dequantModifier"], {"ignore": []})
        self.assertEqual(params["fp8BasedDay0Modifier"], quant)
        self.assertEqual((dequant, quant), before)
        params["fp8BasedDay0Modifier"]["ignore"].append("other")
        self.assertEqual((dequant, quant), before)

    def test_fp8_default_only_and_two_stage_ignore_are_not_merged(self):
        quant = {"scheme": "W8A8"}
        cases = [{"ignore": ["lm_head"]}, {"ignore": None}, {"scheme": "MXFP4"},
                 {"targets": ["Other"]}, {"rotation": None}, {"unknown": 1},
                 {"num_calibration_steps": 1}, []]
        for dequant in cases:
            with self.subTest(dequant=dequant), self.assertRaises(ValueError):
                self.rules.normalize_fp8_chain_params(dequant, quant)

    def test_invalid_quant_parameters_fail_before_source_processing(self):
        cases = [{}, {"scheme": None}, {"scheme": "INT8_W8A8"},
                 {"scheme": "W8A8", "ignore": "lm_head"},
                 {"scheme": "W8A8", "ignore": [""]},
                 {"scheme": "W8A8", "ignore": ["re:["]},
                 {"scheme": "W8A8", "config_groups": {}},
                 {"scheme": "W8A8", "targets": "Linear"},
                 {"scheme": "W8A8", "unknown": 1}]
        for quant in cases:
            with self.subTest(quant=quant), self.assertRaises(ValueError):
                self.rules.normalize_fp8_chain_params({}, quant)

    def test_literal_glob_does_not_expand_real_tensor_metacharacters(self):
        for name in ("model.[0].weight", "model.*.weight", "model.?.weight", "re:model.weight"):
            with self.subTest(name=name):
                pattern = self.rules.literal_glob(name)
                self.assertFalse(pattern.startswith("re:"))
                self.assertTrue(fnmatch.fnmatchcase(name, pattern))
                self.assertFalse(fnmatch.fnmatchcase(name.replace("weight", "weights"), pattern))


if __name__ == "__main__":
    unittest.main()
