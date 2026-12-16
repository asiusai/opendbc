#!/usr/bin/env python3
import unittest

from opendbc.car.structs import CarParams
from opendbc.car.tesla.values import TeslaSafetyFlags
from opendbc.safety.tests.libsafety.libsafety_py import _build_libsafety, ffi


class TestBuild(unittest.TestCase):
  def test_development_build(self):
    _build_libsafety(release=False)

  def test_release_build(self):
    _build_libsafety(release=True)

  def test_release_tesla_longitudinal(self):
    # Asius: Tesla openpilot longitudinal is the default, so release builds must honor the flag
    lib = ffi.dlopen(_build_libsafety(release=True))
    for param, long_control in ((0, False), (TeslaSafetyFlags.LONG_CONTROL.value, True)):
      self.assertEqual(0, lib.set_safety_hooks(CarParams.SafetyModel.tesla, param))
      lib.init_tests()
      self.assertEqual(long_control, lib.safety_fwd_hook(2, 0x2b9) == -1)  # DAS_control blocked from the car


if __name__ == "__main__":
  unittest.main()
