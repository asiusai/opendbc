import unittest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.teslacan import (BODY_CONTROLS_ADDR, TURN_INDICATOR_LEFT, TURN_INDICATOR_NONE, TURN_REASON_COMMANDED_LANE_CHANGE,
                                        TURN_REASON_NONE, body_controls_checksum, body_controls_valid)
from opendbc.car.tesla.values import CANBUS, CAR, TeslaFlags, TeslaSafetyFlags

DT_NS = 10_000_000


def plain(*frame):
  # card passes can_capnp_to_list() output: plain (address, dat, src) tuples, not CanData
  return frame


def stock_body_controls(counter: int) -> bytes:
  dat = bytearray(8)
  dat[0] = 0x01  # unrelated stock bits (headlights) must survive the patch
  dat[6] = (counter & 0x0F) << 4
  dat[7] = body_controls_checksum(dat)
  return bytes(dat)


class TestTeslaAutoBlinker(unittest.TestCase):
  def setUp(self):
    CP = CarInterface.get_params(CAR.TESLA_MODEL_3, gen_empty_fingerprint(), [], False, False, False)
    CP.flags |= TeslaFlags.AUTO_BLINKERS.value
    CP.safetyConfigs[0].safetyParam |= TeslaSafetyFlags.AUTO_BLINKERS.value
    self.CI = CarInterface(CP)
    self.t = 0
    self.counter = 0

  def _step(self, frames, left=False, latActive=True):
    self.t += DT_NS
    self.CI.update([(self.t, frames)])
    CC = structs.CarControl.new_message()
    CC.enabled = CC.latActive = latActive
    CC.leftBlinker = left
    _, sends = self.CI.apply(CC.as_reader(), self.t)
    return [s for s in sends if s[0] == BODY_CONTROLS_ADDR]

  def _run(self, steps, tuple_type, left=True):
    sent = []
    for i in range(steps):
      frames = []
      if i % 50 == 0:  # stock DAS_bodyControls at 2 Hz on the autopilot party bus
        self.counter += 1
        frames.append(tuple_type(BODY_CONTROLS_ADDR, stock_body_controls(self.counter), CANBUS.autopilot_party))
      sent += [(self.counter, s) for s in self._step(frames, left=left)]
    return sent

  def test_card_plain_tuples(self):
    sent = self._run(200, plain)
    self.assertEqual(len(sent), 4)  # one request per stock frame
    for stock_counter, (_, dat, bus) in sent:
      self.assertEqual(bus, CANBUS.party)
      self.assertTrue(body_controls_valid(dat))
      self.assertEqual(dat[1] & 0x07, TURN_INDICATOR_LEFT)
      self.assertEqual((dat[4] >> 1) & 0x1F, TURN_REASON_COMMANDED_LANE_CHANGE)
      self.assertEqual(dat[6] >> 4, (stock_counter + 1) & 0x0F)
      self.assertEqual(dat[0], 0x01)

  def test_can_data(self):
    self.assertEqual(len(self._run(200, CanData)), 4)

  def test_release_sends_none(self):
    self._run(100, plain)
    sent = self._run(100, plain, left=False)
    self.assertGreater(len(sent), 0)
    _, (_, dat, _) = sent[-1]
    self.assertEqual(dat[1] & 0x07, TURN_INDICATOR_NONE)
    self.assertEqual((dat[4] >> 1) & 0x1F, TURN_REASON_NONE)

  def test_no_stock_frame_no_tx(self):
    for _ in range(200):
      self.assertEqual(self._step([], left=True), [])


if __name__ == "__main__":
  unittest.main()
