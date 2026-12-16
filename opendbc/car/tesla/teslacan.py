from opendbc.car import DT_CTRL
from opendbc.car.can_definitions import CanData
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.tesla.values import CANBUS, CarControllerParams

BODY_CONTROLS_ADDR = 0x3E9
VCFRONT_LIGHTING_ADDR = 0x3F5

TURN_INDICATOR_NONE = 0
TURN_INDICATOR_LEFT = 1
TURN_INDICATOR_RIGHT = 2
TURN_INDICATOR_CANCEL = 3

TURN_REASON_NONE = 0
TURN_REASON_COMMANDED_LANE_CHANGE = 8
TURN_REASON_INTERSECTION = 9
TURN_REASON_CANCEL_MANUAL_BLINKER = 15


def body_controls_checksum(dat: bytes | bytearray) -> int:
  return ((BODY_CONTROLS_ADDR & 0xFF) + (BODY_CONTROLS_ADDR >> 8) + sum(dat[:7])) & 0xFF


def body_controls_valid(dat: bytes | bytearray) -> bool:
  return len(dat) == 8 and dat[7] == body_controls_checksum(dat)


def create_body_controls(bus: int, stock_dat: bytes, request: int, reason: int) -> CanData:
  """Copy the latest stock DAS_bodyControls (0x3E9) frame and patch only turn indicator request, reason, counter, and checksum."""
  assert len(stock_dat) == 8 and 0 <= request <= 3 and 0 <= reason <= 31
  dat = bytearray(stock_dat)
  dat[1] = (dat[1] & 0xF8) | request
  dat[4] = (dat[4] & 0xC1) | (reason << 1)
  dat[6] = (dat[6] & 0x0F) | ((((stock_dat[6] >> 4) + 1) & 0x0F) << 4)
  dat[7] = body_controls_checksum(dat)
  return CanData(BODY_CONTROLS_ADDR, bytes(dat), bus)


class TeslaCAN:
  def __init__(self, CP, packer):
    self.CP = CP
    self.packer = packer
    self.jerk_max = 0.

  def create_steering_control(self, angle, enabled):
    values = {
      "DAS_steeringAngleRequest": -angle,
      "DAS_steeringHapticRequest": 0,
      "DAS_steeringControlType": 1 if enabled else 0,  # ANGLE_CONTROL
    }

    return self.packer.make_can_msg("DAS_steeringControl", CANBUS.party, values)

  def create_longitudinal_command(self, acc_state, accel, counter, v_ego, active, cruise_override):
    set_speed = min(max(v_ego + accel, 0) * CV.MS_TO_KPH, 400)

    # Ramp the maximum jerk up from 0 after a gas override: this stops the jerk after the driver releases the pedal (sent at 25 Hz)
    self.jerk_max = 0. if cruise_override else min(self.jerk_max + CarControllerParams.JERK_RATE_UP * DT_CTRL * 4, CarControllerParams.JERK_LIMIT_MAX)

    values = {
      "DAS_setSpeed": set_speed,
      "DAS_accState": acc_state,
      "DAS_aebEvent": 0,
      "DAS_jerkMin": CarControllerParams.JERK_LIMIT_MIN,
      "DAS_jerkMax": self.jerk_max,
      "DAS_accelMin": accel,
      "DAS_accelMax": max(accel, 0),
      "DAS_controlCounter": counter,
    }
    return self.packer.make_can_msg("DAS_control", CANBUS.party, values)

  def create_steering_allowed(self):
    values = {
      "APS_eacAllow": 1,
    }

    return self.packer.make_can_msg("APS_eacMonitor", CANBUS.party, values)


def tesla_checksum(address: int, sig, d: bytearray) -> int:
  checksum = (address & 0xFF) + ((address >> 8) & 0xFF)
  checksum_byte = sig.start_bit // 8
  for i in range(len(d)):
    if i != checksum_byte:
      checksum += d[i]
  return checksum & 0xFF
