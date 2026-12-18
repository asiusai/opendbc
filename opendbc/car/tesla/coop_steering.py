"""
Tesla cooperative steering: driver torque moves the commanded steering angle.

Port of the sunnypilot cooperative steering by dzid26 (dzid26/opendbc, branch vtb, 19b4ff27).
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors. MIT License.

The car controller sends LANE_KEEP_ASSIST with it: the EPS then lets the driver wind the wheel down without a snap back.
The output goes through the same angle limits as the Panda safety.
"""
import math
import numpy as np

from opendbc.car import DT_CTRL, rate_limit, structs
from opendbc.car.lateral import apply_steer_angle_limits_vm
from opendbc.car.tesla.values import CarControllerParams
from opendbc.car.vehicle_model import VehicleModel

DT_LAT_CTRL = DT_CTRL * CarControllerParams.STEER_STEP

# Steering acceleration limit at engagement
STEER_RESUME_RATE_LIMIT_RAMP_RATE = 300  # deg/s^2

# Driver torque range for the override
STEER_OVERRIDE_MIN_TORQUE = 0.5  # Nm, deadzone for steering bias and noise
STEER_OVERRIDE_MAX_TORQUE = 2.5  # Nm, about the torque where the EPS disengages (handsOnLevel 3)
STEER_OVERRIDE_TORQUE_RANGE = STEER_OVERRIDE_MAX_TORQUE - STEER_OVERRIDE_MIN_TORQUE

# Lateral acceleration at full override torque. The steering gets stiffer as speed goes up.
STEER_OVERRIDE_MAX_LAT_ACCEL = 2.0  # m/s^2
STEER_OVERRIDE_TARGET_ANGLE_MAX = CarControllerParams.ANGLE_LIMITS.STEER_ANGLE_MAX  # deg

# Override angle rate per unit of torque
STEER_OVERRIDE_DELTA_GAIN_LIMIT = 125  # deg/s/Nm
STEER_OVERRIDE_DELTA_GAIN_LIMIT_MAX = CarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE / DT_LAT_CTRL / STEER_OVERRIDE_TORQUE_RANGE


def apply_bounds(signal: float, limit: float) -> float:
  return float(np.clip(signal, -limit, limit))


def apply_deadzone(signal: float, deadzone: float) -> float:
  return signal - apply_bounds(signal, deadzone)


def get_override_torque_to_angle(v_ego: float, VM: VehicleModel) -> float:
  """Steering angle per Nm of driver torque (lateral acceleration is linear in angle)."""
  curvature = STEER_OVERRIDE_MAX_LAT_ACCEL / (max(1., v_ego) ** 2)
  angle = math.degrees(VM.get_steer_from_curvature(curvature, v_ego, 0))
  return apply_bounds(angle, STEER_OVERRIDE_TARGET_ANGLE_MAX) / STEER_OVERRIDE_TORQUE_RANGE


def calc_override_angle_delta_limit(torque: float, gain_limit: float) -> float:
  """Angle step limit for one steering frame."""
  return torque * min(gain_limit, STEER_OVERRIDE_DELTA_GAIN_LIMIT_MAX) * DT_LAT_CTRL


class SteerRateLimiter:
  def __init__(self):
    self._last = 0.0

  def reset(self, angle: float) -> None:
    self._last = angle

  def update(self, angle: float, angle_delta_lim: float) -> float:
    self._last = rate_limit(angle, self._last, -angle_delta_lim, angle_delta_lim)
    return self._last


class CoopSteering:
  def __init__(self):
    self.apply_angle_last = 0.
    self.apply_angle_sat_last = 0.
    self.angle_override = 0.
    self.resume_rate_limiter_delta = SteerRateLimiter()
    self.resume_rate_limiter = SteerRateLimiter()

  def reset(self, apply_angle: float) -> None:
    self.apply_angle_last = apply_angle
    self.apply_angle_sat_last = apply_angle
    self.angle_override = 0.

  def update_override_angle(self, apply_angle_delta: float, driver_torque: float, v_ego: float, VM: VehicleModel) -> float:
    """Move the override angle toward the driver torque target, with torque-based rate limits."""
    driver_torque = apply_deadzone(driver_torque, STEER_OVERRIDE_MIN_TORQUE)
    torque_to_angle = get_override_torque_to_angle(v_ego, VM)
    target_error = driver_torque * torque_to_angle - self.angle_override

    # Torque that holds the present override angle. It sets the rate toward the target and back to center.
    holding_torque = self.angle_override / torque_to_angle if abs(v_ego) > 0.1 else 0.
    hold_torque_delta = abs(driver_torque - holding_torque)

    delta_limit_away = calc_override_angle_delta_limit(hold_torque_delta, STEER_OVERRIDE_DELTA_GAIN_LIMIT)
    delta_limit_center = calc_override_angle_delta_limit(hold_torque_delta, STEER_OVERRIDE_DELTA_GAIN_LIMIT_MAX)
    down_step = delta_limit_center if self.angle_override > 0 else delta_limit_away
    up_step = delta_limit_center if self.angle_override < 0 else delta_limit_away
    angle_override_delta = float(np.clip(target_error, -down_step, up_step))

    # Subtract the same-direction step that the planned angle already makes
    if angle_override_delta * apply_angle_delta > 0:
      angle_override_delta -= apply_bounds(apply_angle_delta, abs(angle_override_delta))

    self.angle_override += angle_override_delta
    return self.angle_override

  def unwind_override_angle(self, sat_error: float) -> None:
    """Anti-windup after the final angle limit."""
    if self.angle_override * sat_error > 0:
      self.angle_override -= apply_bounds(sat_error, abs(self.angle_override))

  def resume_rate_limit(self, lat_active: bool, apply_angle: float) -> float:
    """Limit steering-wheel acceleration at engagement."""
    if not lat_active:
      self.resume_rate_limiter_delta.reset(0.)
      self.resume_rate_limiter.reset(apply_angle)
      return apply_angle

    angle_delta_lim = self.resume_rate_limiter_delta.update(CarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE,
                                                            STEER_RESUME_RATE_LIMIT_RAMP_RATE * DT_LAT_CTRL ** 2)
    return self.resume_rate_limiter.update(apply_angle, angle_delta_lim)

  def update(self, apply_angle: float, lat_active: bool, CS: structs.CarState, VM: VehicleModel) -> float:
    """Return the angle to send. apply_angle is the planned angle after the standard limits."""
    apply_angle = self.resume_rate_limit(lat_active, apply_angle)

    if not lat_active:
      self.reset(apply_angle)
      return apply_angle

    apply_angle_delta = apply_angle - self.apply_angle_last
    self.apply_angle_last = apply_angle
    apply_angle += self.update_override_angle(apply_angle_delta, CS.steeringTorque, CS.vEgo, VM)

    # Final limit, the same as the Panda safety
    self.apply_angle_sat_last = apply_steer_angle_limits_vm(apply_angle, self.apply_angle_sat_last, CS.vEgoRaw,
                                                            CS.steeringAngleDeg, lat_active, CarControllerParams, VM)
    self.unwind_override_angle(apply_angle - self.apply_angle_sat_last)
    return self.apply_angle_sat_last
