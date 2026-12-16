import numpy as np
from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.lateral import apply_steer_angle_limits_vm
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.tesla.auto_blinker import LEFT as BLINKER_LEFT, NONE as BLINKER_NONE, RIGHT as BLINKER_RIGHT
from opendbc.car.tesla.coop_steering import CoopSteering
from opendbc.car.tesla.teslacan import TeslaCAN
from opendbc.car.tesla.values import CarControllerParams, TeslaFlags
from opendbc.car.vehicle_model import VehicleModel


def get_safety_CP():
  # We use the TESLA_MODEL_Y platform for lateral limiting to match safety
  # A Model 3 at 40 m/s using the Model Y limits sees a <0.3% difference in max angle (from curvature factor)
  from opendbc.car.tesla.interface import CarInterface
  return CarInterface.get_non_essential_params("TESLA_MODEL_Y")


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.apply_angle_last = 0
    self.apply_angle_sent = 0
    self.lat_active = False
    self.coop_steering = CoopSteering()
    self.packer = CANPacker(dbc_names[Bus.party])
    self.tesla_can = TeslaCAN(CP, self.packer)

    # Vehicle model used for lateral limiting
    self.VM = VehicleModel(get_safety_CP())

  def update(self, CC, CS, now_nanos):
    actuators = CC.actuators
    can_sends = []

    # Wait until the override condition clears before steering.
    # Canceling is done on rising edge of CS.out.steeringDisengage and is handled generically with CC.cruiseControl.cancel
    # Tesla angle signals are filtered: do not start steering while the wheel turns fast, or the first command lags.
    self.lat_active = CC.latActive and not CS.out.steeringDisengage and (self.lat_active or abs(CS.out.steeringRateDeg) < 40.)
    lat_active = self.lat_active

    if self.frame % 2 == 0:
      # Angular rate limit based on speed
      self.apply_angle_last = apply_steer_angle_limits_vm(actuators.steeringAngleDeg, self.apply_angle_last, CS.out.vEgoRaw, CS.out.steeringAngleDeg,
                                                          lat_active, CarControllerParams, self.VM)

      # Cooperative steering: driver torque moves the sent angle
      self.apply_angle_sent = self.apply_angle_last
      if self.CP.flags & TeslaFlags.COOP_STEERING:
        self.apply_angle_sent = self.coop_steering.update(self.apply_angle_last, lat_active, CS.out, self.VM)

      can_sends.append(self.tesla_can.create_steering_control(self.apply_angle_sent, lat_active))

    if self.frame % 10 == 0:
      can_sends.append(self.tesla_can.create_steering_allowed())

    # Longitudinal control
    if self.CP.openpilotLongitudinalControl:
      if self.frame % 4 == 0:
        state = 13 if CC.cruiseControl.cancel else 4  # 4=ACC_ON, 13=ACC_CANCEL_GENERIC_SILENT
        # No positive acceleration while openpilot does not steer
        accel = float(np.clip(actuators.accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX if lat_active else 0.))
        cntr = (self.frame // 4) % 8
        can_sends.append(self.tesla_can.create_longitudinal_command(state, accel, cntr, CS.out.vEgo, CC.longActive, CS.cruise_override))

    else:
      # Increment counter so cancel is prioritized even without openpilot longitudinal
      if CC.cruiseControl.cancel:
        cntr = (CS.das_control["DAS_controlCounter"] + 1) % 8
        can_sends.append(self.tesla_can.create_longitudinal_command(13, 0, cntr, CS.out.vEgo, False, True))

    # Nav auto-blinkers (testing toggle AutoBlinkers)
    if self.CP.flags & TeslaFlags.AUTO_BLINKERS:
      want = BLINKER_NONE
      if CC.leftBlinker != CC.rightBlinker:
        want = BLINKER_LEFT if CC.leftBlinker else BLINKER_RIGHT
      can_sends.extend(CS.auto_blinker.control(want, CC.latActive))

    # TODO: HUD control
    new_actuators = actuators.as_builder()
    new_actuators.steeringAngleDeg = self.apply_angle_sent

    self.frame += 1
    return new_actuators, can_sends
