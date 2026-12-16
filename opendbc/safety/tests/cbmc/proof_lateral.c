#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_dist_to_meas_and_rt_limits(void) {
  const int MAX_RATE_UP = 15;
  const int MAX_RATE_DOWN = 25;
  const int MAX_ERROR = 350;
  const int MAX_RT_DELTA = 450;

  int val = nondet_int();
  int val_last = nondet_int();
  __CPROVER_assume(val >= -50000 && val <= 50000);
  __CPROVER_assume(val_last >= -50000 && val_last <= 50000);
  struct sample_t meas = nondet_valid_sample(-50000, 50000);

  bool viol = dist_to_meas_check(val, val_last, &meas, MAX_RATE_UP, MAX_RATE_DOWN, MAX_ERROR);
  if (!viol) {
    // Never exceeds rate-up away from zero
    __CPROVER_assert(val <= safety_max_int(val_last, 0) + MAX_RATE_UP, "upper rate-up limit enforced");
    __CPROVER_assert(val >= safety_min_int(val_last, 0) - MAX_RATE_UP, "lower rate-up limit enforced");

    // If previous command exceeded measured + error, command must move toward 0 by at least MAX_RATE_DOWN
    int highest_meas = safety_max_int(meas.max, 0) + MAX_ERROR;
    int lowest_meas = safety_min_int(meas.min, 0) - MAX_ERROR;
    if (val_last - MAX_RATE_DOWN > highest_meas) {
      __CPROVER_assert(val <= val_last - MAX_RATE_DOWN, "must wind down when above measured upper band");
    } else {
      __CPROVER_assert(val <= highest_meas, "must stay within measured upper band");
    }
    if (val_last + MAX_RATE_DOWN < lowest_meas) {
      __CPROVER_assert(val >= val_last + MAX_RATE_DOWN, "must wind up when below measured lower band");
    } else {
      __CPROVER_assert(val >= lowest_meas, "must stay within measured lower band");
    }
  }

  // Real-time torque delta limit
  bool rt_viol = rt_torque_rate_limit_check(val, val_last, MAX_RT_DELTA);
  if (!rt_viol) {
    __CPROVER_assert(val <= safety_max_int(val_last, 0) + MAX_RT_DELTA, "rt upper limit enforced");
    __CPROVER_assert(val >= safety_min_int(val_last, 0) - MAX_RT_DELTA, "rt lower limit enforced");
  }
}

void proof_steer_torque_cmd_checks(void) {
  const TorqueSteeringLimits limits = {
    .max_torque = 1500,
    .dynamic_max_torque = false,
    .max_rate_up = 15,
    .max_rate_down = 25,
    .max_rt_delta = 450,
    .type = TorqueMotorLimited,
    .max_torque_error = 350,
    .min_valid_request_frames = 17,
    .max_invalid_request_frames = 1,
    .min_valid_request_rt_interval = 162000U,
    .has_steer_req_tolerance = nondet_bool(),
  };

  safety.controls_allowed = nondet_bool();
  safety.desired_torque_last = nondet_int();
  safety.rt_torque_last = nondet_int();
  safety.valid_steer_req_count = nondet_int();
  safety.invalid_steer_req_count = nondet_int();
  safety.ts_torque_check_last = nondet_uint32_t();
  safety.ts_steer_req_mismatch_last = nondet_uint32_t();
  safety_ts = nondet_uint32_t();
  __CPROVER_assume(safety.desired_torque_last >= -1500 && safety.desired_torque_last <= 1500);
  __CPROVER_assume(safety.rt_torque_last >= -1500 && safety.rt_torque_last <= 1500);
  __CPROVER_assume(safety.valid_steer_req_count >= 0 && safety.valid_steer_req_count <= 17);
  __CPROVER_assume(safety.invalid_steer_req_count >= 0 && safety.invalid_steer_req_count <= 1);
  safety.torque_meas = nondet_valid_sample(-5000, 5000);

  int desired_torque = nondet_int();
  __CPROVER_assume(desired_torque >= -32768 && desired_torque <= 32767);
  bool steer_req = nondet_bool();

  bool controls_before = safety.controls_allowed;
  int invalid_before = safety.invalid_steer_req_count;
  int valid_before = safety.valid_steer_req_count;
  uint32_t mismatch_elapsed = safety_get_ts_elapsed(safety_ts, safety.ts_steer_req_mismatch_last);

  bool viol = steer_torque_cmd_checks(desired_torque, steer_req, limits);

  // Rule 1: Disallowed controls ALWAYS block any non-zero torque and reset state
  if (!controls_before) {
    if (desired_torque != 0) {
      __CPROVER_assert(viol, "non-zero torque blocked when controls disallowed");
    }
    __CPROVER_assert(safety.desired_torque_last == 0 && safety.rt_torque_last == 0,
                     "torque state reset when controls disallowed");
  }

  // Rule 2: Any allowed torque command obeys global cap, steer_req rules
  if (!viol) {
    if (desired_torque != 0) {
      __CPROVER_assert(controls_before, "non-zero torque requires controls_allowed");
      __CPROVER_assert(desired_torque >= -limits.max_torque && desired_torque <= limits.max_torque,
                       "allowed torque within +/-max_torque");
      if (!steer_req) {
        __CPROVER_assert(limits.has_steer_req_tolerance, "steer_req=0 requires tolerance");
        __CPROVER_assert(invalid_before == 0 &&
                         valid_before >= limits.min_valid_request_frames &&
                         mismatch_elapsed >= limits.min_valid_request_rt_interval,
                         "steer_req mismatch allowed only when frame & interval gates pass");
      }
    }
  } else {
    // Rule 3: Any violation resets state
    __CPROVER_assert(safety.desired_torque_last == 0 && safety.rt_torque_last == 0 &&
                     safety.valid_steer_req_count == 0 && safety.invalid_steer_req_count == 0,
                     "violation resets torque state");
  }
}

void proof_steer_angle_cmd_checks_vm(void) {
  // Exact Tesla Model Y parameters used in modes/tesla.h
  const AngleSteeringLimits limits = {
    .max_angle = 3600,
    .angle_deg_to_can = 10.f,
    .frequency = 50U,
  };
  const AngleSteeringParams params = {
    .slip_factor = -0.000580374383851451f,
    .steer_ratio = 12.f,
    .wheelbase = 2.89f,
  };

  safety.controls_allowed = nondet_bool();
  safety.desired_angle_last = nondet_int();
  __CPROVER_assume(safety.desired_angle_last >= -3600 && safety.desired_angle_last <= 3600);
  safety.angle_meas = nondet_valid_sample(-8192, 8191);
  // Realistic Tesla DI_speed range: -40 kph to 285 kph => [-12000, 80000] in mm/s
  safety.vehicle_speed = nondet_valid_sample(-12000, 80000);
  safety.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety.rt_angle_msgs <= 1000U);
  safety.ts_angle_check_last = nondet_uint32_t();
  safety_ts = nondet_uint32_t();

  int desired_angle = nondet_int();
  // Tesla DAS_steeringAngleRequest: 15-bit offset by 16384 => [-16384, 16383]
  __CPROVER_assume(desired_angle >= -16384 && desired_angle <= 16383);
  bool steer_enabled = nondet_bool();

  bool controls_before = safety.controls_allowed;
  uint32_t rt_msgs_before = safety.rt_angle_msgs;
  int angle_last_before = safety.desired_angle_last;
  int expected_reset = safety_clamp_int(safety.angle_meas.values[0], -limits.max_angle, limits.max_angle);

  bool viol = steer_angle_cmd_checks_vm(desired_angle, steer_enabled, limits, params);

  // Rule 1: No active steering when controls are not allowed
  if (!controls_before && steer_enabled) {
    __CPROVER_assert(viol, "active angle steer blocked when controls disallowed");
  }

  // Rule 2: When inactive, angle must stay within +/-1 of clamped measured angle window
  if (!steer_enabled) {
    int max_inact = safety_clamp_int(safety.angle_meas.max, -limits.max_angle, limits.max_angle) + 1;
    int min_inact = safety_clamp_int(safety.angle_meas.min, -limits.max_angle, limits.max_angle) - 1;
    if (desired_angle > max_inact || desired_angle < min_inact) {
      __CPROVER_assert(viol, "inactive angle outside measured window blocked");
    }
  }

  // Rule 3: RT message flood (> rt_max_msgs(50) == 16) is always blocked when active
  if (controls_before && steer_enabled && rt_msgs_before > 16U) {
    __CPROVER_assert(viol, "RT angle message flood blocked");
  }

  // Rule 4: Reset on violation or controls disallowed
  if (viol || !controls_before) {
    __CPROVER_assert(safety.desired_angle_last == expected_reset,
                     "desired_angle_last resets to clamped current angle");
  } else {
    __CPROVER_assert(safety.desired_angle_last == desired_angle,
                     "desired_angle_last tracks accepted angle");
  }

  // Rule 5: At highway speed (min speed >= 31 m/s => fudged_speed >= 30 m/s),
  // ISO lateral accel caps angle well below 360 deg (at 30 m/s: max curvature ~0.004, angle < 150 deg = 1500)
  if (!viol && controls_before && steer_enabled && safety.vehicle_speed.min >= 31000) {
    __CPROVER_assert(desired_angle >= -1500 && desired_angle <= 1500,
                     "ISO lateral accel strictly bounds highway steer angle");
    // And single-frame delta at >= 30 m/s (50 Hz) is strictly bounded (< 50 = 5 deg/frame)
    int delta = desired_angle - angle_last_before;
    __CPROVER_assert(delta >= -50 && delta <= 50,
                     "ISO lateral jerk strictly bounds highway steer rate");
  }
}

void proof_steer_curvature_cmd_checks(void) {
  const CurvatureSteeringLimits limits = {
    .max_curvature = 2000,
    .curvature_to_can = 50000.f,
    .frequency = 50U,
    .max_curvature_error = 100,
    .curvature_error_min_speed = 5.0f,
    .max_steer_power = nondet_bool() ? 100 : 0,
  };

  safety.controls_allowed = nondet_bool();
  safety.vehicle_speed = nondet_valid_sample(0, 60000);
  safety.vehicle_speed_2 = nondet_valid_sample(0, 60000);
  safety.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety.curvature_state.desired_last >= -2000 && safety.curvature_state.desired_last <= 2000);
  safety.curvature_state.meas = nondet_valid_sample(-2000, 2000);
  safety.curvature_state.rt_msgs = nondet_uint32_t();
  safety.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety.curvature_state.rt_msgs <= 500U && safety.curvature_state.rt_msgs_prev <= 500U);
  safety.curvature_state.ts_check_last = nondet_uint32_t();
  safety.curvature_state.steer_power_last = nondet_int();
  __CPROVER_assume(safety.curvature_state.steer_power_last >= 0 && safety.curvature_state.steer_power_last <= 100);
  safety_ts = nondet_uint32_t();

  int desired_curvature = nondet_int();
  __CPROVER_assume(desired_curvature >= -5000 && desired_curvature <= 5000);
  int steer_power = nondet_int();
  __CPROVER_assume(steer_power >= -100 && steer_power <= 200);
  bool steer_enabled = nondet_bool();

  int power_last_before = safety.curvature_state.steer_power_last;
  bool controls_before = safety.controls_allowed;
  int speed_delta = safety.vehicle_speed_2.values[0] - safety.vehicle_speed.values[0];

  bool viol = steer_curvature_cmd_checks(desired_curvature, steer_power, steer_enabled, limits);

  // Rule 1: Speed mismatch > 2 m/s exits controls
  if (speed_delta > 2000 || speed_delta < -2000) {
    __CPROVER_assert(!safety.controls_allowed, "speed mismatch > 2 m/s exits controls");
  }

  // Rule 2: Inactive steering forces desired_curvature == 0 and (if power used) steer_power == 0
  if (!steer_enabled && desired_curvature != 0) {
    __CPROVER_assert(viol, "non-zero curvature blocked when steering inactive");
  }
  if (!steer_enabled && limits.max_steer_power != 0 && steer_power != 0) {
    __CPROVER_assert(viol, "non-zero steer_power blocked when steering inactive");
  }

  // Rule 3: Controls disallowed blocks active steering (or requires strict power winddown)
  if (!controls_before) {
    if (limits.max_steer_power == 0 && steer_enabled) {
      __CPROVER_assert(viol, "active curvature blocked when controls disallowed");
    }
    if (limits.max_steer_power != 0 && steer_power != 0 && steer_power >= power_last_before) {
      __CPROVER_assert(viol, "steer_power must strictly decrease when controls disallowed");
    }
  }

  // Rule 4: ANY allowed active curvature command (engaged or wind-down) obeys +/-max_curvature
  if (!viol && steer_enabled) {
    __CPROVER_assert(desired_curvature >= -limits.max_curvature && desired_curvature <= limits.max_curvature,
                     "allowed curvature within +/-max_curvature");
  }
  // Rule 5: Violation resets desired_last and steer_power_last
  if (viol) {
    __CPROVER_assert(safety.curvature_state.desired_last == 0 &&
                     safety.curvature_state.steer_power_last == 0,
                     "violation resets desired_last and steer_power_last");
  }

  // Rule 5: Violation resets desired_last to 0
  if (viol) {
    __CPROVER_assert(safety.curvature_state.desired_last == 0, "violation resets desired_last");
  }
}
