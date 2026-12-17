#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_longitudinal_accel_checks(void) {
  safety.controls_allowed = nondet_bool();
  safety.gas_pressed_prev = nondet_bool();

  const int max_accel = nondet_int();
  const int min_accel = nondet_int();
  const int inactive_accel = nondet_int();
  __CPROVER_assume(min_accel <= max_accel);

  const LongitudinalLimits limits = {
    .max_accel = max_accel,
    .min_accel = min_accel,
    .inactive_accel = inactive_accel,
  };

  int desired_accel = nondet_int();
  bool violation = longitudinal_accel_checks(desired_accel, limits);

  // Rule 1: If controls are not allowed or gas was pressed, ONLY inactive_accel is allowed
  if (!safety.controls_allowed || safety.gas_pressed_prev) {
    __CPROVER_assert(violation == (desired_accel != inactive_accel),
                     "no accel actuation when controls disallowed or gas pressed");
  }

  // Rule 2: Any allowed non-inactive command must be within [min_accel, max_accel]
  if (!violation && desired_accel != inactive_accel) {
    __CPROVER_assert(safety.controls_allowed && !safety.gas_pressed_prev,
                     "active accel requires longitudinal allowed");
    __CPROVER_assert(desired_accel >= min_accel && desired_accel <= max_accel,
                     "active accel within [min_accel, max_accel]");
  }

  // Rule 3: Inactive accel is always allowed
  if (desired_accel == inactive_accel) {
    __CPROVER_assert(!violation, "inactive accel always allowed");
  }
}

void proof_longitudinal_speed_checks(void) {
  safety.controls_allowed = nondet_bool();
  safety.gas_pressed_prev = nondet_bool();

  const int inactive_speed = nondet_int();
  const LongitudinalLimits limits = {
    .inactive_speed = inactive_speed,
  };

  int desired_speed = nondet_int();
  bool violation = longitudinal_speed_checks(desired_speed, limits);

  if (!safety.controls_allowed || safety.gas_pressed_prev) {
    __CPROVER_assert(violation == (desired_speed != inactive_speed),
                     "no speed actuation when longitudinal disallowed");
  } else {
    __CPROVER_assert(!violation, "speed allowed when longitudinal allowed");
  }
}

void proof_longitudinal_gas_checks(void) {
  safety.controls_allowed = nondet_bool();
  safety.gas_pressed_prev = nondet_bool();

  const int max_gas = nondet_int();
  const int min_gas = nondet_int();
  const int inactive_gas = nondet_int();
  __CPROVER_assume(min_gas <= max_gas);

  const LongitudinalLimits limits = {
    .max_gas = max_gas,
    .min_gas = min_gas,
    .inactive_gas = inactive_gas,
  };

  int desired_gas = nondet_int();
  bool violation = longitudinal_gas_checks(desired_gas, limits);

  if (!safety.controls_allowed || safety.gas_pressed_prev) {
    __CPROVER_assert(violation == (desired_gas != inactive_gas),
                     "no gas actuation when longitudinal disallowed");
  }

  if (!violation && desired_gas != inactive_gas) {
    __CPROVER_assert(safety.controls_allowed && !safety.gas_pressed_prev,
                     "active gas requires longitudinal allowed");
    __CPROVER_assert(desired_gas >= min_gas && desired_gas <= max_gas,
                     "active gas within [min_gas, max_gas]");
  }
}

void proof_longitudinal_brake_checks(void) {
  safety.controls_allowed = nondet_bool();
  safety.gas_pressed_prev = nondet_bool();

  const int max_brake = nondet_int();
  __CPROVER_assume(max_brake >= 0);

  const LongitudinalLimits limits = {
    .max_brake = max_brake,
  };

  int desired_brake = nondet_int();
  bool violation = longitudinal_brake_checks(desired_brake, limits);

  if (!safety.controls_allowed || safety.gas_pressed_prev) {
    if (desired_brake != 0) {
      __CPROVER_assert(violation, "no brake actuation when longitudinal disallowed");
    }
  }
  if (desired_brake > max_brake) {
    __CPROVER_assert(violation, "brake above max_brake always blocked");
  }
  if (!violation) {
    __CPROVER_assert(desired_brake <= max_brake, "allowed brake <= max_brake");
    if (desired_brake != 0) {
      __CPROVER_assert(safety.controls_allowed && !safety.gas_pressed_prev,
                       "non-zero brake requires longitudinal allowed");
    }
  }
}
