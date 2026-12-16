#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Ford checksum on 0x415 or 0x91.
static void ford_set_valid_checksum(CANPacket_t *msg) {
  if (msg->addr == FORD_BrakeSysFeatures) {
    msg->data[3] = (uint8_t)ford_compute_checksum(msg);
  } else if (msg->addr == FORD_Yaw_Data_FD1) {
    msg->data[4] = (uint8_t)ford_compute_checksum(msg);
  } else {
  }
}

// Helper: set expected counter on 0x415 (4-bit) or 0x91 (8-bit).
static void ford_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == FORD_BrakeSysFeatures) {
    msg->data[2] = (uint8_t)((msg->data[2] & ~(0x0FU << 2)) | ((cnt & 0x0FU) << 2));
  } else if (msg->addr == FORD_Yaw_Data_FD1) {
    msg->data[5] = cnt;
  } else {
  }
}

// Helper: set valid quality flag on 0x415, 0x202, or 0x91.
static void ford_set_valid_qf(CANPacket_t *msg) {
  if (msg->addr == FORD_BrakeSysFeatures) {
    msg->data[2] |= (uint8_t)(0x03U << 6);
  } else if (msg->addr == FORD_EngVehicleSpThrottle2) {
    msg->data[4] |= (uint8_t)(0x03U << 5);
  } else if (msg->addr == FORD_Yaw_Data_FD1) {
    msg->data[6] |= (uint8_t)(0x03U << 4);
  } else {
  }
}

// Helper: set all 6 Ford RX checks to valid and fresh at cbmc_timer_val.
static void ford_set_all_rx_valid(void) {
  for (int i = 0; i < safety_a.setup.current_safety_config.rx_checks_len; i++) {
    safety_a.state.rx_status[i].msg_seen = true;
    safety_a.state.rx_status[i].index = 0U;
    safety_a.state.rx_status[i].valid_checksum = true;
    safety_a.state.rx_status[i].valid_quality_flag = true;
    safety_a.state.rx_status[i].wrong_counters = 0;
    safety_a.state.rx_status[i].lagging = false;
    safety_a.state.rx_status[i].last_timestamp = cbmc_timer_val;
    safety_a.state.rx_status[i].last_counter = 0U;
  }
  sync_safety_copies();
}

// Helper: pack a LateralMotionControl (0x3D3) packet with explicit signals.
static CANPacket_t ford_make_lat_ctl_0x3d3(uint8_t steer_req, uint32_t raw_curv,
                                           uint32_t raw_curv_rate, uint32_t raw_path_angle,
                                           uint32_t raw_path_offset) {
  CANPacket_t msg = nondet_can_packet_for(FORD_LateralMotionControl, 0U, 8U);
  msg.data[0] = (uint8_t)((raw_curv >> 3) & 0xFFU);
  msg.data[1] = (uint8_t)(((raw_curv & 0x07U) << 5) | ((raw_curv_rate >> 8) & 0x1FU));
  msg.data[2] = (uint8_t)(raw_curv_rate & 0xFFU);
  msg.data[3] = (uint8_t)((raw_path_angle >> 3) & 0xFFU);
  msg.data[4] = (uint8_t)(((raw_path_angle & 0x07U) << 5) | ((steer_req & 0x07U) << 2) | (msg.data[4] & 0x03U));
  msg.data[5] = (uint8_t)((raw_path_offset >> 2) & 0xFFU);
  msg.data[6] = (uint8_t)(((raw_path_offset & 0x03U) << 6) | (msg.data[6] & 0x3FU));
  return msg;
}

// Helper: pack a LateralMotionControl2 (0x3D6) packet with explicit signals.
static CANPacket_t ford_make_lat_ctl_0x3d6(uint8_t steer_req, uint32_t raw_curv,
                                           uint32_t raw_curv_rate, uint32_t raw_path_angle,
                                           uint32_t raw_path_offset) {
  CANPacket_t msg = nondet_can_packet_for(FORD_LateralMotionControl2, 0U, 8U);
  msg.data[0] = (uint8_t)((msg.data[0] & 0x8FU) | ((steer_req & 0x07U) << 4));
  msg.data[2] = (uint8_t)((raw_curv >> 3) & 0xFFU);
  msg.data[3] = (uint8_t)(((raw_curv & 0x07U) << 5) | ((raw_path_angle >> 6) & 0x1FU));
  msg.data[4] = (uint8_t)(((raw_path_angle & 0x3FU) << 2) | ((raw_path_offset >> 8) & 0x03U));
  msg.data[5] = (uint8_t)(raw_path_offset & 0xFFU);
  msg.data[6] = (uint8_t)((raw_curv_rate >> 3) & 0xFFU);
  msg.data[7] = (uint8_t)(((raw_curv_rate & 0x07U) << 5) | (msg.data[7] & 0x1FU));
  return msg;
}

// Helper: check whether a packet is in Ford's active TX whitelist for param.
static bool ford_is_tx_whitelisted(const CANPacket_t *msg, uint16_t param) {
  bool canfd = (param & 2U) == 2U;
  bool common = msg_matches(msg, FORD_Steering_Data_FD1, 0U, 8U) ||
                msg_matches(msg, FORD_Steering_Data_FD1, 2U, 8U) ||
                msg_matches(msg, FORD_ACCDATA_3, 0U, 8U) ||
                msg_matches(msg, FORD_Lane_Assist_Data1, 0U, 8U) ||
                msg_matches(msg, FORD_IPMA_Data, 0U, 8U);
  if (!canfd) {
    return common ||
           msg_matches(msg, FORD_ACCDATA, 0U, 8U) ||
           msg_matches(msg, FORD_LateralMotionControl, 0U, 8U);
  }
#ifdef ALLOW_DEBUG
  if ((param & 1U) == 1U) {
    return common ||
           msg_matches(msg, FORD_ACCDATA, 0U, 8U) ||
           msg_matches(msg, FORD_LateralMotionControl2, 0U, 8U);
  }
#endif
  return common || msg_matches(msg, FORD_LateralMotionControl2, 0U, 8U);
}

void proof_ford_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_FORD, param);

  __CPROVER_assert(status == 0, "SAFETY_FORD init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 6, "6 Ford RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");

  bool canfd = (param & 2U) == 2U;
  int expected_tx_len = 7;
  if (canfd) {
#ifdef ALLOW_DEBUG
    expected_tx_len = ((param & 1U) == 1U) ? 7 : 6;
#else
    expected_tx_len = 6;
#endif
  }
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == expected_tx_len,
                   "Ford TX whitelist length exact for CAN/CANFD/long config");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_ford_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 60000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 60000);
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -1000 &&
                   safety_a.state.curvature_state.desired_last <= 1000);
  safety_a.state.curvature_state.meas = nondet_valid_sample(-2000, 2000);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 500U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 500U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = ford_is_tx_whitelisted(&msg, param);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Ford TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Ford TX");
  }
}

void proof_ford_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  // Representative highway speed above curvature_error_min_speed (10 m/s) exercises full curvature path
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 25000;
    safety_a.state.vehicle_speed_2.values[i] = 25000;
    safety_a.state.curvature_state.meas.values[i] = 0;
  }
  safety_a.state.vehicle_speed.min = 25000;
  safety_a.state.vehicle_speed.max = 25000;
  safety_a.state.vehicle_speed_2.min = 25000;
  safety_a.state.vehicle_speed_2.max = 25000;
  safety_a.state.curvature_state.meas.min = 0;
  safety_a.state.curvature_state.meas.max = 0;
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -1000 &&
                   safety_a.state.curvature_state.desired_last <= 1000);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 500U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 500U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool whitelisted = ford_is_tx_whitelisted(&msg, param);
  bool relay_before = safety_a.state.relay_malfunction;

  bool allowed = safety_tx_hook(&msg);
  if (!whitelisted || relay_before) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted and relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_ford_tx_accdata_0x186(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(FORD_ACCDATA, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  uint32_t gas = GET_BYTES_BE(&msg, 6, 2) & 0x3FFU;
  uint32_t gas_pred = GET_BYTES_BE(&msg, 2, 2) & 0x3FFU;
  uint32_t accel = GET_BYTES_BE(&msg, 0, 2) & 0x1FFFU;
  bool cmbb_deny = GET_BIT(&msg, 37U);
  bool brake_actuation = GET_BIT(&msg, 54U) || GET_BIT(&msg, 55U);

  bool relay_before = safety_a.state.relay_malfunction;
  bool long_allowed = safety_a.state.controls_allowed && !safety_a.state.gas_pressed_prev;
  bool canfd = (param & 2U) == 2U;
#ifdef ALLOW_DEBUG
  bool accdata_whitelisted = !canfd || ((param & 1U) == 1U);
#else
  bool accdata_whitelisted = !canfd;
#endif

  bool allowed = safety_tx_hook(&msg);

  bool accel_ok = (accel == 5128U) || (long_allowed && accel >= 4231U && accel <= 5641U);
  bool gas_ok = (gas == 0U) || (long_allowed && gas >= 450U && gas <= 700U);
  bool gas_pred_ok = (gas_pred == 0U) || (long_allowed && gas_pred >= 450U && gas_pred <= 700U);
  bool brake_ok = long_allowed || !brake_actuation;
  bool expected = accdata_whitelisted && !relay_before && !cmbb_deny && accel_ok && gas_ok && gas_pred_ok && brake_ok;

  __CPROVER_assert(allowed == expected, "Ford 0x186 ACCDATA exact allow/block specification");
  if (allowed) {
    __CPROVER_assert(!cmbb_deny, "CmbbDeny_B_Actl never allowed");
    if (!long_allowed) {
      __CPROVER_assert(accel == 5128U && gas == 0U && gas_pred == 0U && !brake_actuation,
                       "all longitudinal actuation inactive when longitudinal disallowed");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x186 TX");
}

void proof_ford_tx_buttons_and_lka(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool controls_before = safety_a.state.controls_allowed;
  bool cruise_before = safety_a.state.cruise_engaged_prev;
  bool relay_before = safety_a.state.relay_malfunction;

  // Part 1: Steering_Data_FD1 (0x083) on bus 0 or bus 2
  uint8_t bus = nondet_bool() ? 0U : 2U;
  CANPacket_t btn = nondet_can_packet_for(FORD_Steering_Data_FD1, bus, 8U);
  bool cancel_bit = GET_BIT(&btn, 8U);
  bool resume_bit = GET_BIT(&btn, 25U);

  bool btn_allowed = safety_tx_hook(&btn);
  bool btn_expected = !relay_before && !(cancel_bit && !cruise_before) && !(resume_bit && !controls_before);
  __CPROVER_assert(btn_allowed == btn_expected, "0x083 Steering_Data_FD1 exact cancel/resume gating");
  if (btn_allowed && !controls_before) {
    __CPROVER_assert(!resume_bit, "resume blocked when controls disallowed even if cancel set");
  }
  if (btn_allowed && !cruise_before) {
    __CPROVER_assert(!cancel_bit, "cancel blocked when stock cruise disengaged");
  }

  // Part 2: Lane_Assist_Data1 (0x3CA) action must always be 0
  CANPacket_t lka = nondet_can_packet_for(FORD_Lane_Assist_Data1, 0U, 8U);
  uint8_t action = lka.data[0] >> 5;
  bool lka_allowed = safety_tx_hook(&lka);
  __CPROVER_assert(lka_allowed == (!relay_before && (action == 0U)),
                   "0x3CA Lane_Assist_Data1 blocks any non-zero action");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after buttons/LKA TX");
}

static void ford_verify_lateral_tx(bool canfd) {
  uint16_t param = canfd ? 2U : 0U;
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  int spd_min = nondet_int();
  int spd_cur = nondet_int();
  int spd_max = nondet_int();
  __CPROVER_assume(spd_min >= 0 && spd_min <= spd_cur && spd_cur <= spd_max && spd_max <= 60000);
  safety_a.state.vehicle_speed.min = spd_min;
  safety_a.state.vehicle_speed.values[0] = spd_cur;
  safety_a.state.vehicle_speed.max = spd_max;
  safety_a.state.vehicle_speed_2.values[0] = spd_cur;
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -1000 &&
                   safety_a.state.curvature_state.desired_last <= 1000);
  int meas_min = nondet_int();
  int meas_max = nondet_int();
  __CPROVER_assume(meas_min >= -2000 && meas_min <= meas_max && meas_max <= 2000);
  safety_a.state.curvature_state.meas.min = meas_min;
  safety_a.state.curvature_state.meas.max = meas_max;
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 500U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 500U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  uint32_t addr = canfd ? FORD_LateralMotionControl2 : FORD_LateralMotionControl;
  CANPacket_t msg = nondet_can_packet_for(addr, 0U, 8U);

  bool steer_enabled;
  uint32_t raw_curv;
  uint32_t raw_curv_rate;
  uint32_t raw_path_angle;
  uint32_t raw_path_offset;
  bool inactive_fields_ok;
  if (!canfd) {
    steer_enabled = ((msg.data[4] >> 2) & 0x7U) != 0U;
    raw_curv = GET_BYTES_BE(&msg, 0, 2) >> 5;
    raw_curv_rate = GET_BYTES_BE(&msg, 1, 2) & 0x1FFFU;
    raw_path_angle = GET_BYTES_BE(&msg, 3, 2) >> 5;
    raw_path_offset = GET_BYTES_BE(&msg, 5, 2) >> 6;
    inactive_fields_ok = (raw_curv_rate == FORD_INACTIVE_CURVATURE_RATE) &&
                         (raw_path_angle == FORD_INACTIVE_PATH_ANGLE) &&
                         (raw_path_offset == FORD_INACTIVE_PATH_OFFSET);
  } else {
    steer_enabled = ((msg.data[0] >> 4) & 0x7U) != 0U;
    raw_curv = GET_BYTES_BE(&msg, 2, 2) >> 5;
    raw_curv_rate = GET_BYTES_BE(&msg, 6, 2) >> 5;
    raw_path_angle = (GET_BYTES_BE(&msg, 3, 2) >> 2) & 0x7FFU;
    raw_path_offset = GET_BYTES_BE(&msg, 4, 2) & 0x3FFU;
    inactive_fields_ok = (raw_curv_rate == FORD_CANFD_INACTIVE_CURVATURE_RATE) &&
                         (raw_path_angle == FORD_INACTIVE_PATH_ANGLE) &&
                         (raw_path_offset == FORD_INACTIVE_PATH_OFFSET);
  }
  int desired_curv = from_offset(raw_curv, FORD_INACTIVE_CURVATURE);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int desired_last_before = safety_a.state.curvature_state.desired_last;
  uint32_t rt_total_before = safety_a.state.curvature_state.rt_msgs + safety_a.state.curvature_state.rt_msgs_prev;

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay fault or non-inactive rate/angle/offset always blocks TX
  if (relay_before || !inactive_fields_ok) {
    __CPROVER_assert(!allowed, "relay fault or untested lateral fields block TX");
  }
  // Rule 2: No active steering when controls disallowed
  if (!controls_before && steer_enabled) {
    __CPROVER_assert(!allowed, "active curvature blocked when controls disallowed");
  }
  // Rule 3: Inactive steering requires desired_curvature == 0
  if (!steer_enabled && desired_curv != 0) {
    __CPROVER_assert(!allowed, "non-zero curvature blocked when steering inactive");
  }
  // Rule 4: Allowed command obeys +/-1000 absolute curvature cap
  if (allowed) {
    __CPROVER_assert(desired_curv >= -1000 && desired_curv <= 1000, "Ford curvature within +/-1000");
  }
  // Rule 5: RT flood (> rt_max_msgs(20) == 7) blocked when active
  if (steer_enabled && rt_total_before > 7U) {
    __CPROVER_assert(!allowed, "RT curvature flood (> 7 msgs / 250ms) blocked");
  }
  // Rule 6: Non-vacuity: clean active 0-curvature command while engaged is allowed (low & highway speed)
  if (controls_before && !relay_before && inactive_fields_ok && steer_enabled &&
      desired_curv == 0 && desired_last_before == 0 &&
      safety_a.state.curvature_state.meas.min == 0 && safety_a.state.curvature_state.meas.max == 0 &&
      ((spd_min == 0 && spd_max == 0) || (spd_min == 25000 && spd_max == 25000)) &&
      rt_total_before == 0U) {
    __CPROVER_assert(allowed, "clean active 0-curvature command is allowed (non-vacuous)");
  }
}

void proof_ford_tx_lateral_0x3d3(void) {
  ford_verify_lateral_tx(false);
}

void proof_ford_tx_lateral_0x3d6(void) {
  ford_verify_lateral_tx(true);
}

// ABS/PCM speed mismatch (> 2 m/s) during lateral TX exits controls and blocks active steering
void proof_ford_tx_lateral_speed_mismatch(void) {
  bool canfd = nondet_bool();
  uint16_t param = canfd ? 2U : 0U;
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  int spd1_choices[4] = {0, 15000, 30000, 50000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 4U);
  int spd1 = spd1_choices[sidx];
  int spd2 = nondet_int();
  __CPROVER_assume(spd2 >= 0 && spd2 <= 60000);

  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.vehicle_speed.min = spd1;
  safety_a.state.vehicle_speed.values[0] = spd1;
  safety_a.state.vehicle_speed.max = spd1;
  safety_a.state.vehicle_speed_2.values[0] = spd2;
  safety_a.state.curvature_state.desired_last = 0;
  safety_a.state.curvature_state.meas.min = 0;
  safety_a.state.curvature_state.meas.max = 0;
  safety_a.state.curvature_state.rt_msgs = 0U;
  safety_a.state.curvature_state.rt_msgs_prev = 0U;
  cbmc_timer_val = 50000U;
  safety_ts = cbmc_timer_val;

  uint32_t addr = canfd ? FORD_LateralMotionControl2 : FORD_LateralMotionControl;
  CANPacket_t msg = nondet_can_packet_for(addr, 0U, 8U);
  bool steer_enabled = canfd ? (((msg.data[0] >> 4) & 0x7U) != 0U) : (((msg.data[4] >> 2) & 0x7U) != 0U);
  bool stateless_ok;
  if (canfd) {
    uint32_t rate = GET_BYTES_BE(&msg, 6, 2) >> 5;
    uint32_t pang = (GET_BYTES_BE(&msg, 3, 2) >> 2) & 0x7FFU;
    unsigned int poff = GET_BYTES_BE(&msg, 4, 2) & 0x3FFU;
    stateless_ok = (rate == FORD_CANFD_INACTIVE_CURVATURE_RATE) &&
                   (pang == FORD_INACTIVE_PATH_ANGLE) &&
                   (poff == FORD_INACTIVE_PATH_OFFSET);
  } else {
    unsigned int rate = GET_BYTES_BE(&msg, 1, 2) & 0x1FFFU;
    uint32_t pang = GET_BYTES_BE(&msg, 3, 2) >> 5;
    uint32_t poff = GET_BYTES_BE(&msg, 5, 2) >> 6;
    stateless_ok = (rate == FORD_INACTIVE_CURVATURE_RATE) &&
                   (pang == FORD_INACTIVE_PATH_ANGLE) &&
                   (poff == FORD_INACTIVE_PATH_OFFSET);
  }
  int speed_delta = spd2 - spd1;

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);
  if (speed_delta > 2000 || speed_delta < -2000) {
    if (stateless_ok) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "ABS/PCM speed mismatch > 2 m/s exits controls");
    }
    if (steer_enabled) {
      __CPROVER_assert(!allowed, "speed mismatch blocks active lateral steering");
    }
  }
}

// Highway ISO 11270 lateral accel & jerk bounds across ALL symbolic speeds >= 31 m/s
void proof_ford_tx_lateral_highway_iso(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, 0U) == 0, "init succeeds");

  int spd = nondet_int();
  __CPROVER_assume(spd >= 31000 && spd <= 60000);
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.vehicle_speed.min = spd;
  safety_a.state.vehicle_speed.values[0] = spd;
  safety_a.state.vehicle_speed.max = spd;
  safety_a.state.vehicle_speed_2.values[0] = spd;
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -1000 &&
                   safety_a.state.curvature_state.desired_last <= 1000);
  int meas_min = nondet_int();
  int meas_max = nondet_int();
  __CPROVER_assume(meas_min >= -2000 && meas_min <= meas_max && meas_max <= 2000);
  safety_a.state.curvature_state.meas.min = meas_min;
  safety_a.state.curvature_state.meas.max = meas_max;
  safety_a.state.curvature_state.rt_msgs = 0U;
  safety_a.state.curvature_state.rt_msgs_prev = 0U;
  cbmc_timer_val = 50000U;
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet_for(FORD_LateralMotionControl, 0U, 8U);
  int desired_last_before = safety_a.state.curvature_state.desired_last;
  uint32_t raw_curv = GET_BYTES_BE(&msg, 0, 2) >> 5;
  int desired_curv = from_offset(raw_curv, FORD_INACTIVE_CURVATURE);
  bool steer_enabled = ((msg.data[4] >> 2) & 0x7U) != 0U;

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);
  if (allowed && steer_enabled) {
    // At speed >= 31 m/s (fudged >= 30 m/s): ISO lateral accel <= 200 CAN units, jerk <= 10 CAN units/frame
    __CPROVER_assert(desired_curv >= -200 && desired_curv <= 200,
                     "Ford highway curvature bounded by ISO lateral accel");
    int delta = desired_curv - desired_last_before;
    __CPROVER_assert(delta >= -10 && delta <= 10,
                     "Ford highway curvature rate bounded by ISO lateral jerk");
  }
}

// Regression/bug check for ford.h:231-236 & ford.h:253-258:
// A rejected LateralMotionControl / LateralMotionControl2 frame (invalid rate/angle/offset)
// must NOT advance curvature_state.desired_last or allow the next frame to bypass ISO jerk rate limits.
void proof_ford_tx_lateral_rejected_no_state_poison(void) {
  bool canfd = nondet_bool();
  uint16_t param = canfd ? 2U : 0U;
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 30000;
    safety_a.state.vehicle_speed_2.values[i] = 30000;
    safety_a.state.curvature_state.meas.values[i] = 0;
  }
  safety_a.state.vehicle_speed.min = 30000;
  safety_a.state.vehicle_speed.max = 30000;
  safety_a.state.vehicle_speed_2.min = 30000;
  safety_a.state.vehicle_speed_2.max = 30000;
  safety_a.state.curvature_state.meas.min = 0;
  safety_a.state.curvature_state.meas.max = 0;
  safety_a.state.curvature_state.desired_last = 0;
  safety_a.state.curvature_state.rt_msgs = 0U;
  safety_a.state.curvature_state.rt_msgs_prev = 0U;
  safety_a.state.curvature_state.ts_check_last = 0U;
  cbmc_timer_val = 50000U;
  safety_ts = cbmc_timer_val;

  uint32_t addr = canfd ? FORD_LateralMotionControl2 : FORD_LateralMotionControl;
  CANPacket_t f1 = nondet_can_packet_for(addr, 0U, 8U);
  CANPacket_t f2 = nondet_can_packet_for(addr, 0U, 8U);

  current_copy = &safety_a;
  bool allowed1 = tx_hook_copy(&f1);
  if (!allowed1) {
    __CPROVER_assert(safety_a.state.curvature_state.desired_last == 0,
                     "rejected lateral frame must not advance desired_last");
  }
  cbmc_timer_val = 100000U;
  safety_ts = cbmc_timer_val;
  bool allowed2 = tx_hook_copy(&f2);
  if (!allowed1 && allowed2) {
    uint32_t raw_curv2 = canfd ? (GET_BYTES_BE(&f2, 2, 2) >> 5) : (GET_BYTES_BE(&f2, 0, 2) >> 5);
    int curv2 = from_offset(raw_curv2, FORD_INACTIVE_CURVATURE);
    // At 30 m/s (fudged_speed = 29 m/s), single-frame ISO jerk limit is 11 CAN units.
    __CPROVER_assert(curv2 >= -11 && curv2 <= 11,
                     "rejected frame must not let next transmitted frame exceed single-frame ISO jerk limit");
  }
}

void proof_ford_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  ford_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 182042);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 182042);
  safety_a.state.curvature_state.meas = nondet_valid_sample(-3500000, 3500000);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  bool canfd = (param & 2U) == 2U;
#ifdef ALLOW_DEBUG
  bool has_accdata = !canfd || ((param & 1U) == 1U);
#else
  bool has_accdata = !canfd;
#endif

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Ford RX always exits controls");
  }

  bool relay_tx_seen = (msg.bus == 0U) &&
                       ((msg.addr == FORD_ACCDATA_3) ||
                        (msg.addr == FORD_Lane_Assist_Data1) ||
                        (msg.addr == FORD_IPMA_Data) ||
                        (!canfd && (msg.addr == FORD_LateralMotionControl)) ||
                        (canfd && (msg.addr == FORD_LateralMotionControl2)) ||
                        (has_accdata && (msg.addr == FORD_ACCDATA)));
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr on bus 0 triggers relay_malfunction");
  }
  if (msg.addr == FORD_Steering_Data_FD1) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "0x083 (check_relay=false) never triggers relay_malfunction");
  }
}

void proof_ford_rx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  ford_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  int speed_val = nondet_bool() ? 0 : 20000;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_val;
    safety_a.state.vehicle_speed_2.values[i] = speed_val;
  }
  safety_a.state.vehicle_speed.min = speed_val;
  safety_a.state.vehicle_speed.max = speed_val;
  safety_a.state.vehicle_speed_2.min = speed_val;
  safety_a.state.vehicle_speed_2.max = speed_val;
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  // Keep raw speed/yaw payload bytes representative so dual-copy float comparison stays fast
  __CPROVER_assume(msg.data[0] <= 1U && msg.data[2] <= 1U && msg.data[6] <= 1U);

  bool valid = safety_rx_hook(&msg);
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Ford RX exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "Ford RX preserves dual-copy equality");
}

void proof_ford_rx_bad_checksum_counter_qf_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  ford_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 6U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  // Fault 0: bad checksum (0x415, 0x91)
  // Fault 1: wrong counter at MAX_WRONG_COUNTERS - 1 (0x415 mod 16, 0x91 mod 256)
  // Fault 2: bad quality flag (0x415, 0x202, 0x91)
  uint8_t fault = nondet_uint8_t();
  __CPROVER_assume(fault < 3U);

  if (fault == 0U) {
    __CPROVER_assume(msg.addr == FORD_BrakeSysFeatures || msg.addr == FORD_Yaw_Data_FD1);
    ford_set_valid_qf(&msg);
    ford_set_counter_on_msg(&msg, 1U);
    uint32_t comp = ford_compute_checksum(&msg);
    if (msg.addr == FORD_BrakeSysFeatures) {
      __CPROVER_assume(msg.data[3] != (uint8_t)comp);
    } else {
      __CPROVER_assume(msg.data[4] != (uint8_t)comp);
    }
  } else if (fault == 1U) {
    __CPROVER_assume(msg.addr == FORD_BrakeSysFeatures || msg.addr == FORD_Yaw_Data_FD1);
    uint8_t prev_cnt = (msg.addr == FORD_Yaw_Data_FD1) ? 255U : 15U;
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = prev_cnt;
    sync_safety_copies();
    ford_set_valid_qf(&msg);
    uint8_t actual_cnt = ford_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 0U);  // expected wraparound is 0
    ford_set_valid_checksum(&msg);
  } else {
    __CPROVER_assume(msg.addr == FORD_BrakeSysFeatures ||
                     msg.addr == FORD_EngVehicleSpThrottle2 ||
                     msg.addr == FORD_Yaw_Data_FD1);
    if (msg.addr == FORD_BrakeSysFeatures) {
      __CPROVER_assume((msg.data[2] >> 6) != 0x3U);
    } else if (msg.addr == FORD_EngVehicleSpThrottle2) {
      __CPROVER_assume(((msg.data[4] >> 5) & 0x3U) != 0x3U);
    } else {
      __CPROVER_assume(((msg.data[6] >> 4) & 0x3U) != 0x3U);
    }
    ford_set_counter_on_msg(&msg, 1U);
    ford_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum, counter, or quality flag rejects Ford RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected Ford RX always exits controls");
}

void proof_ford_rx_disengage_and_updates(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  ford_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 4U);

  if (scenario == 0U) {
    // Brake pressed (0x165) rising edge or while moving exits controls
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    safety_a.state.cruise_engaged_prev = true;
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(FORD_EngBrakeData, 0U, 8U);
    msg.data[0] = (uint8_t)((msg.data[0] & ~(0x03U << 4)) | (2U << 4));  // brake pressed
    msg.data[1] = (uint8_t)((msg.data[1] & ~0x07U) | 5U);                // cruise active

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x165 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed, "brake_pressed set");
    if (!prev_brake || moving) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake rising edge or moving exits controls");
    }
  } else if (scenario == 1U) {
    // Cruise state (0x165): 4 (queue assist) or 5 (active) engages on rising edge; others disengage
    bool prev_engaged = nondet_bool();
    safety_a.state.controls_allowed = prev_engaged;
    safety_a.state.cruise_engaged_prev = prev_engaged;
    safety_a.state.brake_pressed_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(FORD_EngBrakeData, 0U, 8U);
    msg.data[0] = (uint8_t)((msg.data[0] & ~(0x03U << 4)) | (1U << 4));  // brake not pressed
    uint8_t cc_stat = msg.data[1] & 0x07U;
    bool cc_engaged = (cc_stat == 4U) || (cc_stat == 5U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x165 accepted");
    __CPROVER_assert(safety_a.state.cruise_engaged_prev == cc_engaged, "cruise_engaged_prev exact");
    __CPROVER_assert(safety_a.state.controls_allowed == cc_engaged, "cruise state controls engagement");
  } else if (scenario == 2U) {
    // Gas pressed (0x204)
    CANPacket_t msg = nondet_can_packet_for(FORD_EngVehicleSpThrottle, 0U, 8U);
    bool expected_gas = (GET_BYTES_BE(&msg, 0, 2) & 0x3FFU) > 0U;
    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x204 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas &&
                     safety_a.state.gas_pressed_prev == expected_gas,
                     "0x204 sets gas_pressed exact");
  } else {
    // Standstill (0x213)
    CANPacket_t msg = nondet_can_packet_for(FORD_DesiredTorqBrk, 0U, 8U);
    bool expected_moving = ((msg.data[3] >> 3) & 0x3U) != 1U;
    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x213 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == expected_moving, "0x213 sets vehicle_moving exact");
  }
}

void proof_ford_rx_speed_and_yaw(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  ford_set_all_rx_valid();
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;

  uint8_t pick = nondet_uint8_t();
  __CPROVER_assume(pick < 3U);

  if (pick == 0U) {
    // ABS speed (0x415): finite, bounded [0, 182043], exact at 0 and 36.00 kph (10 m/s)
    CANPacket_t s1 = nondet_can_packet_for(FORD_BrakeSysFeatures, 0U, 8U);
    ford_set_valid_qf(&s1);
    ford_set_counter_on_msg(&s1, 1U);
    ford_set_valid_checksum(&s1);
    uint32_t raw_s1 = GET_BYTES_BE(&s1, 0, 2);
    __CPROVER_assert(rx_hook_copy(&s1), "valid 0x415 accepted");
    int v1 = safety_a.state.vehicle_speed.values[0];
    __CPROVER_assert(v1 >= 0 && v1 <= 182043, "0x415 speed bounded and non-negative");
    if (raw_s1 == 0U) {
      __CPROVER_assert(v1 == 0, "0 kph maps to 0 mm/s");
    }
    if (raw_s1 == 3600U) {
      __CPROVER_assert(v1 == 10000, "36.00 kph maps to 10000 mm/s");
    }
  } else if (pick == 1U) {
    // PCM speed (0x202): finite, bounded [0, 182043], exact at 0 and 36.00 kph
    CANPacket_t s2 = nondet_can_packet_for(FORD_EngVehicleSpThrottle2, 0U, 8U);
    ford_set_valid_qf(&s2);
    uint32_t raw_s2 = GET_BYTES_BE(&s2, 6, 2);
    __CPROVER_assert(rx_hook_copy(&s2), "valid 0x202 accepted");
    int v2 = safety_a.state.vehicle_speed_2.values[0];
    __CPROVER_assert(v2 >= 0 && v2 <= 182043, "0x202 speed2 bounded and non-negative");
    if (raw_s2 == 0U) {
      __CPROVER_assert(v2 == 0, "0 kph maps to 0 mm/s");
    }
    if (raw_s2 == 3600U) {
      __CPROVER_assert(v2 == 10000, "36.00 kph maps to 10000 mm/s");
    }
  } else {
    // Yaw rate (0x91) across full speed range including 0: no div-by-zero / NaN / overflow
    int spd = nondet_int();
    __CPROVER_assume(spd >= 0 && spd <= 182042);
    safety_a.state.vehicle_speed.values[0] = spd;
    CANPacket_t yaw = nondet_can_packet_for(FORD_Yaw_Data_FD1, 0U, 8U);
    ford_set_valid_qf(&yaw);
    ford_set_counter_on_msg(&yaw, 1U);
    ford_set_valid_checksum(&yaw);
    __CPROVER_assert(rx_hook_copy(&yaw), "valid 0x91 accepted");
    __CPROVER_assert(safety_a.state.curvature_state.meas.values[0] >= -3400000 &&
                     safety_a.state.curvature_state.meas.values[0] <= 3400000,
                     "yaw curvature bounded and finite");
  }
}

void proof_ford_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, param) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool canfd = (param & 2U) == 2U;
#ifdef ALLOW_DEBUG
  bool has_accdata = !canfd || ((param & 1U) == 1U);
#else
  bool has_accdata = !canfd;
#endif

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards all messages to bus 2");
  } else {
    bool blocked = (addr == (int)FORD_ACCDATA_3) ||
                   (addr == (int)FORD_Lane_Assist_Data1) ||
                   (addr == (int)FORD_IPMA_Data) ||
                   (!canfd && (addr == (int)FORD_LateralMotionControl)) ||
                   (canfd && (addr == (int)FORD_LateralMotionControl2)) ||
                   (has_accdata && (addr == (int)FORD_ACCDATA));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 static blocking exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  ford_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 6U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX sets rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_ford_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_FORD, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  ford_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.gas_pressed_prev = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 20000;
    safety_a.state.vehicle_speed_2.values[i] = 20000;
    safety_a.state.curvature_state.meas.values[i] = 0;
  }
  safety_a.state.vehicle_speed.min = 20000;
  safety_a.state.vehicle_speed.max = 20000;
  safety_a.state.vehicle_speed_2.min = 20000;
  safety_a.state.vehicle_speed_2.max = 20000;
  safety_a.state.curvature_state.meas.min = 0;
  safety_a.state.curvature_state.meas.max = 0;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 6U);

  if (event == 0U) {
    // 1. Brake press on 0x165 -> active steering 0x3D3 and active ACCDATA 0x186 blocked
    CANPacket_t rx = nondet_can_packet_for(FORD_EngBrakeData, 0U, 8U);
    rx.data[0] = (uint8_t)((rx.data[0] & ~(0x03U << 4)) | (2U << 4));
    rx.data[1] = (uint8_t)((rx.data[1] & ~0x07U) | 5U);
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx valid");

    CANPacket_t tx_lat = ford_make_lat_ctl_0x3d3(1U, 1000U, FORD_INACTIVE_CURVATURE_RATE,
                                                 FORD_INACTIVE_PATH_ANGLE, FORD_INACTIVE_PATH_OFFSET);
    __CPROVER_assert(!safety_tx_hook(&tx_lat), "brake disengage blocks active lateral TX");

    CANPacket_t tx_acc = nondet_can_packet_for(FORD_ACCDATA, 0U, 8U);
    tx_acc.data[6] |= 0x40U;  // brake_actuation bit 54 = 1
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "brake disengage blocks ACCDATA brake actuation TX");
  } else if (event == 1U) {
    // 2. Gas press on 0x204 -> active ACCDATA gas/brake blocked (even while controls_allowed remains true)
    CANPacket_t rx = nondet_can_packet_for(FORD_EngVehicleSpThrottle, 0U, 8U);
    rx.data[1] |= 0x01U;  // non-zero pedal position
    __CPROVER_assert(safety_rx_hook(&rx), "gas rx valid");
    __CPROVER_assert(safety_a.state.controls_allowed, "gas press keeps controls_allowed");

    CANPacket_t tx_acc = nondet_can_packet_for(FORD_ACCDATA, 0U, 8U);
    tx_acc.data[4] &= (uint8_t)~(1U << 5);  // cmbb_deny = 0
    tx_acc.data[6] |= 0x40U;                // brake precharge bit 54 = 1
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "gas press blocks ACCDATA brake actuation TX");
  } else if (event == 2U) {
    // 3. Cruise disengage on 0x165 -> active steering and resume button blocked
    CANPacket_t rx = nondet_can_packet_for(FORD_EngBrakeData, 0U, 8U);
    rx.data[0] = (uint8_t)((rx.data[0] & ~(0x03U << 4)) | (1U << 4));
    rx.data[1] &= (uint8_t)~0x07U;  // CcStat = 0
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx valid");

    CANPacket_t tx_lat = ford_make_lat_ctl_0x3d3(1U, 1000U, FORD_INACTIVE_CURVATURE_RATE,
                                                 FORD_INACTIVE_PATH_ANGLE, FORD_INACTIVE_PATH_OFFSET);
    __CPROVER_assert(!safety_tx_hook(&tx_lat), "cruise off blocks active lateral TX");

    CANPacket_t tx_btn = nondet_can_packet_for(FORD_Steering_Data_FD1, 0U, 8U);
    tx_btn.data[3] |= 0x02U;  // bit 25 resume = 1
    __CPROVER_assert(!safety_tx_hook(&tx_btn), "cruise off blocks resume button TX");
  } else if (event == 3U) {
    // 4. ABS/PCM speed mismatch (> 2 m/s) -> lateral TX exits controls and blocks active steering
    CANPacket_t rx = nondet_can_packet_for(FORD_EngVehicleSpThrottle2, 0U, 8U);
    ford_set_valid_qf(&rx);
    // 100 kph = 27.78 m/s (raw 10000 = 0x2710), differs from 20 m/s by > 2 m/s
    rx.data[6] = 0x27U;
    rx.data[7] = 0x10U;
    __CPROVER_assert(safety_rx_hook(&rx), "speed2 rx valid");

    CANPacket_t tx_lat = ford_make_lat_ctl_0x3d3(1U, 1000U, FORD_INACTIVE_CURVATURE_RATE,
                                                 FORD_INACTIVE_PATH_ANGLE, FORD_INACTIVE_PATH_OFFSET);
    __CPROVER_assert(!safety_tx_hook(&tx_lat), "speed mismatch blocks active lateral TX");
    __CPROVER_assert(!safety_a.state.controls_allowed, "speed mismatch exits controls");
  } else if (event == 4U) {
    // 5. Bad checksum on 0x415 -> exits controls -> active lateral TX blocked
    CANPacket_t rx = nondet_can_packet_for(FORD_BrakeSysFeatures, 0U, 8U);
    ford_set_valid_qf(&rx);
    ford_set_counter_on_msg(&rx, 1U);
    rx.data[3] = (uint8_t)(ford_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");

    CANPacket_t tx_lat = ford_make_lat_ctl_0x3d3(1U, 1000U, FORD_INACTIVE_CURVATURE_RATE,
                                                 FORD_INACTIVE_PATH_ANGLE, FORD_INACTIVE_PATH_OFFSET);
    __CPROVER_assert(!safety_tx_hook(&tx_lat), "bad checksum blocks subsequent active lateral TX");
  } else {
    // 6. Stale RX (> 1s) caught by safety_tick -> active lateral TX blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_lat = ford_make_lat_ctl_0x3d3(1U, 1000U, FORD_INACTIVE_CURVATURE_RATE,
                                                 FORD_INACTIVE_PATH_ANGLE, FORD_INACTIVE_PATH_OFFSET);
    __CPROVER_assert(!safety_tx_hook(&tx_lat), "stale RX tick blocks active lateral TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
