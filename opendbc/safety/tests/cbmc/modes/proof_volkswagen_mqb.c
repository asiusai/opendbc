#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set 4-bit counter in low nibble of byte 1 (MQB/MLB/MEB standard).
static void mqb_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: populate a valid MQB CRC-8H2F checksum in byte 0.
static void mqb_set_valid_crc(CANPacket_t *msg) {
  msg->data[0] = (uint8_t)volkswagen_mxb_compute_crc(msg);
}

// Helper: set all 7 MQB RX checks to valid and fresh at cbmc_timer_val.
static void mqb_set_all_rx_valid(void) {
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

void proof_vw_mqb_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param);

  __CPROVER_assert(status == 0, "SAFETY_VOLKSWAGEN_MQB init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.state.acc_main_on, "acc_main_on starts false");
  __CPROVER_assert(!safety_a.state.volkswagen_brake_pedal_switch, "brake pedal switch starts false");
  __CPROVER_assert(!safety_a.state.volkswagen_brake_pressure_detected, "brake pressure starts false");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 7, "7 MQB RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
#ifdef ALLOW_DEBUG
  bool expect_long = ((param & FLAG_VOLKSWAGEN_LONG_CONTROL) == FLAG_VOLKSWAGEN_LONG_CONTROL);
  __CPROVER_assert(safety_a.setup.volkswagen_longitudinal == expect_long,
                   "ALLOW_DEBUG longitudinal flag exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == (expect_long ? 6 : 5),
                   "TX message count matches stock vs long");
#else
  __CPROVER_assert(!safety_a.setup.volkswagen_longitudinal,
                   "release build never enables volkswagen_longitudinal");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 5,
                   "release build always uses 5 stock TX messages");
#endif
}

void proof_vw_mqb_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -511 && safety_a.state.desired_torque_last <= 511);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -511 && safety_a.state.rt_torque_last <= 511);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_long = safety_a.setup.volkswagen_longitudinal;
  bool common_wl = msg_matches(&msg, MSG_HCA_01, 0U, 8U) ||
                   msg_matches(&msg, MSG_LDW_02, 0U, 8U) ||
                   msg_matches(&msg, MSG_LH_EPS_03, 2U, 8U);
  bool stock_wl = common_wl ||
                  msg_matches(&msg, MSG_GRA_ACC_01, 0U, 8U) ||
                  msg_matches(&msg, MSG_GRA_ACC_01, 2U, 8U);
  bool long_wl = common_wl ||
                 msg_matches(&msg, MSG_ACC_02, 0U, 8U) ||
                 msg_matches(&msg, MSG_ACC_06, 0U, 8U) ||
                 msg_matches(&msg, MSG_ACC_07, 0U, 8U);
  bool is_whitelisted = is_long ? long_wl : stock_wl;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction ALWAYS blocks TX
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all MQB TX");
  }
  // Rule 2: Non-whitelisted (addr, bus, len) ALWAYS blocks TX
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in MQB TX");
  }
  // Rule 3: Mode separation between stock and long TX whitelists
  if (!is_long && (msg.addr == MSG_ACC_02 || msg.addr == MSG_ACC_06 || msg.addr == MSG_ACC_07)) {
    __CPROVER_assert(!allowed, "stock MQB never transmits ACC_02/ACC_06/ACC_07");
  }
  if (is_long && (msg.addr == MSG_GRA_ACC_01)) {
    __CPROVER_assert(!allowed, "long MQB never transmits GRA_ACC_01");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "MQB TX preserves dual-copy equality");
}

void proof_vw_mqb_tx_hca_01(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -511 && safety_a.state.desired_torque_last <= 511);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -511 && safety_a.state.rt_torque_last <= 511);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = volkswagen_mlb_mqb_steering_control_torque(&msg);
  bool steer_req = GET_BIT(&msg, 30U);
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_max = safety_a.state.torque_driver.max;
  int drv_min = safety_a.state.torque_driver.min;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction blocks HCA_01
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks HCA_01");
  }
  // Rule 2: No non-zero torque when controls disallowed
  if (!controls_before && (desired_torque != 0)) {
    __CPROVER_assert(!allowed, "non-zero HCA_01 torque blocked when controls disallowed");
  }
  // Rule 3: No steer_req tolerance on MQB — non-zero torque requires steer_req (bit 30)
  if (!steer_req && (desired_torque != 0)) {
    __CPROVER_assert(!allowed, "non-zero HCA_01 torque without steer_req blocked");
  }
  // Rule 4: Allowed torque obeys max torque, rate, driver-fighting, and RT limits
  if (allowed) {
    __CPROVER_assert(desired_torque >= -300 && desired_torque <= 300,
                     "HCA_01 torque bounded by +/-300");
    if (controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + 4;
      int lo_rl = safety_min_int(last_before, 0) - 4;
      int drv_hi = safety_max_int(300 + ((80 + drv_max) * 3), 0);
      int drv_lo = safety_min_int(-300 + ((-80 + drv_min) * 3), 0);
      int hi_allowed = safety_min_int(hi_rl, safety_max_int(last_before - 10, drv_hi));
      int lo_allowed = safety_max_int(lo_rl, safety_min_int(last_before + 10, drv_lo));
      __CPROVER_assert(desired_torque <= hi_allowed && desired_torque >= lo_allowed,
                       "HCA_01 torque obeys rate and driver-fighting limits");
      int rt_hi = safety_max_int(rt_before, 0) + 75;
      int rt_lo = safety_min_int(rt_before, 0) - 75;
      __CPROVER_assert(desired_torque <= rt_hi && desired_torque >= rt_lo,
                       "HCA_01 torque obeys RT delta limit (+/-75)");
    }
  }
  // Rule 5: State resets on violation or controls disallowed
  if ((!allowed && !relay_before) || !controls_before) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "HCA_01 violation or disengage resets torque trackers to 0");
  }
  // Rule 6: Non-vacuity — a clean 4-unit step with steer_req=1 while engaged MUST be allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 4 &&
      last_before == 0 && rt_before == 0 && drv_max == 0 && drv_min == 0) {
    __CPROVER_assert(allowed, "clean active HCA_01 torque step is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "HCA_01 TX preserves dual-copy equality");
}

void proof_vw_mqb_tx_acc_06_acc_07(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, FLAG_VOLKSWAGEN_LONG_CONTROL) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  bool is_acc_06 = nondet_bool();
  uint32_t addr = is_acc_06 ? MSG_ACC_06 : MSG_ACC_07;
  CANPacket_t msg = nondet_can_packet_for(addr, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool gas_prev = safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  int desired_accel = is_acc_06
    ? from_offset((GET_BYTES_LE(&msg, 3, 2) & 0x7FFU) * 5U, 7220)
    : from_offset(((GET_BYTES_LE(&msg, 6, 2) >> 5) & 0x7FFU) * 5U, 7220);
  int secondary_accel = ((int)msg.data[4] * 30) - 4600;

  bool allowed = safety_tx_hook(&msg);

  if (!is_long) {
    // Release build: ACC_06 and ACC_07 are never whitelisted
    __CPROVER_assert(!allowed, "release build blocks all ACC_06 and ACC_07 TX");
  } else {
    bool long_allowed = controls_before && !gas_prev;
    bool accel_ok = (desired_accel == 3010) ||
                    (long_allowed && desired_accel >= -3500 && desired_accel <= 2000);
    bool secondary_ok = is_acc_06 || (secondary_accel == 3020);
    bool expected = !relay_before && accel_ok && secondary_ok;

    __CPROVER_assert(allowed == expected, "MQB ACC_06/ACC_07 exact allow/block specification");
    if (!is_acc_06 && secondary_accel != 3020) {
      __CPROVER_assert(!allowed, "ACC_07 non-inactive secondary_accel always blocked even with inactive primary");
    }
    if (!long_allowed && desired_accel != 3010) {
      __CPROVER_assert(!allowed, "non-inactive accel blocked when !controls_allowed or gas_pressed_prev");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "ACC_06/ACC_07 TX preserves dual-copy equality");
}

void proof_vw_mqb_tx_gra_acc_01(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t bus = nondet_bool() ? 0U : 2U;
  CANPacket_t msg = nondet_can_packet_for(MSG_GRA_ACC_01, bus, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool set_btn = GET_BIT(&msg, 16U);
  bool resume_btn = GET_BIT(&msg, 19U);
  bool cancel_btn = GET_BIT(&msg, 13U);

  bool allowed = safety_tx_hook(&msg);

  bool expected = !relay_before && (controls_before || (!set_btn && !resume_btn));
  __CPROVER_assert(allowed == expected, "MQB GRA_ACC_01 exact allow/block specification");

  // Explicitly ensure cancel cannot mask Set/Resume when disengaged
  if (!controls_before && cancel_btn && (set_btn || resume_btn)) {
    __CPROVER_assert(!allowed, "cancel cannot mask Set or Resume when disengaged");
  }
  // Cancel alone is allowed when disengaged and no relay fault
  if (!relay_before && !controls_before && cancel_btn && !set_btn && !resume_btn) {
    __CPROVER_assert(allowed, "cancel-only GRA_ACC_01 allowed when disengaged");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "GRA_ACC_01 TX preserves dual-copy equality");
}

void proof_vw_mqb_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  mqb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool is_long = safety_a.setup.volkswagen_longitudinal;
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  // Rule 1: Any invalid monitored RX message MUST exit controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid RX message always exits controls");
  }

  // Rule 2: Exact relay malfunction detection after transition timeout (> 1s)
  bool relay_tx_seen = ((msg.bus == 0U) &&
                        ((msg.addr == MSG_HCA_01) || (msg.addr == MSG_LDW_02) ||
                         (is_long && ((msg.addr == MSG_ACC_02) || (msg.addr == MSG_ACC_06) ||
                                      (msg.addr == MSG_ACC_07))))) ||
                       ((msg.bus == 2U) && (msg.addr == MSG_LH_EPS_03));
  if (cnt_before > 1U) {
    __CPROVER_assert(safety_a.state.relay_malfunction == relay_tx_seen,
                     "MQB relay malfunction detection exact");
  } else {
    __CPROVER_assert(!safety_a.state.relay_malfunction,
                     "no relay malfunction during 1s transition timeout");
  }

  // Rule 3: Dual-copy redundancy preserved for every arbitrary RX packet
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "MQB RX preserves dual-copy equality");
}

void proof_vw_mqb_rx_bad_checksum_and_counter(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  mqb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;

  // Pick any of the 5 CRC+counter-checked MQB RX messages (indices 1, 2, 3, 4, 6)
  uint8_t checked_indices[5] = {1U, 2U, 3U, 4U, 6U};
  uint8_t pick = nondet_uint8_t();
  __CPROVER_assume(pick < 5U);
  uint8_t idx = checked_indices[pick];
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  // Compute expected CRC once so SAT checks a single pair of CRC-8 LUT evaluations
  uint8_t comp = (uint8_t)volkswagen_mxb_compute_crc(&msg);
  bool test_counter_fault = nondet_bool();
  if (!test_counter_fault) {
    // Fault 0: bad CRC-8H2F
    __CPROVER_assume(msg.data[0] != comp);
  } else {
    // Fault 1: wrong counter when already at MAX_WRONG_COUNTERS - 1 (4 -> 5), with valid CRC
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    uint8_t actual_cnt = volkswagen_mxb_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    msg.data[0] = comp;
  }

  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(!valid, "bad CRC-8 or counter fault rejects MQB RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected MQB RX always exits controls");
}

void proof_vw_mqb_rx_disengage_and_engage(void) {
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);

  uint16_t param = (scenario == 5U) ? FLAG_VOLKSWAGEN_LONG_CONTROL :
                   ((scenario == 6U && nondet_bool()) ? FLAG_VOLKSWAGEN_LONG_CONTROL : 0U);
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  mqb_set_all_rx_valid();

  CANPacket_t msg = nondet_can_packet();
  bool needs_crc = false;
  bool is_motor_14 = false;
  bool prev_brake = false;
  bool moving = false;
  bool sw_before = false;
  bool pr_before = false;
  bool controls_before = false;
  bool prev_engaged = false;
  bool main_on_before = false;
  bool set_prev = false;
  bool res_prev = false;
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  if (scenario == 0U) {
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    safety_a.state.volkswagen_brake_pedal_switch = nondet_bool();
    safety_a.state.volkswagen_brake_pressure_detected = nondet_bool();
    prev_brake = safety_a.state.brake_pressed_prev;
    moving = safety_a.state.vehicle_moving;
    sw_before = safety_a.state.volkswagen_brake_pedal_switch;
    pr_before = safety_a.state.volkswagen_brake_pressure_detected;
    is_motor_14 = nondet_bool();
    if (is_motor_14) {
      msg = nondet_can_packet_for(MSG_MOTOR_14, 0U, 8U);
    } else {
      msg = nondet_can_packet_for(MSG_ESP_05, 0U, 8U);
      mqb_set_counter_on_msg(&msg, 1U);
      needs_crc = true;
    }
  } else if (scenario == 1U) {
    msg = nondet_can_packet_for(MSG_MOTOR_20, 0U, 8U);
    mqb_set_counter_on_msg(&msg, 1U);
    needs_crc = true;
  } else if (scenario == 2U) {
    msg = nondet_can_packet_for(MSG_ESP_19, 0U, 8U);
  } else if (scenario == 3U) {
    msg = nondet_can_packet_for(MSG_LH_EPS_03, 0U, 8U);
    mqb_set_counter_on_msg(&msg, 1U);
    needs_crc = true;
  } else if (scenario == 4U) {
    safety_a.state.controls_allowed = nondet_bool();
    safety_a.state.cruise_engaged_prev = nondet_bool();
    controls_before = safety_a.state.controls_allowed;
    prev_engaged = safety_a.state.cruise_engaged_prev;
    msg = nondet_can_packet_for(MSG_TSK_06, 0U, 8U);
    mqb_set_counter_on_msg(&msg, 1U);
    needs_crc = true;
  } else if (scenario == 5U) {
    safety_a.state.controls_allowed = nondet_bool();
    controls_before = safety_a.state.controls_allowed;
    msg = nondet_can_packet_for(MSG_TSK_06, 0U, 8U);
    mqb_set_counter_on_msg(&msg, 1U);
    needs_crc = true;
  } else {
    safety_a.state.controls_allowed = nondet_bool();
    safety_a.state.acc_main_on = nondet_bool();
    safety_a.state.volkswagen_set_button_prev = nondet_bool();
    safety_a.state.volkswagen_resume_button_prev = nondet_bool();
    controls_before = safety_a.state.controls_allowed;
    main_on_before = safety_a.state.acc_main_on;
    set_prev = safety_a.state.volkswagen_set_button_prev;
    res_prev = safety_a.state.volkswagen_resume_button_prev;
    msg = nondet_can_packet_for(MSG_GRA_ACC_01, 0U, 8U);
    mqb_set_counter_on_msg(&msg, 1U);
    needs_crc = true;
  }

  // Single shared CRC-8 calculation and single shared safety_rx_hook call site
  if (needs_crc) {
    mqb_set_valid_crc(&msg);
  }
  sync_safety_copies();
  __CPROVER_assert(safety_rx_hook(&msg), "valid MQB RX scenario accepted");

  if (scenario == 0U) {
    bool brake_now = is_motor_14 ? (GET_BIT(&msg, 28U) || pr_before) : (sw_before || GET_BIT(&msg, 26U));
    __CPROVER_assert(safety_a.state.brake_pressed == brake_now, "redundant brake OR exact");
    if (brake_now && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake rising/moving exits controls");
    }
  } else if (scenario == 1U) {
    bool expected_gas = ((GET_BYTES_LE(&msg, 0, 4) >> 12) & 0xFFU) != 0U;
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "Motor_20 gas_pressed exact");
    __CPROVER_assert(safety_a.state.gas_pressed_prev == expected_gas, "gas_pressed_prev updated");
  } else if (scenario == 2U) {
    uint32_t hl = GET_BYTES_LE(&msg, 0, 2);
    uint32_t hr = GET_BYTES_LE(&msg, 2, 2);
    uint32_t vl = GET_BYTES_LE(&msg, 4, 2);
    uint32_t vr = GET_BYTES_LE(&msg, 6, 2);
    __CPROVER_assert(safety_a.state.vehicle_moving == ((hl | hr | vl | vr) != 0U),
                     "ESP_19 vehicle_moving exact");
  } else if (scenario == 3U) {
    int expected_trq = volkswagen_mlb_mqb_driver_input_torque(&msg);
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_trq,
                     "LH_EPS_03 driver torque exact");
  } else if (scenario == 4U) {
    uint8_t status = msg.data[3] & 0x7U;
    bool engaged = (status == 3U) || (status == 4U) || (status == 5U);
    bool main_on = engaged || (status == 2U);
    __CPROVER_assert(safety_a.state.acc_main_on == main_on, "stock TSK_06 acc_main_on exact");
    bool expected_controls = engaged ? (controls_before || !prev_engaged) : false;
    __CPROVER_assert(safety_a.state.controls_allowed == expected_controls,
                     "stock TSK_06 engages on rising edge of {3,4,5} and exits otherwise");
  } else if (scenario == 5U) {
    uint8_t status = msg.data[3] & 0x7U;
    bool main_on = (status == 2U) || (status == 3U) || (status == 4U) || (status == 5U);
    __CPROVER_assert(safety_a.state.acc_main_on == main_on, "long TSK_06 acc_main_on exact");
    if (is_long) {
      __CPROVER_assert(safety_a.state.controls_allowed == (controls_before && main_on),
                       "long TSK_06 exits on !acc_main_on and never engages");
    }
  } else {
    bool set_now = GET_BIT(&msg, 16U);
    bool res_now = GET_BIT(&msg, 19U);
    bool cancel_now = GET_BIT(&msg, 13U);
    bool falling_engage = is_long && main_on_before && ((set_prev && !set_now) || (res_prev && !res_now));
    bool expected_controls = !cancel_now && (controls_before || falling_engage);
    __CPROVER_assert(safety_a.state.controls_allowed == expected_controls,
                     "GRA_ACC_01 cancel overrides all; Set/Resume falling edge engages in long with main on");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after RX scenario");
}

void proof_vw_mqb_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");

  // Part 1: Forwarding hook exact specification for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  bool is_long = safety_a.setup.volkswagen_longitudinal;

  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    bool blocked = ((uint32_t)addr == MSG_LH_EPS_03);
    __CPROVER_assert(dst == (blocked ? -1 : 2), "bus 0 -> 2 blocks only LH_EPS_03");
  } else {
    bool blocked = ((uint32_t)addr == MSG_HCA_01) || ((uint32_t)addr == MSG_LDW_02) ||
                   (is_long && (((uint32_t)addr == MSG_ACC_02) ||
                                ((uint32_t)addr == MSG_ACC_06) ||
                                ((uint32_t)addr == MSG_ACC_07)));
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 -> 0 static blocking exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: safety_tick() 1s stale timeout across all 7 RX checks
  cbmc_timer_val = 2000000U;
  mqb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 7U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale MQB RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale MQB RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh MQB RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh MQB RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_vw_mqb_end_to_end_rx_then_tx(void) {
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 7U);

  // Event 3 uses stock mode to also verify GRA_ACC_01 TX blocking; others use long flag under ALLOW_DEBUG
  uint16_t param = (event == 3U) ? 0U : FLAG_VOLKSWAGEN_LONG_CONTROL;
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MQB, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  mqb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.acc_main_on = true;
  safety_a.state.brake_pressed = false;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.volkswagen_brake_pedal_switch = false;
  safety_a.state.volkswagen_brake_pressure_detected = false;
  safety_a.state.gas_pressed = false;
  safety_a.state.gas_pressed_prev = false;
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  if (event < 6U) {
    CANPacket_t rx;
    if (event == 0U) {
      // 1. Brake pedal switch (Motor_14)
      rx = nondet_can_packet_for(MSG_MOTOR_14, 0U, 8U);
      rx.data[3] |= (1U << 4);  // bit 28
    } else if (event == 1U) {
      // 2. Brake pressure (ESP_05)
      rx = nondet_can_packet_for(MSG_ESP_05, 0U, 8U);
      rx.data[3] |= (1U << 2);  // bit 26
      mqb_set_counter_on_msg(&rx, 1U);
    } else if (event == 2U) {
      // 3. Gas pedal press (Motor_20)
      rx = nondet_can_packet_for(MSG_MOTOR_20, 0U, 8U);
      __CPROVER_assume(((GET_BYTES_LE(&rx, 0, 4) >> 12) & 0xFFU) != 0U);
      mqb_set_counter_on_msg(&rx, 1U);
    } else if (event == 3U) {
      // 4. Cancel button (GRA_ACC_01)
      rx = nondet_can_packet_for(MSG_GRA_ACC_01, 0U, 8U);
      rx.data[1] |= (1U << 5);  // bit 13 (GRA_Abbrechen)
      mqb_set_counter_on_msg(&rx, 1U);
    } else if (event == 4U) {
      // 5. TSK_06 main switch off (status == 0)
      rx = nondet_can_packet_for(MSG_TSK_06, 0U, 8U);
      rx.data[3] &= (uint8_t)~0x7U;
      mqb_set_counter_on_msg(&rx, 1U);
    } else {
      // 6. Bad CRC-8 on ESP_05
      rx = nondet_can_packet_for(MSG_ESP_05, 0U, 8U);
    }

    // Single CRC-8 evaluation via rx_hook_copy (dual-copy RX is already proved in proof_vw_mqb_rx_no_ub_and_validation)
    safety_ts = cbmc_timer_val;
    current_copy = &safety_a;
    bool rx_valid = rx_hook_copy(&rx);
    if (event == 0U) {
      __CPROVER_assert(rx_valid, "Motor_14 brake rx accepted");
    } else if (event == 5U) {
      __CPROVER_assume(!safety_a.state.rx_status[2].valid_checksum);
      __CPROVER_assert(!rx_valid, "bad ESP_05 CRC rejected");
    }
    sync_safety_copies();
  } else {
    // 7. Stale RX (> 1s) caught by safety_tick
    cbmc_timer_val = 2000000U;
    safety_tick();
  }

  // Subsequent active TX actuation MUST be blocked for every event (both valid disengage and invalid CRC)
  if (event != 2U) {
    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "disengage/fault blocks subsequent HCA_01 torque");
  }
  if (event == 0U || event == 2U) {
    CANPacket_t tx_acc = nondet_can_packet_for(MSG_ACC_06, 0U, 8U);
    __CPROVER_assume(from_offset((GET_BYTES_LE(&tx_acc, 3, 2) & 0x7FFU) * 5U, 7220) != 3010);
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "brake or gas blocks subsequent active ACC_06");
  } else if (event == 3U) {
    CANPacket_t tx_btn = nondet_can_packet_for(MSG_GRA_ACC_01, 2U, 8U);
    __CPROVER_assume((tx_btn.data[2] & 0x9U) != 0U);
    __CPROVER_assert(!safety_tx_hook(&tx_btn), "cancel blocks subsequent GRA_ACC_01 Set/Resume TX");
  } else if (event == 4U) {
    CANPacket_t tx_acc7 = nondet_can_packet_for(MSG_ACC_07, 0U, 8U);
    __CPROVER_assume(from_offset(((GET_BYTES_LE(&tx_acc7, 6, 2) >> 5) & 0x7FFU) * 5U, 7220) != 3010);
    __CPROVER_assert(!safety_tx_hook(&tx_acc7), "main switch off blocks subsequent active ACC_07");
  }

  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
