#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: map MEB CAN-FD byte length to DLC code.
static uint8_t meb_len_to_dlc(uint8_t len) {
  uint8_t dlc = 8U;
  if (len == 24U) {
    dlc = 12U;
  } else if (len == 32U) {
    dlc = 13U;
  } else if (len == 48U) {
    dlc = 14U;
  } else if (len == 64U) {
    dlc = 15U;
  }
  return dlc;
}

// Helper: set 4-bit counter in low nibble of byte 1.
static void meb_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: set all 7 MEB RX checks to valid and fresh at cbmc_timer_val.
static void meb_set_all_rx_valid(void) {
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

void proof_vw_meb_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param);

  __CPROVER_assert(status == 0, "SAFETY_VOLKSWAGEN_MEB init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.state.acc_main_on, "acc_main_on starts false");
  __CPROVER_assert(safety_a.state.curvature_state.steer_power_last == 0, "steer_power_last starts 0");
  __CPROVER_assert(safety_a.state.curvature_state.desired_last == 0, "desired_last starts 0");

  bool expect_alt = ((param & 2U) == 2U);
  __CPROVER_assert(safety_a.setup.volkswagen_meb_alt_crc == expect_alt,
                   "FLAG_VOLKSWAGEN_MEB_ALT_CRC exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 7, "7 MEB RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 7, "7 MEB TX messages");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");

  // Verify gen1 vs gen2 CAN-FD lengths on Motor_51 (idx 5) and ESC_51 (idx 6)
  const RxCheck *rx = safety_a.setup.current_safety_config.rx_checks;
  __CPROVER_assert(rx[5].msg[0].addr == MSG_Motor_51 && rx[5].msg[0].len == (expect_alt ? 48U : 32U),
                   "Motor_51 length matches gen1 vs gen2");
  __CPROVER_assert(rx[6].msg[0].addr == MSG_ESC_51 && rx[6].msg[0].len == (expect_alt ? 64U : 48U),
                   "ESC_51 length matches gen1 vs gen2");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_vw_meb_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 80000);
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -29105 &&
                   safety_a.state.curvature_state.desired_last <= 29105);
  safety_a.state.curvature_state.steer_power_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.steer_power_last >= 0 &&
                   safety_a.state.curvature_state.steer_power_last <= 125);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 1000U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 1000U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_whitelisted = msg_matches(&msg, MSG_HCA_03, 0U, 24U) ||
                        msg_matches(&msg, MSG_LDW_02, 0U, 8U) ||
                        msg_matches(&msg, MSG_KLR_01, 0U, 8U) ||
                        msg_matches(&msg, MSG_KLR_01, 2U, 8U) ||
                        msg_matches(&msg, MSG_ACC_19, 0U, 48U) ||
                        msg_matches(&msg, MSG_ACC_18, 0U, 32U) ||
                        msg_matches(&msg, MSG_TA_01, 0U, 8U);

  // Verify tx_hook_copy across ALL arbitrary packets and symbolic speeds (dual-copy wrapper
  // is verified in proof_vw_meb_tx_dual_copy to keep float SAT fast).
  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all MEB TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in MEB TX");
  }
  if (msg.addr == MSG_GRA_ACC_01) {
    __CPROVER_assert(!allowed, "MEB never transmits GRA_ACC_01");
  }
}

void proof_vw_meb_tx_dual_copy(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  int speed_choices[4] = {0, 10000, 25000, 40000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 4U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
    safety_a.state.vehicle_speed_2.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  safety_a.state.vehicle_speed_2.min = speed_choices[sidx];
  safety_a.state.vehicle_speed_2.max = speed_choices[sidx];
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -29105 &&
                   safety_a.state.curvature_state.desired_last <= 29105);
  safety_a.state.curvature_state.steer_power_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.steer_power_last >= 0 &&
                   safety_a.state.curvature_state.steer_power_last <= 125);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 1000U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 1000U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool is_whitelisted = msg_matches(&msg, MSG_HCA_03, 0U, 24U) ||
                        msg_matches(&msg, MSG_LDW_02, 0U, 8U) ||
                        msg_matches(&msg, MSG_KLR_01, 0U, 8U) ||
                        msg_matches(&msg, MSG_KLR_01, 2U, 8U) ||
                        msg_matches(&msg, MSG_ACC_19, 0U, 48U) ||
                        msg_matches(&msg, MSG_ACC_18, 0U, 32U) ||
                        msg_matches(&msg, MSG_TA_01, 0U, 8U);

  bool allowed = safety_tx_hook(&msg);
  if (!is_whitelisted || safety_a.state.relay_malfunction) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted and relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality with zero redundancy faults");
}

void proof_vw_meb_tx_hca_03(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 80000);
  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -29105 &&
                   safety_a.state.curvature_state.desired_last <= 29105);
  safety_a.state.curvature_state.steer_power_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.steer_power_last >= 0 &&
                   safety_a.state.curvature_state.steer_power_last <= 125);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 1000U &&
                   safety_a.state.curvature_state.rt_msgs_prev <= 1000U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();

  CANPacket_t msg = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  int desired_curv = sign_magnitude(GET_BYTES_LE(&msg, 3, 2) & 0x7FFFU, !GET_BIT(&msg, 39U));
  bool steer_req = (((msg.data[1] >> 4) & 0x0FU) == 4U);
  int steer_power = (int)msg.data[2];
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int power_last_before = safety_a.state.curvature_state.steer_power_last;
  int curv_last_before = safety_a.state.curvature_state.desired_last;
  uint32_t rt_total_before = safety_a.state.curvature_state.rt_msgs + safety_a.state.curvature_state.rt_msgs_prev;
  int speed1_before = safety_a.state.vehicle_speed.values[0];
  int speed2_before = safety_a.state.vehicle_speed_2.values[0];

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay malfunction blocks HCA_03
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks HCA_03");
  }
  // Rule 2: Power cap (> 125) ALWAYS blocked
  if (steer_power > 125) {
    __CPROVER_assert(!allowed, "steer_power > 125 always blocked");
  }
  // Rule 3: Inactive request (RequestStatus != 4) requires 0 curvature AND 0 power
  if (!steer_req && (desired_curv != 0 || steer_power != 0)) {
    __CPROVER_assert(!allowed, "inactive HCA_03 requires 0 curvature and 0 power");
  }
  // Rule 4: Absolute curvature cap (+/-29105) ALWAYS enforced, including during wind-down
  if (desired_curv > 29105 || desired_curv < -29105) {
    __CPROVER_assert(!allowed, "curvature outside +/-29105 always blocked");
  }
  // Rule 5: When controls are disallowed (before or via speed mismatch), non-zero power MUST strictly decrease
  if (!safety_a.state.controls_allowed && (steer_power != 0) && (steer_power >= power_last_before)) {
    __CPROVER_assert(!allowed, "disengaged HCA_03 blocks steady or rising steer_power");
  }
  // Rule 6: RT message flood (> 16 msgs / 250ms) blocked when active
  if (steer_req && rt_total_before > 16U) {
    __CPROVER_assert(!allowed, "RT curvature flood (>16) blocked");
  }
  // Rule 7: Any curvature/power violation resets both desired_last and steer_power_last to 0
  if (!allowed && !relay_before) {
    __CPROVER_assert(safety_a.state.curvature_state.desired_last == 0 &&
                     safety_a.state.curvature_state.steer_power_last == 0,
                     "rejected HCA_03 resets desired_last and steer_power_last to 0");
  }
  // Rule 8: Non-vacuity — clean 0-curvature active command while engaged MUST be allowed
  if (controls_before && !relay_before && steer_req && desired_curv == 0 &&
      steer_power == 50 && curv_last_before == 0 && rt_total_before == 0U &&
      speed1_before == speed2_before) {
    __CPROVER_assert(allowed, "clean active HCA_03 command is allowed (non-vacuous)");
  }
}

void proof_vw_meb_tx_hca_03_iso_and_speed_mismatch(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, 0U) == 0, "init succeeds");

  if (nondet_bool()) {
    // Part 1: ISO 11270 highway lateral accel and jerk bounds over all symbolic speeds [30, 80] m/s
    safety_a.state.controls_allowed = true;
    safety_a.state.relay_malfunction = false;
    int spd = nondet_int();
    __CPROVER_assume(spd >= 30000 && spd <= 80000);
    for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
      safety_a.state.vehicle_speed.values[i] = spd;
      safety_a.state.vehicle_speed_2.values[i] = spd;
    }
    safety_a.state.vehicle_speed.min = spd;
    safety_a.state.vehicle_speed.max = spd;
    safety_a.state.vehicle_speed_2.min = spd;
    safety_a.state.vehicle_speed_2.max = spd;
    safety_a.state.curvature_state.desired_last = nondet_int();
    __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -29105 &&
                     safety_a.state.curvature_state.desired_last <= 29105);
    safety_a.state.curvature_state.steer_power_last = 50;
    safety_a.state.curvature_state.rt_msgs = 0U;
    safety_a.state.curvature_state.rt_msgs_prev = 0U;
    safety_a.state.curvature_state.ts_check_last = 0U;

    CANPacket_t msg = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
    cbmc_timer_val = 20000U;
    safety_ts = cbmc_timer_val;

    int desired_curv = sign_magnitude(GET_BYTES_LE(&msg, 3, 2) & 0x7FFFU, !GET_BIT(&msg, 39U));
    bool steer_req = (((msg.data[1] >> 4) & 0x0FU) == 4U);
    int curv_last_before = safety_a.state.curvature_state.desired_last;

    current_copy = &safety_a;
    bool allowed = tx_hook_copy(&msg);

    if (allowed && steer_req) {
      __CPROVER_assert(desired_curv >= -638 && desired_curv <= 638,
                       "MEB highway curvature bounded by ISO lateral accel");
      int delta = desired_curv - curv_last_before;
      __CPROVER_assert(delta >= -14 && delta <= 14,
                       "MEB highway curvature rate bounded by ISO lateral jerk");
    }
  } else {
    // Part 2: Redundant speed mismatch (> 2 m/s) between ESC_51 and ESP_21 exits controls on HCA_03 TX
    safety_a.state.controls_allowed = true;
    safety_a.state.relay_malfunction = false;
    int s1 = nondet_int();
    __CPROVER_assume(s1 >= 0 && s1 <= 80000);
    int k2 = nondet_int();
    __CPROVER_assume(k2 >= 0 && k2 <= 640);
    int s2 = k2 * 125;  // exact 0.125 m/s IEEE-754 grid over [0, 80] m/s
    for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
      safety_a.state.vehicle_speed.values[i] = s1;
      safety_a.state.vehicle_speed_2.values[i] = s2;
    }
    safety_a.state.vehicle_speed.min = s1;
    safety_a.state.vehicle_speed.max = s1;
    safety_a.state.vehicle_speed_2.min = s2;
    safety_a.state.vehicle_speed_2.max = s2;

    CANPacket_t msg = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
    safety_ts = 0U;
    current_copy = &safety_a;
    (void)tx_hook_copy(&msg);

    int delta = s2 - s1;
    if (delta > 2000 || delta < -2000) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "speed mismatch > 2 m/s exits controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed, "matching speeds preserve controls");
    }
  }
}

void proof_vw_meb_tx_hca_03_fixed_bug_regressions(void) {
  // Both fixed-bug regressions from proof_fixed_bugs.c verified end-to-end with dual-copy safety_tx_hook:
  // (a) A rejected HCA_03 frame must never poison steer_power_last (neither from cold start nor mid-wind-down).
  // (b) Disengaged wind-down frames must obey max_curvature (+/-29105) and strictly decrease power.
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, 0U) == 0, "meb init");
  __CPROVER_assert(!safety_a.state.controls_allowed, "starts disengaged");
  __CPROVER_assert(safety_a.state.curvature_state.steer_power_last == 0, "starts with 0 steer power");

  // Regression 1a: Cold-start disengaged — two consecutive arbitrary HCA_03 frames
  CANPacket_t f1 = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  CANPacket_t f2 = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  cbmc_timer_val = 0U;
  (void)safety_tx_hook(&f1);
  bool allowed2 = safety_tx_hook(&f2);

  if (allowed2) {
    bool steer_req2 = (((f2.data[1] >> 4) & 0x0FU) == 4U);
    int power2 = (int)f2.data[2];
    int curv2 = sign_magnitude(GET_BYTES_LE(&f2, 3, 2) & 0x7FFFU, !GET_BIT(&f2, 39U));
    __CPROVER_assert(!(steer_req2 && power2 > 0),
                     "rejected HCA_03 cannot poison steer_power_last from cold start");
    __CPROVER_assert(curv2 >= -29105 && curv2 <= 29105,
                     "HCA_03 always enforces max_curvature");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 1a");

  // Regression 1b: Mid-wind-down — a rejected steady/rising frame resets steer_power_last to 0,
  // blocking any subsequent non-zero wind-down frame.
  int init_power = nondet_int();
  __CPROVER_assume(init_power >= 1 && init_power <= 125);
  safety_a.state.controls_allowed = false;
  safety_a.state.curvature_state.steer_power_last = init_power;
  safety_a.state.curvature_state.desired_last = 0;
  safety_a.state.curvature_state.rt_msgs = 0U;
  safety_a.state.curvature_state.rt_msgs_prev = 0U;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 10000;
    safety_a.state.vehicle_speed_2.values[i] = 10000;
  }
  safety_a.state.vehicle_speed.min = 10000;
  safety_a.state.vehicle_speed.max = 10000;
  safety_a.state.vehicle_speed_2.min = 10000;
  safety_a.state.vehicle_speed_2.max = 10000;
  sync_safety_copies();

  CANPacket_t bad = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  __CPROVER_assume((int)bad.data[2] >= init_power);
  __CPROVER_assert(!safety_tx_hook(&bad), "steady/rising disengaged power rejected");
  __CPROVER_assert(safety_a.state.curvature_state.steer_power_last == 0,
                   "rejected wind-down resets steer_power_last to 0");

  CANPacket_t after_bad = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  if (safety_tx_hook(&after_bad)) {
    __CPROVER_assert((int)after_bad.data[2] == 0, "no non-zero power allowed after wind-down violation");
  }

  // Regression 2: Legitimate disengaged wind-down MUST obey max_curvature and strictly decrease power
  safety_a.state.controls_allowed = false;
  safety_a.state.curvature_state.steer_power_last = init_power;
  safety_a.state.curvature_state.desired_last = 0;
  safety_a.state.curvature_state.rt_msgs = 0U;
  safety_a.state.curvature_state.rt_msgs_prev = 0U;
  sync_safety_copies();

  CANPacket_t wd = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
  if (safety_tx_hook(&wd)) {
    int wd_curv = sign_magnitude(GET_BYTES_LE(&wd, 3, 2) & 0x7FFFU, !GET_BIT(&wd, 39U));
    int wd_power = (int)wd.data[2];
    __CPROVER_assert(wd_curv >= -29105 && wd_curv <= 29105,
                     "MEB wind-down enforces max_curvature");
    __CPROVER_assert(wd_power == 0 || wd_power < init_power,
                     "MEB wind-down enforces strictly decreasing power");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after regressions");
}

void proof_vw_meb_tx_acc_18(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(MSG_ACC_18, 0U, 13U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool gas_prev = safety_a.state.gas_pressed_prev;
  bool relay_before = safety_a.state.relay_malfunction;

  int desired_accel = from_offset((GET_BYTES_LE(&msg, 3, 2) & 0x7FFU) * 5U, 7220);
  uint8_t hold_type = (msg.data[9] >> 5) & 0x07U;
  bool acc_anfahren = GET_BIT(&msg, 56U);
  bool acc_anhalten = GET_BIT(&msg, 57U);
  uint8_t acc_status = (msg.data[7] >> 4) & 0x07U;

  bool allowed = safety_tx_hook(&msg);

  // Exact specification across all 4 ACC_18 safety checks
  bool accel_ok = (desired_accel == 3010) ||
                  (controls_before && (desired_accel == 0)) ||
                  (controls_before && !gas_prev && (desired_accel >= -3500) && (desired_accel <= 2000));
  bool hold_ok = (hold_type == VOLKSWAGEN_MEB_HMS_KEINE_ANFORDERUNG) ||
                 (hold_type == VOLKSWAGEN_MEB_HMS_LOESEN_UEBER_RAMPE) ||
                 (controls_before && ((hold_type == VOLKSWAGEN_MEB_HMS_HALTEN) ||
                                      (hold_type == VOLKSWAGEN_MEB_HMS_ANFAHREN)));
  bool drive_hold_ok = controls_before || (!acc_anfahren && !acc_anhalten);
  bool status_ok = controls_before ||
                   ((acc_status != VOLKSWAGEN_MEB_ACC_AKTIV_REGELT) &&
                    (acc_status != VOLKSWAGEN_MEB_ACC_OVERRIDE));

  __CPROVER_assert(allowed == (!relay_before && accel_ok && hold_ok && drive_hold_ok && status_ok),
                   "MEB ACC_18 exact allow/block specification");

  // Explicit safety invariants
  if (hold_type != 0U && hold_type != 1U && hold_type != 4U && hold_type != 5U) {
    __CPROVER_assert(!allowed, "PARKEN and disallowed hold_type values are always blocked");
  }
  if (!controls_before && desired_accel != 3010) {
    __CPROVER_assert(!allowed, "disengaged ACC_18 blocks all accel except inactive (3010), including 0");
  }
  if (controls_before && gas_prev && desired_accel != 3010 && desired_accel != 0) {
    __CPROVER_assert(!allowed, "gas override allows only 0 or inactive accel");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "ACC_18 TX preserves dual-copy equality");
}

void proof_vw_meb_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  meb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 80000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(0, 80000);
  safety_a.state.curvature_state.meas = nondet_valid_sample(-29105, 29105);
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  // Use rx_hook_copy for full arbitrary packet + 64-byte CRC-8 + float speed math;
  // dual-copy equality is verified across all 7 monitored messages in the RX scenarios.
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  // Rule 1: Any invalid monitored RX message MUST exit controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid MEB RX always exits controls");
  }

  // Rule 2: Exact relay malfunction detection after transition timeout (> 1s)
  bool relay_tx_seen = ((msg.bus == 0U) &&
                        ((msg.addr == MSG_HCA_03) || (msg.addr == MSG_LDW_02) ||
                         (msg.addr == MSG_ACC_19) || (msg.addr == MSG_ACC_18) ||
                         (msg.addr == MSG_TA_01))) ||
                       ((msg.bus == 2U) && (msg.addr == MSG_KLR_01));
  if (cnt_before > 1U) {
    __CPROVER_assert(safety_a.state.relay_malfunction == relay_tx_seen,
                     "MEB relay malfunction detection exact");
  } else {
    __CPROVER_assert(!safety_a.state.relay_malfunction,
                     "no relay malfunction during 1s transition timeout");
  }
}

void proof_vw_meb_rx_bad_checksum_and_counter(void) {
  uint16_t param = nondet_bool() ? 2U : 0U;  // gen2 ALT_CRC vs gen1
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  meb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;

  // Part 1: Universal symbolic proof over ALL 64 unconstrained bytes across all 7 MEB RX checks.
  // Single CRC-8 evaluation via rx_hook_copy avoids SAT circuit-equivalence blowup.
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 7U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  __CPROVER_assert(!m->ignore_checksum && !m->ignore_counter && m->max_counter == 15U,
                   "every MEB RX check enforces CRC-8 and 4-bit counter");

  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, meb_len_to_dlc((uint8_t)m->len));
  safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
  safety_a.state.rx_status[idx].last_counter = 0U;
  uint8_t actual_cnt = volkswagen_mxb_get_counter(&msg);

  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!safety_a.state.rx_status[idx].valid_checksum) {
    __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                     "bad CRC-8 rejects MEB RX and exits controls");
  }
  if (actual_cnt != 1U) {
    __CPROVER_assert(!valid && !safety_a.state.controls_allowed,
                     "counter fault (4 -> 5) rejects MEB RX and exits controls even with valid CRC");
  }
  __CPROVER_assert(valid == (safety_a.state.rx_status[idx].valid_checksum && (actual_cnt == 1U)),
                   "MEB RX acceptance exact on CRC and counter");

  // Part 2: Exact CRC-8 and gen2 ALT-CRC byte verification (all 256 possible data[0] values,
  // concrete non-zero payload so CRC-8 constant-folds, dual-copy safety_rx_hook).
  meb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  CANPacket_t cmsg;
  cmsg.fd = 1U;
  cmsg.bus = 0U;
  cmsg.data_len_code = meb_len_to_dlc((uint8_t)m->len);
  cmsg.rejected = 0U;
  cmsg.returned = 0U;
  cmsg.extended = 0U;
  cmsg.addr = m->addr;
  cmsg.checksum = 0U;
  for (uint32_t i = 0U; i < CANPACKET_DATA_SIZE_MAX; i++) {
    cmsg.data[i] = 0x5AU;
  }
  cmsg.data[0] = nondet_uint8_t();
  meb_set_counter_on_msg(&cmsg, 1U);

  uint8_t std_crc = (uint8_t)volkswagen_meb_compute_crc(&cmsg);
  bool has_alt = (param == 2U) && (idx == 3U || idx == 5U || idx == 6U);
  uint8_t alt_crc = std_crc;
  if (has_alt) {
    if (idx == 3U) {
      alt_crc = volkswagen_compute_crc(&cmsg, 28U, 0x71U);  // QFK_01 alt salt[1]
    } else if (idx == 5U) {
      alt_crc = volkswagen_compute_crc(&cmsg, 44U, 0xB1U);  // Motor_51 alt salt[1]
    } else {
      alt_crc = volkswagen_compute_crc(&cmsg, 60U, 0xDCU);  // ESC_51 alt salt[1]
    }
    __CPROVER_assert(alt_crc != std_crc, "gen2 alt CRC distinct from std CRC (non-vacuous)");
  }

  bool cvalid = safety_rx_hook(&cmsg);
  bool expect_ok = (cmsg.data[0] == std_crc) || (has_alt && (cmsg.data[0] == alt_crc));
  __CPROVER_assert(cvalid == expect_ok, "exact CRC-8 / gen2 ALT-CRC acceptance over all 256 byte values");
  if (!cvalid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "wrong CRC byte exits controls");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "dual-copy equality preserved");
}

void proof_vw_meb_rx_disengage_and_engage(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  meb_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 7U);

  CANPacket_t msg;
  bool prev_brake = false;
  bool moving = false;
  bool controls_before = false;
  bool main_on_before = false;
  bool set_prev = false;
  bool res_prev = false;

  if (scenario == 0U) {
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    prev_brake = safety_a.state.brake_pressed_prev;
    moving = safety_a.state.vehicle_moving;
    msg = nondet_can_packet_for(MSG_MOTOR_14, 0U, 8U);
  } else if (scenario == 1U) {
    safety_a.state.controls_allowed = nondet_bool();
    controls_before = safety_a.state.controls_allowed;
    msg = nondet_can_packet_for(MSG_Motor_51, 0U, 13U);
  } else if (scenario == 2U) {
    safety_a.state.controls_allowed = nondet_bool();
    safety_a.state.acc_main_on = nondet_bool();
    safety_a.state.volkswagen_set_button_prev = nondet_bool();
    safety_a.state.volkswagen_resume_button_prev = nondet_bool();
    controls_before = safety_a.state.controls_allowed;
    main_on_before = safety_a.state.acc_main_on;
    set_prev = safety_a.state.volkswagen_set_button_prev;
    res_prev = safety_a.state.volkswagen_resume_button_prev;
    msg = nondet_can_packet_for(MSG_GRA_ACC_01, 0U, 8U);
  } else if (scenario == 3U) {
    msg = nondet_can_packet_for(MSG_QFK_01, 0U, 13U);
  } else if (scenario == 4U) {
    msg = nondet_can_packet_for(MSG_ESP_21, 0U, 8U);
  } else if (scenario == 5U) {
    msg = nondet_can_packet_for(MSG_LH_EPS_03, 0U, 8U);
  } else {
    msg = nondet_can_packet_for(MSG_ESC_51, 0U, 14U);
  }

  // Single CRC-8 evaluation over fully unconstrained 64-byte packet via rx_hook_copy
  meb_set_counter_on_msg(&msg, 1U);
  safety_ts = cbmc_timer_val;
  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid MEB RX exits controls");
  } else if (scenario == 0U) {
    bool brake_now = GET_BIT(&msg, 28U);
    __CPROVER_assert(safety_a.state.brake_pressed == brake_now, "Motor_14 brake_pressed exact");
    if (brake_now && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake rising/moving exits controls");
    }
  } else if (scenario == 1U) {
    uint8_t status = msg.data[11] & 0x07U;
    bool main_on = (status == 2U) || (status == 3U) || (status == 4U) || (status == 5U);
    bool expected_gas = ((GET_BYTES_LE(&msg, 1, 2) >> 4) & 0x1FFU) > 0U;
    __CPROVER_assert(safety_a.state.acc_main_on == main_on, "Motor_51 acc_main_on exact");
    __CPROVER_assert(safety_a.state.controls_allowed == (controls_before && main_on),
                     "Motor_51 exits on !acc_main_on and never engages");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "Motor_51 gas_pressed exact");
  } else if (scenario == 2U) {
    bool set_now = GET_BIT(&msg, 16U);
    bool res_now = GET_BIT(&msg, 19U);
    bool cancel_now = GET_BIT(&msg, 13U);
    bool falling_engage = main_on_before && ((set_prev && !set_now) || (res_prev && !res_now));
    bool expected_controls = !cancel_now && (controls_before || falling_engage);
    __CPROVER_assert(safety_a.state.controls_allowed == expected_controls,
                     "MEB GRA_ACC_01 engage/cancel exact");
  } else if (scenario == 3U) {
    int expected_curv = sign_magnitude(GET_BYTES_LE(&msg, 5, 2) & 0x7FFFU, !GET_BIT(&msg, 55U));
    __CPROVER_assert(safety_a.state.curvature_state.meas.values[0] == expected_curv,
                     "QFK_01 measured curvature exact");
  } else if (scenario == 4U) {
    uint32_t raw = GET_BYTES_LE(&msg, 4, 2);
    __CPROVER_assert(safety_a.state.vehicle_speed_2.values[0] >= 0 &&
                     safety_a.state.vehicle_speed_2.values[0] <= 182042,
                     "ESP_21 speed_2 bounded in [0, 182042]");
    if (raw == 0U) {
      __CPROVER_assert(safety_a.state.vehicle_speed_2.values[0] == 0, "ESP_21 zero raw -> 0 mm/s");
    }
    if (raw == 3600U) {
      __CPROVER_assert(safety_a.state.vehicle_speed_2.values[0] == 10000, "ESP_21 36 kph -> 10000 mm/s");
    }
  } else if (scenario == 5U) {
    int expected_trq = volkswagen_mlb_mqb_driver_input_torque(&msg);
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_trq,
                     "LH_EPS_03 driver torque exact");
  } else {
    uint32_t fl = GET_BYTES_LE(&msg, 8, 2);
    uint32_t fr = GET_BYTES_LE(&msg, 10, 2);
    uint32_t rl = GET_BYTES_LE(&msg, 12, 2);
    uint32_t rr = GET_BYTES_LE(&msg, 14, 2);
    __CPROVER_assert(safety_a.state.vehicle_moving == ((fl | fr | rl | rr) != 0U),
                     "ESC_51 vehicle_moving exact");
  }
}

void proof_vw_meb_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, param) == 0, "init succeeds");

  // Part 1: Forwarding hook exact specification for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    bool blocked = ((uint32_t)addr == MSG_KLR_01);
    __CPROVER_assert(dst == (blocked ? -1 : 2), "bus 0 -> 2 blocks only KLR_01");
  } else {
    bool blocked = ((uint32_t)addr == MSG_HCA_03) || ((uint32_t)addr == MSG_LDW_02) ||
                   ((uint32_t)addr == MSG_ACC_19) || ((uint32_t)addr == MSG_ACC_18) ||
                   ((uint32_t)addr == MSG_TA_01);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 -> 0 static blocking exact (KLR_01 forwarded)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: safety_tick() 1s stale timeout across all 7 RX checks
  cbmc_timer_val = 2000000U;
  meb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 7U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale MEB RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale MEB RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh MEB RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh MEB RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_vw_meb_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MEB, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  meb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.acc_main_on = true;
  safety_a.state.brake_pressed = false;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.gas_pressed = false;
  safety_a.state.gas_pressed_prev = false;
  safety_a.state.curvature_state.steer_power_last = 50;
  safety_a.state.curvature_state.desired_last = 0;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 15000;
    safety_a.state.vehicle_speed_2.values[i] = 15000;
  }
  safety_a.state.vehicle_speed.min = 15000;
  safety_a.state.vehicle_speed.max = 15000;
  safety_a.state.vehicle_speed_2.min = 15000;
  safety_a.state.vehicle_speed_2.max = 15000;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 6U);

  if (event < 5U) {
    CANPacket_t rx;

    if (event == 0U) {
      // 1. Brake press (Motor_14)
      rx = nondet_can_packet_for(MSG_MOTOR_14, 0U, 8U);
      rx.data[3] |= (1U << 4);  // bit 28
    } else if (event == 1U) {
      // 2. Redundant speed mismatch (ESP_21 reports 25 m/s vs 15 m/s)
      rx = nondet_can_packet_for(MSG_ESP_21, 0U, 8U);
      rx.data[4] = (uint8_t)(9000U & 0xFFU);
      rx.data[5] = (uint8_t)(9000U >> 8);
    } else if (event == 2U) {
      // 3. Gas press (Motor_51 with TSK_Status = 3)
      rx = nondet_can_packet_for(MSG_Motor_51, 0U, 13U);
      rx.data[11] = (uint8_t)((rx.data[11] & ~0x07U) | 3U);
      __CPROVER_assume(((GET_BYTES_LE(&rx, 1, 2) >> 4) & 0x1FFU) > 0U);
    } else if (event == 3U) {
      // 4. Cancel button (GRA_ACC_01)
      rx = nondet_can_packet_for(MSG_GRA_ACC_01, 0U, 8U);
      rx.data[1] |= (1U << 5);  // bit 13 (GRA_Abbrechen)
    } else {
      // 5. Bad CRC on Motor_14
      rx = nondet_can_packet_for(MSG_MOTOR_14, 0U, 8U);
    }

    // Single CRC-8 evaluation via rx_hook_copy over unconstrained bytes, then sync into dual-copy TX
    meb_set_counter_on_msg(&rx, 1U);
    safety_ts = cbmc_timer_val;
    current_copy = &safety_a;
    bool rx_valid = rx_hook_copy(&rx);
    if (event == 4U) {
      __CPROVER_assume(!safety_a.state.rx_status[1].valid_checksum);
      __CPROVER_assert(!rx_valid, "bad Motor_14 CRC rejected");
    }
    sync_safety_copies();
  } else {
    // 6. Stale RX (> 1s) caught by safety_tick
    cbmc_timer_val = 2000000U;
    safety_tick();
  }

  // Subsequent active TX actuation MUST be blocked for every event
  if (event == 0U || event == 2U || event == 3U || event == 4U || event == 5U) {
    CANPacket_t tx_acc = nondet_can_packet_for(MSG_ACC_18, 0U, 13U);
    int desired = from_offset((GET_BYTES_LE(&tx_acc, 3, 2) & 0x7FFU) * 5U, 7220);
    if (event == 2U) {
      __CPROVER_assume(desired != 3010 && desired != 0);
    } else if (event == 3U) {
      __CPROVER_assume(GET_BIT(&tx_acc, 56U) || GET_BIT(&tx_acc, 57U));
    } else if (event == 5U) {
      __CPROVER_assume(((tx_acc.data[7] >> 4) & 0x07U) == VOLKSWAGEN_MEB_ACC_AKTIV_REGELT);
    } else {
      __CPROVER_assume(desired != 3010);
    }
    __CPROVER_assert(!safety_tx_hook(&tx_acc), "disengage/fault/gas blocks active ACC_18");
  }
  if (event == 0U || event == 1U || event == 5U) {
    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_03, 0U, 12U);
    __CPROVER_assume((int)tx_hca.data[2] >= 50);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "disengage/mismatch/stale blocks steady/rising HCA_03 power");
    __CPROVER_assert(!safety_a.state.controls_allowed, "controls disallowed after event");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
