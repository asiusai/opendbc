#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set 4-bit counter in low nibble of byte 1 (MQB/MLB/MEB standard).
static void mlb_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: set all 6 MLB RX checks to valid and fresh at cbmc_timer_val.
static void mlb_set_all_rx_valid(void) {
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

void proof_vw_mlb_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
#ifdef ALLOW_DEBUG
  int status = set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, param);

  __CPROVER_assert(status == 0, "SAFETY_VOLKSWAGEN_MLB init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.volkswagen_longitudinal, "MLB never enables longitudinal");
  __CPROVER_assert(!safety_a.state.volkswagen_brake_pedal_switch, "brake switch starts false");
  __CPROVER_assert(!safety_a.state.volkswagen_brake_pressure_detected, "brake pressure starts false");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 6, "6 MLB RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 4, "4 MLB TX messages");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");

  const RxCheck *rx = safety_a.setup.current_safety_config.rx_checks;
  __CPROVER_assert(rx[3].msg[0].addr == MSG_TSK_04 && rx[3].msg[0].bus == 1U,
                   "TSK_04 is monitored on bus 1");
  __CPROVER_assert(rx[5].msg[0].addr == MSG_LS_01 && rx[5].msg[0].len == 4U,
                   "LS_01 is monitored with length 4");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
#else
  // SAFETY_VOLKSWAGEN_MLB (25) is debug-only and must be rejected in release builds
  __CPROVER_assert(set_safety_hooks(25U, param) == -1,
                   "release build rejects SAFETY_VOLKSWAGEN_MLB");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls stay disallowed on rejected init");
#endif
}

#ifdef ALLOW_DEBUG
void proof_vw_mlb_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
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
  bool is_whitelisted = msg_matches(&msg, MSG_HCA_01, 0U, 8U) ||
                        msg_matches(&msg, MSG_LDW_02, 0U, 8U) ||
                        msg_matches(&msg, MSG_LS_01, 0U, 4U) ||
                        msg_matches(&msg, MSG_LS_01, 2U, 4U);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all MLB TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in MLB TX");
  }
  // MLB uses LS_01 (not MQB GRA_ACC_01) and never transmits longitudinal messages
  if (msg.addr == MSG_GRA_ACC_01 || msg.addr == MSG_ACC_06 || msg.addr == MSG_ACC_07) {
    __CPROVER_assert(!allowed, "MLB never transmits GRA_ACC_01, ACC_06, or ACC_07");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "MLB TX preserves dual-copy equality");
}

void proof_vw_mlb_tx_hca_01(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, param) == 0, "init succeeds");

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
  uint8_t hca_status = msg.data[4] & 0xFU;
  bool steer_req = (hca_status == 7U);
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
  // Rule 3: MLB requires HCA_01_Status_HCA == 7 for any non-zero torque
  if (!steer_req && (desired_torque != 0)) {
    __CPROVER_assert(!allowed, "non-zero HCA_01 torque without status 7 blocked");
  }
  // Rule 4: Allowed torque obeys max torque, rate, driver-fighting, and RT limits
  if (allowed) {
    __CPROVER_assert(desired_torque >= -300 && desired_torque <= 300,
                     "MLB HCA_01 torque bounded by +/-300");
    if (controls_before) {
      int hi_rl = safety_max_int(last_before, 0) + 9;
      int lo_rl = safety_min_int(last_before, 0) - 9;
      int drv_hi = safety_max_int(300 + ((60 + drv_max) * 3), 0);
      int drv_lo = safety_min_int(-300 + ((-60 + drv_min) * 3), 0);
      int hi_allowed = safety_min_int(hi_rl, safety_max_int(last_before - 10, drv_hi));
      int lo_allowed = safety_max_int(lo_rl, safety_min_int(last_before + 10, drv_lo));
      __CPROVER_assert(desired_torque <= hi_allowed && desired_torque >= lo_allowed,
                       "MLB HCA_01 torque obeys rate and driver-fighting limits");
      int rt_hi = safety_max_int(rt_before, 0) + 169;
      int rt_lo = safety_min_int(rt_before, 0) - 169;
      __CPROVER_assert(desired_torque <= rt_hi && desired_torque >= rt_lo,
                       "MLB HCA_01 torque obeys RT delta limit (+/-169)");
    }
  }
  // Rule 5: Reset trackers on violation or disengage
  if ((!allowed && !relay_before) || !controls_before) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "MLB HCA_01 violation or disengage resets torque trackers to 0");
  }
  // Rule 6: Non-vacuity — clean 9-unit step with status 7 while engaged MUST be allowed
  if (controls_before && !relay_before && steer_req && desired_torque == 9 &&
      last_before == 0 && rt_before == 0 && drv_max == 0 && drv_min == 0) {
    __CPROVER_assert(allowed, "clean active MLB HCA_01 torque step is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "MLB HCA_01 TX preserves dual-copy equality");
}

void proof_vw_mlb_tx_ls_01(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t bus = nondet_bool() ? 0U : 2U;
  CANPacket_t msg = nondet_can_packet_for(MSG_LS_01, bus, 4U);
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  bool set_btn = GET_BIT(&msg, 16U);
  bool resume_btn = GET_BIT(&msg, 19U);
  bool cancel_btn = GET_BIT(&msg, 13U);

  bool allowed = safety_tx_hook(&msg);

  bool expected = !relay_before && (controls_before || (!set_btn && !resume_btn));
  __CPROVER_assert(allowed == expected, "MLB LS_01 exact allow/block specification");

  if (!controls_before && cancel_btn && (set_btn || resume_btn)) {
    __CPROVER_assert(!allowed, "cancel cannot mask Set or Resume in LS_01 when disengaged");
  }
  if (!relay_before && !controls_before && cancel_btn && !set_btn && !resume_btn) {
    __CPROVER_assert(allowed, "cancel-only LS_01 allowed when disengaged");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "LS_01 TX preserves dual-copy equality");
}

void proof_vw_mlb_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  mlb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  // Rule 1: Invalid monitored RX message MUST exit controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid MLB RX always exits controls");
  }

  // Rule 2: Exact relay malfunction detection after transition timeout (> 1s)
  bool relay_tx_seen = (msg.bus == 0U) && ((msg.addr == MSG_HCA_01) || (msg.addr == MSG_LDW_02));
  if (cnt_before > 1U) {
    __CPROVER_assert(safety_a.state.relay_malfunction == relay_tx_seen,
                     "MLB relay malfunction detection exact (LS_01 excluded)");
  } else {
    __CPROVER_assert(!safety_a.state.relay_malfunction,
                     "no relay malfunction during 1s transition timeout");
  }

  // Rule 3: Dual-copy redundancy preserved
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "MLB RX preserves dual-copy equality");
}

void proof_vw_mlb_rx_bad_counter(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  mlb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  // All 6 MLB RX checks enforce the 4-bit counter (max_counter = 15)
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 6U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
  safety_a.state.rx_status[idx].last_counter = 0U;
  sync_safety_copies();

  uint8_t actual_cnt = volkswagen_mxb_get_counter(&msg);
  __CPROVER_assume(actual_cnt != 1U);

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "counter fault rejects MLB RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "counter fault always exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after fault");
}

void proof_vw_mlb_rx_disengage_and_engage(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  mlb_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 6U);

  if (scenario == 0U) {
    // Redundant brake: Motor_03 switch (bit 35) OR ESP_05 pressure (bit 26)
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    safety_a.state.volkswagen_brake_pedal_switch = nondet_bool();
    safety_a.state.volkswagen_brake_pressure_detected = nondet_bool();
    sync_safety_copies();

    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;
    bool sw_before = safety_a.state.volkswagen_brake_pedal_switch;
    bool pr_before = safety_a.state.volkswagen_brake_pressure_detected;

    if (nondet_bool()) {
      CANPacket_t msg = nondet_can_packet_for(MSG_MOTOR_03, 0U, 8U);
      mlb_set_counter_on_msg(&msg, 1U);
      bool sw_new = GET_BIT(&msg, 35U);
      bool gas_new = (msg.data[6] != 0U);
      __CPROVER_assert(safety_rx_hook(&msg), "Motor_03 accepted");
      bool brake_now = sw_new || pr_before;
      __CPROVER_assert(safety_a.state.brake_pressed == brake_now, "Motor_03 ORs with pressure");
      __CPROVER_assert(safety_a.state.gas_pressed == gas_new, "Motor_03 gas_pressed exact");
      if (brake_now && (!prev_brake || moving)) {
        __CPROVER_assert(!safety_a.state.controls_allowed, "brake switch rising/moving exits controls");
      }
    } else {
      CANPacket_t msg = nondet_can_packet_for(MSG_ESP_05, 0U, 8U);
      mlb_set_counter_on_msg(&msg, 1U);
      bool pr_new = GET_BIT(&msg, 26U);
      __CPROVER_assert(safety_rx_hook(&msg), "ESP_05 accepted");
      bool brake_now = sw_before || pr_new;
      __CPROVER_assert(safety_a.state.brake_pressed == brake_now, "ESP_05 ORs with switch");
      if (brake_now && (!prev_brake || moving)) {
        __CPROVER_assert(!safety_a.state.controls_allowed, "brake pressure rising/moving exits controls");
      }
    }
  } else if (scenario == 1U) {
    // ESP_03 four 12-bit wheel speeds
    CANPacket_t msg = nondet_can_packet_for(MSG_ESP_03, 0U, 8U);
    mlb_set_counter_on_msg(&msg, 1U);
    uint32_t speed = (GET_BYTES_LE(&msg, 2, 2) & 0xFFFU) +
                     (GET_BYTES_LE(&msg, 3, 2) >> 4) +
                     (GET_BYTES_LE(&msg, 5, 2) & 0xFFFU) +
                     (GET_BYTES_LE(&msg, 6, 2) >> 4);
    __CPROVER_assert(safety_rx_hook(&msg), "ESP_03 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == (speed > 0U), "ESP_03 vehicle_moving exact");
  } else if (scenario == 2U) {
    // LH_EPS_03 driver input torque
    CANPacket_t msg = nondet_can_packet_for(MSG_LH_EPS_03, 0U, 8U);
    mlb_set_counter_on_msg(&msg, 1U);
    int expected_trq = volkswagen_mlb_mqb_driver_input_torque(&msg);
    __CPROVER_assert(safety_rx_hook(&msg), "LH_EPS_03 accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_trq,
                     "LH_EPS_03 driver torque exact");
  } else if (scenario == 3U) {
    // TSK_04 on bus 1: cruise states 0..3
    safety_a.state.controls_allowed = nondet_bool();
    safety_a.state.cruise_engaged_prev = nondet_bool();
    sync_safety_copies();
    bool controls_before = safety_a.state.controls_allowed;
    bool prev_engaged = safety_a.state.cruise_engaged_prev;

    CANPacket_t msg = nondet_can_packet_for(MSG_TSK_04, 1U, 8U);
    mlb_set_counter_on_msg(&msg, 1U);
    uint8_t status = msg.data[7] >> 6;
    bool engaged = (status == 1U) || (status == 2U);

    __CPROVER_assert(safety_rx_hook(&msg), "TSK_04 on bus 1 accepted");
    bool expected_controls = engaged ? (controls_before || !prev_engaged) : false;
    __CPROVER_assert(safety_a.state.controls_allowed == expected_controls,
                     "TSK_04 engages on rising edge of {1,2} and exits on {0,3}");
  } else if (scenario == 4U) {
    // TSK_04 on bus 0 must be ignored (cannot engage or disengage controls)
    safety_a.state.controls_allowed = false;
    safety_a.state.cruise_engaged_prev = false;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(MSG_TSK_04, 0U, 8U);
    msg.data[7] = (1U << 6);  // engaged status on wrong bus
    mlb_set_counter_on_msg(&msg, 1U);
    __CPROVER_assert(safety_rx_hook(&msg), "unmonitored bus-0 TSK_04 does not fault");
    __CPROVER_assert(!safety_a.state.controls_allowed, "TSK_04 on bus 0 cannot engage controls");
  } else {
    // LS_01 cancel button (bit 13) exits controls
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(MSG_LS_01, 0U, 4U);
    mlb_set_counter_on_msg(&msg, 1U);
    bool cancel_now = GET_BIT(&msg, 13U);

    __CPROVER_assert(safety_rx_hook(&msg), "LS_01 accepted");
    __CPROVER_assert(safety_a.state.controls_allowed == !cancel_now,
                     "LS_01 cancel bit 13 exits controls exact");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after RX scenario");
}

void proof_vw_mlb_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, 0U) == 0, "init succeeds");

  // Part 1: Forwarding hook exact specification
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  bool relay = safety_a.state.relay_malfunction;
  if (relay || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay malfunction or non-{0,2} bus (including bus 1) blocks fwd");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards all messages to bus 2");
  } else {
    bool blocked = ((uint32_t)addr == MSG_HCA_01) || ((uint32_t)addr == MSG_LDW_02);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 -> 0 blocks HCA_01 and LDW_02 (forwards LS_01)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: safety_tick() 1s stale timeout across all 6 RX checks
  cbmc_timer_val = 2000000U;
  mlb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 6U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale MLB RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale MLB RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh MLB RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh MLB RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_vw_mlb_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_VOLKSWAGEN_MLB, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  mlb_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed = false;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.volkswagen_brake_pedal_switch = false;
  safety_a.state.volkswagen_brake_pressure_detected = false;
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1023);
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 6U);

  if (event == 0U) {
    // 1. Brake switch (Motor_03 bit 35) -> active HCA_01 and LS_01 Set/Resume blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_MOTOR_03, 0U, 8U);
    rx.data[4] |= (1U << 3);  // bit 35
    mlb_set_counter_on_msg(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "Motor_03 brake rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "brake switch blocks subsequent HCA_01 torque");

    CANPacket_t tx_ls = nondet_can_packet_for(MSG_LS_01, 2U, 4U);
    __CPROVER_assume(GET_BIT(&tx_ls, 16U) || GET_BIT(&tx_ls, 19U));
    __CPROVER_assert(!safety_tx_hook(&tx_ls), "brake switch blocks subsequent LS_01 Set/Resume TX");
  } else if (event == 1U) {
    // 2. Brake pressure (ESP_05 bit 26) -> active HCA_01 blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_ESP_05, 0U, 8U);
    rx.data[3] |= (1U << 2);  // bit 26
    mlb_set_counter_on_msg(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "ESP_05 brake pressure rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "brake pressure blocks subsequent HCA_01 torque");
  } else if (event == 2U) {
    // 3. Cancel button (LS_01 bit 13) -> active HCA_01 blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_LS_01, 0U, 4U);
    rx.data[1] |= (1U << 5);  // bit 13
    mlb_set_counter_on_msg(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "LS_01 cancel rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "cancel blocks subsequent HCA_01 torque");
  } else if (event == 3U) {
    // 4. TSK_04 (bus 1) cruise disengage (status == 0) -> active HCA_01 blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_TSK_04, 1U, 8U);
    rx.data[7] &= 0x3FU;  // acc_status = 0
    mlb_set_counter_on_msg(&rx, 1U);
    __CPROVER_assert(safety_rx_hook(&rx), "TSK_04 cruise off rx valid");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "TSK_04 cruise off blocks subsequent HCA_01 torque");
  } else if (event == 4U) {
    // 5. Counter fault on TSK_04 (bus 1) -> active HCA_01 blocked
    safety_a.state.rx_status[3].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[3].last_counter = 0U;
    sync_safety_copies();

    CANPacket_t rx = nondet_can_packet_for(MSG_TSK_04, 1U, 8U);
    mlb_set_counter_on_msg(&rx, 5U);
    __CPROVER_assert(!safety_rx_hook(&rx), "TSK_04 counter fault rejected");

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "counter fault blocks subsequent HCA_01 torque");
  } else {
    // 6. Stale RX (> 1s) caught by safety_tick -> active HCA_01 blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_hca = nondet_can_packet_for(MSG_HCA_01, 0U, 8U);
    __CPROVER_assume(volkswagen_mlb_mqb_steering_control_torque(&tx_hca) != 0);
    __CPROVER_assert(!safety_tx_hook(&tx_hca), "stale RX tick blocks subsequent HCA_01 torque");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
#endif  // ALLOW_DEBUG
