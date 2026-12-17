#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: populate a valid Subaru additive checksum on byte 0.
static void subaru_set_valid_checksum(CANPacket_t *msg) {
  msg->data[0] = (uint8_t)subaru_compute_checksum(msg);
}

// Helper: set the 4-bit rolling counter in byte 1 low nibble.
static void subaru_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[1] = (uint8_t)((msg->data[1] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: mark all 5 Subaru RX checks valid and fresh at cbmc_timer_val.
static void subaru_set_all_rx_valid(void) {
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

void proof_subaru_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_SUBARU, param);

  bool expected_gen2 = (param & 1U) == 1U;
  uint8_t expected_alt_bus = expected_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;

  __CPROVER_assert(status == 0, "SAFETY_SUBARU init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.subaru_gen2 == expected_gen2, "GEN2 flag exact");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Subaru RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 5, "5 Subaru TX messages");
  // Verify alt_bus routing on RX checks (Wheel_Speeds, Brake_Status, CruiseControl) and ES_Distance TX
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[0].msg[0].bus == SUBARU_MAIN_BUS,
                   "Throttle always on bus 0");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[1].msg[0].bus == SUBARU_MAIN_BUS,
                   "Steering_Torque always on bus 0");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[2].msg[0].bus == expected_alt_bus,
                   "Wheel_Speeds on alt_bus");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[3].msg[0].bus == expected_alt_bus,
                   "Brake_Status on alt_bus");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[4].msg[0].bus == expected_alt_bus,
                   "CruiseControl on alt_bus");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[4].addr == MSG_SUBARU_ES_Distance &&
                   safety_a.setup.current_safety_config.tx_msgs[4].bus == expected_alt_bus &&
                   !safety_a.setup.current_safety_config.tx_msgs[4].check_relay,
                   "ES_Distance TX on alt_bus without check_relay");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_subaru_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1024);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -2047 && safety_a.state.desired_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -2047 && safety_a.state.rt_torque_last <= 2047);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 5);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  uint8_t alt_bus = safety_a.setup.subaru_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;
  bool is_ui_msg = msg_matches(&msg, MSG_SUBARU_ES_DashStatus, SUBARU_MAIN_BUS, 8U) ||
                   msg_matches(&msg, MSG_SUBARU_ES_LKAS_State, SUBARU_MAIN_BUS, 8U) ||
                   msg_matches(&msg, MSG_SUBARU_ES_Infotainment, SUBARU_MAIN_BUS, 8U);
  bool is_whitelisted = msg_matches(&msg, MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U) ||
                        msg_matches(&msg, MSG_SUBARU_ES_Distance, alt_bus, 8U) ||
                        is_ui_msg;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Subaru TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Subaru TX");
  }
  if (is_ui_msg) {
    __CPROVER_assert(allowed == !relay_before, "UI/status TX messages allowed if and only if no relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_subaru_tx_steering_0x122(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1024);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -2047 && safety_a.state.desired_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -2047 && safety_a.state.rt_torque_last <= 2047);
  safety_a.state.valid_steer_req_count = nondet_int();
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 20);
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 5);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = -1 * to_signed((GET_BYTES_LE(&msg, 0, 4) >> 16) & 0x1FFFU, 13);
  bool steer_req = GET_BIT(&msg, 29U);
  bool gen2 = safety_a.setup.subaru_gen2;
  int cap = gen2 ? 1000 : 2047;
  int rate_up = gen2 ? 40 : 50;
  int rate_down = gen2 ? 40 : 70;

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int valid_before = safety_a.state.valid_steer_req_count;
  int invalid_before = safety_a.state.invalid_steer_req_count;
  int drv_min = safety_a.state.torque_driver.min;
  int drv_max = safety_a.state.torque_driver.max;
  uint32_t mismatch_elapsed = safety_get_ts_elapsed(cbmc_timer_val, safety_a.state.ts_steer_req_mismatch_last);

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction blocks steering
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x122 TX");
  }
  // Rule 2: No non-zero torque when controls disallowed
  if (!controls_before && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
  }
  // Rule 3: Any allowed non-zero torque obeys Gen1/Gen2 cap, rate, driver opposition, RT, and steer_req cut rules
  if (allowed && desired_torque != 0) {
    __CPROVER_assert(controls_before, "non-zero torque requires controls_allowed");
    __CPROVER_assert(desired_torque >= -cap && desired_torque <= cap, "torque within Gen1/Gen2 cap");
    __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + rate_up &&
                     desired_torque >= safety_min_int(last_before, 0) - rate_up,
                     "torque obeys rate_up limit");
    int driver_max_limit = cap + ((60 + drv_max) * 50);
    int driver_min_limit = -cap + ((-60 + drv_min) * 50);
    int highest_allowed = safety_min_int(safety_max_int(last_before, 0) + rate_up,
                                         safety_max_int(last_before - rate_down, safety_max_int(driver_max_limit, 0)));
    int lowest_allowed = safety_max_int(safety_min_int(last_before, 0) - rate_up,
                                        safety_min_int(last_before + rate_down, safety_min_int(driver_min_limit, 0)));
    __CPROVER_assert(desired_torque <= highest_allowed && desired_torque >= lowest_allowed,
                     "torque obeys driver opposition and rate_down limits");
    __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 940 &&
                     desired_torque >= safety_min_int(rt_before, 0) - 940,
                     "torque obeys RT delta +/-940");
    if (!steer_req) {
      __CPROVER_assert(invalid_before == 0 && valid_before >= 7 && mismatch_elapsed >= 144000U,
                       "steer_req cut allowed only for 1 frame after >=7 valid frames and >=144ms");
    }
  }
  // Rule 4: Consecutive/early/too-frequent steer_req cuts are blocked
  if (!steer_req && desired_torque != 0 &&
      (invalid_before >= 1 || valid_before < 7 || mismatch_elapsed < 144000U)) {
    __CPROVER_assert(!allowed, "disallowed steer_req cut blocked");
  }
  // Rule 5: Violation or !controls_allowed resets steering state
  if (!controls_before || (!relay_before && !allowed)) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 &&
                     safety_a.state.rt_torque_last == 0 &&
                     safety_a.state.valid_steer_req_count == 0 &&
                     safety_a.state.invalid_steer_req_count == 0,
                     "torque state resets on violation or controls disallowed");
  }
  // Rule 6: Non-vacuity for normal active torque and valid 1-frame cut
  if (controls_before && !relay_before && desired_torque == 20 &&
      last_before == 0 && rt_before == 0 && drv_min == 0 && drv_max == 0) {
    if (steer_req) {
      __CPROVER_assert(allowed, "valid active steering command allowed (non-vacuous)");
    } else if (invalid_before == 0 && valid_before == 7 && mismatch_elapsed == 144000U) {
      __CPROVER_assert(allowed, "valid 1-frame steer_req cut allowed (non-vacuous)");
      __CPROVER_assert(safety_a.state.invalid_steer_req_count == 1,
                       "1-frame cut advances invalid_steer_req_count to 1");
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x122 TX");
}

void proof_subaru_tx_es_distance_0x221(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t alt_bus = safety_a.setup.subaru_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;
  CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_ES_Distance, alt_bus, 8U);
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  uint32_t cruise_throttle = GET_BYTES_LE(&msg, 2, 2) & 0x1FFFU;
  bool cruise_cancel = GET_BIT(&msg, 56U);

  bool allowed = safety_tx_hook(&msg);
  bool expected = !relay_before && (cruise_throttle == 1818U) && cruise_cancel;
  __CPROVER_assert(allowed == expected,
                   "ES_Distance 0x221 exact allow spec: cancel-only with inactive throttle 1818");

  // Wrong bus (bus 1 on Gen1, bus 0 on Gen2) is always blocked even for valid cancel payload
  CANPacket_t wrong_bus = msg;
  wrong_bus.bus = (uint8_t)(alt_bus ^ 1U);
  __CPROVER_assert(!safety_tx_hook(&wrong_bus), "ES_Distance on wrong bus always blocked");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x221 TX");
}

void proof_subaru_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  subaru_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1023, 1024);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid Subaru RX always exits controls");
  }

  bool relay_tx_seen = (msg.bus == SUBARU_MAIN_BUS) &&
                       (msg.addr == MSG_SUBARU_ES_LKAS ||
                        msg.addr == MSG_SUBARU_ES_DashStatus ||
                        msg.addr == MSG_SUBARU_ES_LKAS_State ||
                        msg.addr == MSG_SUBARU_ES_Infotainment);
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr on bus 0 sets relay_malfunction");
  }
  if (!relay_tx_seen) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "non-check_relay RX does not set relay_malfunction");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_subaru_rx_bad_checksum_counter_blocks(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  subaru_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 5U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  if (nondet_bool()) {
    // Bad checksum
    uint32_t comp = subaru_compute_checksum(&msg);
    __CPROVER_assume(msg.data[0] != (uint8_t)comp);
  } else {
    // 5th wrong counter
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    uint8_t actual_cnt = subaru_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    subaru_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum or 5th wrong counter rejects Subaru RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected Subaru RX exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected RX");
}

void proof_subaru_rx_disengage_and_signals(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  subaru_set_all_rx_valid();

  uint8_t alt_bus = safety_a.setup.subaru_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;
  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // CruiseControl (0x240): rising edge enters controls, off exits controls
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_CruiseControl, alt_bus, 8U);
    subaru_set_counter_on_msg(&msg, 1U);
    subaru_set_valid_checksum(&msg);
    bool cruise_on = GET_BIT(&msg, 41U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid CruiseControl accepted");
    if (!cruise_on) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "steady cruise preserves controls_allowed");
    }
  } else if (scenario == 1U) {
    // Brake_Status (0x13c): rising edge or moving exits controls
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_Brake_Status, alt_bus, 8U);
    subaru_set_counter_on_msg(&msg, 1U);
    subaru_set_valid_checksum(&msg);
    bool brk = GET_BIT(&msg, 62U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid Brake_Status accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed matches bit 62");
    if (brk && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 2U) {
    // Wheel_Speeds (0x13a): any non-zero wheel speed sets vehicle_moving
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_Wheel_Speeds, alt_bus, 8U);
    subaru_set_counter_on_msg(&msg, 1U);
    subaru_set_valid_checksum(&msg);
    uint32_t fr = (GET_BYTES_LE(&msg, 1, 3) >> 4) & 0x1FFFU;
    uint32_t rr = (GET_BYTES_LE(&msg, 3, 3) >> 1) & 0x1FFFU;
    uint32_t rl = (GET_BYTES_LE(&msg, 4, 3) >> 6) & 0x1FFFU;
    uint32_t fl = (GET_BYTES_LE(&msg, 6, 2) >> 3) & 0x1FFFU;

    __CPROVER_assert(safety_rx_hook(&msg), "valid Wheel_Speeds accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == ((fr | rr | rl | fl) != 0U),
                     "vehicle_moving exact from 4 wheel speeds");
  } else if (scenario == 3U) {
    // Throttle (0x40): byte 4 != 0 sets gas_pressed
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_Throttle, SUBARU_MAIN_BUS, 8U);
    subaru_set_counter_on_msg(&msg, 1U);
    subaru_set_valid_checksum(&msg);
    bool expected_gas = msg.data[4] != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid Throttle accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "gas_pressed matches byte 4 != 0");
  } else {
    // Steering_Torque (0x119): negated 11-bit signed driver torque
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_Steering_Torque, SUBARU_MAIN_BUS, 8U);
    subaru_set_counter_on_msg(&msg, 1U);
    subaru_set_valid_checksum(&msg);
    int expected_torque = -1 * to_signed((GET_BYTES_LE(&msg, 0, 4) >> 16) & 0x7FFU, 11);

    __CPROVER_assert(safety_rx_hook(&msg), "valid Steering_Torque accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_torque,
                     "torque_driver matches negated 11-bit signal");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after signal RX");
}

void proof_subaru_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");

  // Part 1: Exact forwarding rules for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == 2, "bus 0 forwards to bus 2");
  } else {
    bool static_block = ((uint32_t)addr == MSG_SUBARU_ES_LKAS) ||
                        ((uint32_t)addr == MSG_SUBARU_ES_DashStatus) ||
                        ((uint32_t)addr == MSG_SUBARU_ES_LKAS_State) ||
                        ((uint32_t)addr == MSG_SUBARU_ES_Infotainment);
    __CPROVER_assert(dst == (static_block ? -1 : 0),
                     "bus 2 blocks check_relay addrs and forwards ES_Distance and others to bus 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout across all 5 RX checks
  cbmc_timer_val = 2000000U;
  subaru_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint8_t stale_idx = nondet_uint8_t();
  __CPROVER_assume(stale_idx < 5U);
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_subaru_end_to_end_rx_then_tx(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  subaru_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.safety_mode_cnt = 5U;
  sync_safety_copies();

  uint8_t alt_bus = safety_a.setup.subaru_gen2 ? SUBARU_ALT_BUS : SUBARU_MAIN_BUS;
  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);

  if (event == 0U) {
    // 1. Brake press on Brake_Status -> non-zero ES_LKAS torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_Brake_Status, alt_bus, 8U);
    rx.data[7] |= (1U << 6);  // bit 62 = Brake
    subaru_set_counter_on_msg(&rx, 1U);
    subaru_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake RX accepted");

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 16) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent steering torque TX");
  } else if (event == 1U) {
    // 2. Cruise off on CruiseControl -> non-zero ES_LKAS torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_CruiseControl, alt_bus, 8U);
    rx.data[5] &= (uint8_t)~(1U << 1);  // bit 41 = 0
    subaru_set_counter_on_msg(&rx, 1U);
    subaru_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off RX accepted");

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 16) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "cruise off blocks subsequent steering torque TX");
  } else if (event == 2U) {
    // 3. Bad checksum on Throttle -> non-zero ES_LKAS torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_Throttle, SUBARU_MAIN_BUS, 8U);
    rx.data[0] = (uint8_t)(subaru_compute_checksum(&rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad checksum rejected");

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 16) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "bad checksum blocks subsequent steering torque TX");
  } else if (event == 3U) {
    // 4. Stock Eyesight ES_LKAS seen on bus 0 -> relay_malfunction blocks ALL TX (even ES_Distance cancel)
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
    (void)safety_rx_hook(&rx);
    __CPROVER_assert(safety_a.state.relay_malfunction, "ES_LKAS on bus 0 sets relay_malfunction");

    CANPacket_t tx = nondet_can_packet();
    __CPROVER_assert(!safety_tx_hook(&tx), "relay_malfunction blocks all subsequent Subaru TX");
  } else {
    // 5. Stale RX (>1s) caught by safety_tick -> non-zero ES_LKAS torque TX blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_ES_LKAS, SUBARU_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 16) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent steering torque TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
