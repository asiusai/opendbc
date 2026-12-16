#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: mark all 5 Subaru Preglobal RX checks valid and fresh at cbmc_timer_val.
static void subaru_pg_set_all_rx_valid(void) {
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

void proof_subaru_preglobal_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param);

  bool expected_reversed = (param & 4U) == 4U;

  __CPROVER_assert(status == 0, "SAFETY_SUBARU_PREGLOBAL init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.subaru_pg_reversed_driver_torque == expected_reversed,
                   "PREGLOBAL_REVERSED_DRIVER_TORQUE flag exact");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Preglobal RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[4].msg[0].addr == MSG_SUBARU_PG_Brake_Pedal &&
                   safety_a.setup.current_safety_config.rx_checks[4].msg[0].len == 4U,
                   "Brake_Pedal 0xD1 checked with length 4");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 2, "2 Preglobal TX messages");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[0].addr == MSG_SUBARU_PG_ES_Distance &&
                   safety_a.setup.current_safety_config.tx_msgs[0].check_relay &&
                   safety_a.setup.current_safety_config.tx_msgs[1].addr == MSG_SUBARU_PG_ES_LKAS &&
                   safety_a.setup.current_safety_config.tx_msgs[1].check_relay,
                   "both 0x161 and 0x164 check relay");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_subaru_preglobal_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1024);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -2047 && safety_a.state.desired_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -2047 && safety_a.state.rt_torque_last <= 2047);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_distance = msg_matches(&msg, MSG_SUBARU_PG_ES_Distance, SUBARU_PG_MAIN_BUS, 8U);
  bool is_lkas = msg_matches(&msg, MSG_SUBARU_PG_ES_LKAS, SUBARU_PG_MAIN_BUS, 8U);
  bool is_whitelisted = is_distance || is_lkas;

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Subaru Preglobal TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in Subaru Preglobal TX");
  }
  // subaru_preglobal intentionally relays Eyesight ES_Distance (0x161) wholesale to inject cruise cancel:
  // verify exact behavior enforced by subaru_preglobal.h (gated only by whitelist and !relay_malfunction).
  if (is_distance) {
    __CPROVER_assert(allowed == !relay_before,
                     "0x161 ES_Distance wholesale relay allowed if and only if no relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_subaru_preglobal_tx_steering_0x164(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1024);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -2047 && safety_a.state.desired_torque_last <= 2047);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -2047 && safety_a.state.rt_torque_last <= 2047);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_ES_LKAS, SUBARU_PG_MAIN_BUS, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = -1 * to_signed((GET_BYTES_LE(&msg, 0, 4) >> 8) & 0x1FFFU, 13);
  bool steer_req = GET_BIT(&msg, 24U);

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_min = safety_a.state.torque_driver.min;
  int drv_max = safety_a.state.torque_driver.max;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction blocks steering
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x164 TX");
  }
  // Rule 2: No non-zero torque when controls disallowed
  if (!controls_before && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
  }
  // Rule 3: No steer_req cut tolerance in preglobal — steer_req=0 with non-zero torque is ALWAYS blocked
  if (!steer_req && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque with steer_req=0 always blocked in preglobal");
  }
  // Rule 4: Any allowed non-zero torque obeys cap +/-2047, rate 50/70, driver limit (75, 10), and RT +/-940
  if (allowed && desired_torque != 0) {
    __CPROVER_assert(controls_before && steer_req, "non-zero torque requires controls_allowed and steer_req");
    __CPROVER_assert(desired_torque >= -2047 && desired_torque <= 2047, "torque within +/-2047");
    __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + 50 &&
                     desired_torque >= safety_min_int(last_before, 0) - 50,
                     "torque obeys rate_up 50");
    int driver_max_limit = 2047 + ((75 + drv_max) * 10);
    int driver_min_limit = -2047 + ((-75 + drv_min) * 10);
    int highest_allowed = safety_min_int(safety_max_int(last_before, 0) + 50,
                                         safety_max_int(last_before - 70, safety_max_int(driver_max_limit, 0)));
    int lowest_allowed = safety_max_int(safety_min_int(last_before, 0) - 50,
                                        safety_min_int(last_before + 70, safety_min_int(driver_min_limit, 0)));
    __CPROVER_assert(desired_torque <= highest_allowed && desired_torque >= lowest_allowed,
                     "torque obeys driver opposition and rate_down 70");
    __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 940 &&
                     desired_torque >= safety_min_int(rt_before, 0) - 940,
                     "torque obeys RT delta +/-940");
  }
  // Rule 5: Violation or !controls_allowed resets steering state
  if (!controls_before || (!relay_before && !allowed)) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque state resets on violation or controls disallowed");
  }
  // Rule 6: Non-vacuity
  if (controls_before && !relay_before && steer_req && desired_torque == 25 &&
      last_before == 0 && rt_before == 0 && drv_min == 0 && drv_max == 0) {
    __CPROVER_assert(allowed, "valid active steering command allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x164 TX");
}

void proof_subaru_preglobal_rx_no_ub_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  subaru_pg_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1024);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);
  // All 5 RX checks ignore checksum, counter, and quality flag, so rx_msg_safety_check is always valid
  __CPROVER_assert(valid, "preglobal RX never rejects on checksum/counter/qf");

  bool relay_tx_seen = (msg.bus == SUBARU_PG_MAIN_BUS) &&
                       (msg.addr == MSG_SUBARU_PG_ES_Distance || msg.addr == MSG_SUBARU_PG_ES_LKAS);
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x161 or 0x164 on bus 0 sets relay_malfunction");
  }
  if (!relay_tx_seen) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "other RX does not set relay_malfunction");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_subaru_preglobal_rx_disengage_and_signals(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  subaru_pg_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);

  if (scenario == 0U) {
    // Steering_Torque (0x371): checks both normal and reversed driver torque param flag
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_Steering_Torque, SUBARU_PG_MAIN_BUS, 8U);
    int raw = to_signed(GET_BYTES_LE(&msg, 3, 2) >> 5, 11);
    int expected = safety_a.setup.subaru_pg_reversed_driver_torque ? -raw : raw;

    __CPROVER_assert(safety_rx_hook(&msg), "0x371 accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected,
                     "torque_driver sign respects PREGLOBAL_REVERSED_DRIVER_TORQUE");
  } else if (scenario == 1U) {
    // CruiseControl (0x144): rising edge enters, off exits
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_CruiseControl, SUBARU_PG_MAIN_BUS, 8U);
    bool cruise_on = GET_BIT(&msg, 49U);

    __CPROVER_assert(safety_rx_hook(&msg), "0x144 accepted");
    if (!cruise_on) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "steady cruise preserves controls_allowed");
    }
  } else if (scenario == 2U) {
    // Wheel_Speeds (0xD4): any non-zero byte sets vehicle_moving
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_Wheel_Speeds, SUBARU_PG_MAIN_BUS, 8U);
    bool expected_moving = (GET_BYTES_LE(&msg, 0, 4) | GET_BYTES_LE(&msg, 4, 4)) != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "0xD4 accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == expected_moving, "vehicle_moving exact");
  } else if (scenario == 3U) {
    // Brake_Pedal (0xD1, len 4): byte 2 > 0 sets brake_pressed and disengages
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_Brake_Pedal, SUBARU_PG_MAIN_BUS, 4U);
    bool brk = msg.data[2] > 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "0xD1 len 4 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed matches byte 2 > 0");
    if (brk && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else {
    // Throttle (0x140): byte 0 != 0 sets gas_pressed
    CANPacket_t msg = nondet_can_packet_for(MSG_SUBARU_PG_Throttle, SUBARU_PG_MAIN_BUS, 8U);
    bool expected_gas = msg.data[0] != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "0x140 accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "gas_pressed matches byte 0 != 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after signal RX");
}

void proof_subaru_preglobal_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");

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
    bool static_block = ((uint32_t)addr == MSG_SUBARU_PG_ES_Distance) ||
                        ((uint32_t)addr == MSG_SUBARU_PG_ES_LKAS);
    __CPROVER_assert(dst == (static_block ? -1 : 0),
                     "bus 2 statically blocks 0x161 and 0x164 and forwards others to bus 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout across all 5 RX checks
  cbmc_timer_val = 2000000U;
  subaru_pg_set_all_rx_valid();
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

void proof_subaru_preglobal_end_to_end_rx_then_tx(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_SUBARU_PREGLOBAL, param) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  subaru_pg_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.safety_mode_cnt = 5U;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 4U);

  if (event == 0U) {
    // 1. Brake press on 0xD1 (len 4) -> non-zero 0x164 torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_PG_Brake_Pedal, SUBARU_PG_MAIN_BUS, 4U);
    __CPROVER_assume(rx.data[2] > 0U);
    __CPROVER_assert(safety_rx_hook(&rx), "brake RX accepted");

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_PG_ES_LKAS, SUBARU_PG_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 8) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent 0x164 torque TX");
  } else if (event == 1U) {
    // 2. Cruise off on 0x144 -> non-zero 0x164 torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(MSG_SUBARU_PG_CruiseControl, SUBARU_PG_MAIN_BUS, 8U);
    rx.data[6] &= (uint8_t)~(1U << 1);  // bit 49 = 0
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off RX accepted");

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_PG_ES_LKAS, SUBARU_PG_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 8) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "cruise off blocks subsequent 0x164 torque TX");
  } else if (event == 2U) {
    // 3. Stock Eyesight 0x161 or 0x164 on bus 0 -> relay_malfunction blocks ALL TX (both 0x161 and 0x164)
    uint32_t addr = nondet_bool() ? MSG_SUBARU_PG_ES_Distance : MSG_SUBARU_PG_ES_LKAS;
    CANPacket_t rx = nondet_can_packet_for(addr, SUBARU_PG_MAIN_BUS, 8U);
    (void)safety_rx_hook(&rx);
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x161/0x164 on bus 0 sets relay_malfunction");

    CANPacket_t tx = nondet_can_packet();
    __CPROVER_assert(!safety_tx_hook(&tx), "relay_malfunction blocks all subsequent preglobal TX");
  } else {
    // 4. Stale RX (>1s) caught by safety_tick -> non-zero 0x164 torque TX blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx = nondet_can_packet_for(MSG_SUBARU_PG_ES_LKAS, SUBARU_PG_MAIN_BUS, 8U);
    int desired_torque = -1 * to_signed((GET_BYTES_LE(&tx, 0, 4) >> 8) & 0x1FFFU, 13);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent 0x164 torque TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
