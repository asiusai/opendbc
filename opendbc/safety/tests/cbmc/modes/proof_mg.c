#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set expected 4-bit counter on any of the 5 monitored MG RX messages.
static void mg_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  if (msg->addr == 0x23cU) {
    msg->data[4] = (uint8_t)((msg->data[4] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else if (msg->addr == 0x1ecU) {
    msg->data[0] = (uint8_t)((msg->data[0] & 0x0FU) | ((cnt & 0x0FU) << 4));
  } else if (msg->addr == 0x242U) {
    msg->data[0] = (uint8_t)((msg->data[0] & 0x87U) | ((cnt & 0x0FU) << 3));
  } else if (msg->addr == 0x1b6U) {
    msg->data[6] = (uint8_t)((msg->data[6] & 0xF0U) | (cnt & 0x0FU));
  } else if (msg->addr == 0xafU) {
    msg->data[5] = (uint8_t)((msg->data[5] & 0x0FU) | ((cnt & 0x0FU) << 4));
  }
}

// Helper: populate a valid MG checksum (15-bit PV on 0x1ec, CRC-8 SAE J1850 on 0x23c/0x242/0x1b6).
static void mg_set_valid_checksum(CANPacket_t *msg) {
  uint32_t chk = mg_compute_checksum(msg);
  if (msg->addr == 0x1ecU) {
    msg->data[2] = (uint8_t)((msg->data[2] & 0x80U) | ((chk >> 8) & 0x7FU));
    msg->data[3] = (uint8_t)(chk & 0xFFU);
  } else {
    msg->data[7] = (uint8_t)(chk & 0xFFU);
  }
}

// Helper: mark all 5 MG RX checks valid and fresh at cbmc_timer_val.
static void mg_set_all_rx_valid(void) {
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

void proof_mg_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_MG, param);

  __CPROVER_assert(status == 0, "SAFETY_MG init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_a.setup.current_safety_config.disable_forwarding, "forwarding enabled");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 MG RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 1, "1 MG TX message");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs[0].addr == 0x1fdU &&
                   safety_a.setup.current_safety_config.tx_msgs[0].bus == 0U &&
                   safety_a.setup.current_safety_config.tx_msgs[0].len == 8U &&
                   safety_a.setup.current_safety_config.tx_msgs[0].check_relay,
                   "MG TX is 0x1fd on bus 0 len 8 with check_relay");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_mg_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  bool is_whitelisted = msg_matches(&msg, 0x1fdU, 0U, 8U);

  bool allowed = safety_tx_hook(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all MG TX");
  }
  if (!is_whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted message blocked in MG TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_mg_tx_steering_0x1fd(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  safety_a.state.desired_torque_last = nondet_int();
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -300 && safety_a.state.desired_torque_last <= 300);
  __CPROVER_assume(safety_a.state.rt_torque_last >= -300 && safety_a.state.rt_torque_last <= 300);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x1fdU, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();

  int desired_torque = from_offset(GET_BYTES_BE(&msg, 0, 2) & 0x7FFU, 1024);
  bool steer_req = GET_BIT(&msg, 35U);

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_torque_last;
  int rt_before = safety_a.state.rt_torque_last;
  int drv_min = safety_a.state.torque_driver.min;
  int drv_max = safety_a.state.torque_driver.max;

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction blocks steering
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks 0x1fd TX");
  }
  // Rule 2: No non-zero torque when controls disallowed
  if (!controls_before && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque blocked when controls disallowed");
  }
  // Rule 3: No steer_req cut tolerance in MG — steer_req=0 with non-zero torque is ALWAYS blocked
  if (!steer_req && desired_torque != 0) {
    __CPROVER_assert(!allowed, "non-zero torque with steer_req=0 always blocked in MG");
  }
  // Rule 4: Any allowed non-zero torque obeys cap +/-300, rate 6/10, driver limit (100, 2), and RT +/-125
  if (allowed && desired_torque != 0) {
    __CPROVER_assert(controls_before && steer_req, "non-zero torque requires controls_allowed and steer_req");
    __CPROVER_assert(desired_torque >= -300 && desired_torque <= 300, "torque within +/-300");
    __CPROVER_assert(desired_torque <= safety_max_int(last_before, 0) + 6 &&
                     desired_torque >= safety_min_int(last_before, 0) - 6,
                     "torque obeys rate_up 6");
    int driver_max_limit = 300 + ((100 + drv_max) * 2);
    int driver_min_limit = -300 + ((-100 + drv_min) * 2);
    int highest_allowed = safety_min_int(safety_max_int(last_before, 0) + 6,
                                         safety_max_int(last_before - 10, safety_max_int(driver_max_limit, 0)));
    int lowest_allowed = safety_max_int(safety_min_int(last_before, 0) - 6,
                                        safety_min_int(last_before + 10, safety_min_int(driver_min_limit, 0)));
    __CPROVER_assert(desired_torque <= highest_allowed && desired_torque >= lowest_allowed,
                     "torque obeys driver opposition and rate_down 10");
    __CPROVER_assert(desired_torque <= safety_max_int(rt_before, 0) + 125 &&
                     desired_torque >= safety_min_int(rt_before, 0) - 125,
                     "torque obeys RT delta +/-125");
  }
  // Rule 5: Violation or !controls_allowed resets steering state
  if (!controls_before || (!relay_before && !allowed)) {
    __CPROVER_assert(safety_a.state.desired_torque_last == 0 && safety_a.state.rt_torque_last == 0,
                     "torque state resets on violation or controls disallowed");
  }
  // Rule 6: Non-vacuity
  if (controls_before && !relay_before && steer_req && desired_torque == 5 &&
      last_before == 0 && rt_before == 0 && drv_min == 0 && drv_max == 0) {
    __CPROVER_assert(allowed, "valid active MG steering command allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after 0x1fd TX");
}

void proof_mg_rx_no_ub_and_validation(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  mg_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.torque_driver = nondet_valid_sample(-1024, 1023);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  bool valid = safety_rx_hook(&msg);

  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid MG RX exits controls");
  }
  bool relay_tx_seen = (msg.bus == 0U) && (msg.addr == 0x1fdU);
  if (cnt_before > 1U && relay_tx_seen) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x1fd on bus 0 sets relay_malfunction");
  }
  if (!relay_tx_seen) {
    __CPROVER_assert(!safety_a.state.relay_malfunction, "other RX does not set relay_malfunction");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_mg_rx_bad_checksum_counter_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  mg_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 5U);
  const CanMsgCheck *m = &safety_a.setup.current_safety_config.rx_checks[idx].msg[0];
  CANPacket_t msg = nondet_can_packet_for(m->addr, (uint8_t)m->bus, (uint8_t)m->len);

  bool inject_bad_checksum = nondet_bool();
  if (inject_bad_checksum && !m->ignore_checksum) {
    // Bad checksum: covers 15-bit PV on 0x1ec and CRC-8 LUT on 0x23c/0x242/0x1b6
    uint32_t got = mg_get_checksum(&msg);
    uint32_t comp = mg_compute_checksum(&msg);
    __CPROVER_assume(got != comp);
  } else {
    // 5th wrong counter: covers ALL 5 messages including 0xaf (which ignores checksum)
    safety_a.state.rx_status[idx].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[idx].last_counter = 0U;
    sync_safety_copies();
    uint8_t actual_cnt = mg_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    if (!m->ignore_checksum) {
      mg_set_valid_checksum(&msg);
    }
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad checksum or 5th wrong counter rejects MG RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected MG RX exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected RX");
}

void proof_mg_rx_disengage_and_signals(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  mg_set_all_rx_valid();

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 6U);

  if (scenario == 0U) {
    // Cruise state (0x242): cruise_state in {2, 3} engages; all other states exit controls
    bool controls_before = nondet_bool();
    bool prev_cruise = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x242U, 0U, 8U);
    mg_set_counter_on_msg(&msg, 1U);
    mg_set_valid_checksum(&msg);
    uint8_t cruise_state = (msg.data[5] & 0x38U) >> 3;
    bool cruise_on = (cruise_state == 2U) || (cruise_state == 3U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x242 accepted");
    if (!cruise_on) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise_state not in {2,3} exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                       "steady cruise preserves controls_allowed");
    }
  } else if (scenario == 1U) {
    // Brake pedal (0x1b6): bit 10 sets brake_pressed and disengages
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brake = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = nondet_can_packet_for(0x1b6U, 0U, 8U);
    mg_set_counter_on_msg(&msg, 1U);
    mg_set_valid_checksum(&msg);
    bool brk = GET_BIT(&msg, 10U);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1b6 accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed matches bit 10");
    if (brk && (!prev_brake || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake press exits controls");
    }
  } else if (scenario == 2U) {
    // Speed (0x23c): vehicle_moving exact
    CANPacket_t msg = nondet_can_packet_for(0x23cU, 0U, 8U);
    mg_set_counter_on_msg(&msg, 1U);
    mg_set_valid_checksum(&msg);
    bool expected_moving = (GET_BYTES_BE(&msg, 2, 2) & 0x7FFFU) != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x23c accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == expected_moving, "vehicle_moving exact");
  } else if (scenario == 3U) {
    // Gas pedal (0xaf): checksum ignored, counter checked, byte 0 != 0 sets gas_pressed
    CANPacket_t msg = nondet_can_packet_for(0xafU, 0U, 8U);
    mg_set_counter_on_msg(&msg, 1U);
    bool expected_gas = msg.data[0] != 0U;

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0xaf accepted regardless of byte 7");
    __CPROVER_assert(safety_a.state.gas_pressed == expected_gas, "gas_pressed matches byte 0 != 0");
  } else if (scenario == 4U) {
    // Driver torque (0x1ec): 15-bit PV checksum and offset-1024 11-bit torque
    CANPacket_t msg = nondet_can_packet_for(0x1ecU, 0U, 8U);
    mg_set_counter_on_msg(&msg, 1U);
    mg_set_valid_checksum(&msg);
    int expected_torque = from_offset(GET_BYTES_BE(&msg, 4, 2) & 0x7FFU, 1024);

    __CPROVER_assert(safety_rx_hook(&msg), "valid 0x1ec accepted");
    __CPROVER_assert(safety_a.state.torque_driver.values[0] == expected_torque,
                     "torque_driver matches offset-1024 11-bit signal");
  } else {
    // Captured EPS frame from test_mg.py (0xb40037f553f54000) passes 15-bit PV checksum
    CANPacket_t msg = {0};
    msg.addr = 0x1ecU;
    msg.bus = 0U;
    msg.data_len_code = 8U;
    msg.data[0] = 0xb4U;
    msg.data[1] = 0x00U;
    msg.data[2] = 0x37U;
    msg.data[3] = 0xf5U;
    msg.data[4] = 0x53U;
    msg.data[5] = 0xf5U;
    msg.data[6] = 0x40U;
    msg.data[7] = 0x00U;
    safety_a.state.rx_status[2].last_counter = 10U;  // next expected counter is 11 (0xb)
    sync_safety_copies();

    __CPROVER_assert(mg_get_checksum(&msg) == 0x37f5U && mg_compute_checksum(&msg) == 0x37f5U,
                     "captured EPS frame PV matches 0x37f5");
    __CPROVER_assert(safety_rx_hook(&msg), "captured EPS frame accepted by safety_rx_hook");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after signal RX");
}

void proof_mg_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");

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
    bool static_block = ((uint32_t)addr == 0x1fdU);
    __CPROVER_assert(dst == (static_block ? -1 : 0),
                     "bus 2 statically blocks 0x1fd and forwards others to bus 0");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout across all 5 RX checks
  cbmc_timer_val = 2000000U;
  mg_set_all_rx_valid();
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

void proof_mg_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_MG, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  mg_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.safety_mode_cnt = 5U;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 5U);

  if (event == 0U) {
    // 1. Brake press on 0x1b6 -> non-zero 0x1fd torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(0x1b6U, 0U, 8U);
    rx.data[1] |= (1U << 2);  // bit 10 = BrkPdlAppdHSC2
    mg_set_counter_on_msg(&rx, 1U);
    mg_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "brake RX accepted");

    CANPacket_t tx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    int desired_torque = from_offset(GET_BYTES_BE(&tx, 0, 2) & 0x7FFU, 1024);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "brake disengage blocks subsequent 0x1fd torque TX");
  } else if (event == 1U) {
    // 2. Cruise off on 0x242 -> non-zero 0x1fd torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(0x242U, 0U, 8U);
    rx.data[5] = (uint8_t)(rx.data[5] & ~0x38U);  // cruise_state = 0
    mg_set_counter_on_msg(&rx, 1U);
    mg_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off RX accepted");

    CANPacket_t tx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    int desired_torque = from_offset(GET_BYTES_BE(&tx, 0, 2) & 0x7FFU, 1024);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "cruise off blocks subsequent 0x1fd torque TX");
  } else if (event == 2U) {
    // 3. Bad 15-bit PV checksum on 0x1ec -> non-zero 0x1fd torque TX blocked
    CANPacket_t rx = nondet_can_packet_for(0x1ecU, 0U, 8U);
    uint32_t bad = (mg_compute_checksum(&rx) ^ 0x1U) & 0x7FFFU;
    rx.data[2] = (uint8_t)((rx.data[2] & 0x80U) | ((bad >> 8) & 0x7FU));
    rx.data[3] = (uint8_t)(bad & 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&rx), "bad 0x1ec PV rejected");

    CANPacket_t tx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    int desired_torque = from_offset(GET_BYTES_BE(&tx, 0, 2) & 0x7FFU, 1024);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "bad checksum blocks subsequent 0x1fd torque TX");
  } else if (event == 3U) {
    // 4. Stock 0x1fd on bus 0 -> relay_malfunction blocks ALL 0x1fd TX (even zero torque)
    CANPacket_t rx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    (void)safety_rx_hook(&rx);
    __CPROVER_assert(safety_a.state.relay_malfunction, "0x1fd on bus 0 sets relay_malfunction");

    CANPacket_t tx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    __CPROVER_assert(!safety_tx_hook(&tx), "relay_malfunction blocks all subsequent 0x1fd TX");
  } else {
    // 5. Stale RX (>1s) on safety_tick -> non-zero 0x1fd torque TX blocked
    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx = nondet_can_packet_for(0x1fdU, 0U, 8U);
    int desired_torque = from_offset(GET_BYTES_BE(&tx, 0, 2) & 0x7FFU, 1024);
    __CPROVER_assume(desired_torque != 0);
    __CPROVER_assert(!safety_tx_hook(&tx), "stale RX tick blocks subsequent 0x1fd torque TX");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
