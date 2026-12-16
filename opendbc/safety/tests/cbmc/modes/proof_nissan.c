#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set all 5 Nissan RX checks to valid and fresh at cbmc_timer_val.
// alt_eps selects bus 1 variants (index 1); leaf selects 0x239/0x1cc (index 2 on slots 3 and 4).
static void nissan_set_all_rx_valid(bool alt_eps, bool leaf) {
  for (int i = 0; i < safety_a.setup.current_safety_config.rx_checks_len; i++) {
    safety_a.state.rx_status[i].msg_seen = true;
    uint8_t idx = 0U;
    if (i == 1 || i == 2) {
      idx = alt_eps ? 1U : 0U;
    } else if (i == 3 || i == 4) {
      idx = leaf ? 2U : (alt_eps ? 1U : 0U);
    }
    safety_a.state.rx_status[i].index = idx;
    safety_a.state.rx_status[i].valid_checksum = true;
    safety_a.state.rx_status[i].valid_quality_flag = true;
    safety_a.state.rx_status[i].wrong_counters = 0;
    safety_a.state.rx_status[i].lagging = false;
    safety_a.state.rx_status[i].last_timestamp = cbmc_timer_val;
    safety_a.state.rx_status[i].last_counter = 0U;
  }
  sync_safety_copies();
}

static bool nissan_is_whitelisted(const CANPacket_t *msg) {
  return msg_matches(msg, 0x169U, 0U, 8U) ||
         msg_matches(msg, 0x2b1U, 0U, 8U) ||
         msg_matches(msg, 0x4ccU, 0U, 8U) ||
         msg_matches(msg, 0x20bU, 2U, 6U) ||
         msg_matches(msg, 0x20bU, 1U, 6U) ||
         msg_matches(msg, 0x280U, 2U, 8U);
}

void proof_nissan_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_NISSAN, param);

  __CPROVER_assert(status == 0, "SAFETY_NISSAN init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.nissan_alt_eps == ((param & 1U) == 1U), "nissan_alt_eps flag exact");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 6, "6 Nissan TX msgs");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 5, "5 Nissan RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len <= (int)MAX_RX_CHECKS,
                   "RX checks within MAX_RX_CHECKS");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_nissan_tx_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-131143, 131000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 92000);
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -60000 && safety_a.state.desired_angle_last <= 60000);

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = nissan_is_whitelisted(&msg);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all Nissan TX");
  }
  if (!whitelisted) {
    __CPROVER_assert(!allowed, "non-whitelisted packet blocked in Nissan TX");
  }
}

void proof_nissan_tx_dual_copy(void) {
  uint16_t param = nondet_bool() ? 1U : 0U;
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-60000, 60000);
  int speed_choices[3] = {0, 8000, 25000};
  uint8_t sidx = nondet_uint8_t();
  __CPROVER_assume(sidx < 3U);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = speed_choices[sidx];
  }
  safety_a.state.vehicle_speed.min = speed_choices[sidx];
  safety_a.state.vehicle_speed.max = speed_choices[sidx];
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -60000 && safety_a.state.desired_angle_last <= 60000);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  // Use representative 18-bit angles on 0x169 so dual-copy float comparison stays fast in SAT
  // (all arbitrary 18-bit angles are proved in proof_nissan_tx_steering_0x169).
  if (msg.addr == 0x169U) {
    uint32_t raw_choices[4] = {131000U, 130900U, 131100U, 71000U};
    uint8_t aidx = nondet_uint8_t();
    __CPROVER_assume(aidx < 4U);
    uint32_t raw = raw_choices[aidx] << 6;
    msg.data[0] = (uint8_t)((raw >> 16) & 0xFFU);
    msg.data[1] = (uint8_t)((raw >> 8) & 0xFFU);
    msg.data[2] = (uint8_t)((msg.data[2] & 0x3FU) | (raw & 0xC0U));
  }
  cbmc_timer_val = nondet_uint32_t();

  bool allowed = safety_tx_hook(&msg);
  if (!nissan_is_whitelisted(&msg) || safety_a.state.relay_malfunction) {
    __CPROVER_assert(!allowed, "safety_tx_hook blocks non-whitelisted or relay fault");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_nissan_tx_steering_0x169(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.angle_meas = nondet_valid_sample(-131143, 131000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 92000);
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -60000 && safety_a.state.desired_angle_last <= 60000);

  CANPacket_t msg = nondet_can_packet_for(0x169U, 0U, 8U);
  cbmc_timer_val = nondet_uint32_t();
  safety_ts = cbmc_timer_val;

  int angle = nissan_flip_angle(GET_BYTES_BE(&msg, 0, 3) >> 6);
  bool lka_active = GET_BIT(&msg, 52U);
  uint8_t max_tq = msg.data[4];
  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;
  int last_before = safety_a.state.desired_angle_last;
  int speed_min = safety_a.state.vehicle_speed.min;
  int max_inact = safety_clamp_int(safety_a.state.angle_meas.max, -60000, 60000) + 1;
  int min_inact = safety_clamp_int(safety_a.state.angle_meas.min, -60000, 60000) - 1;
  int expected_reset = safety_clamp_int(safety_a.state.angle_meas.values[0], -60000, 60000);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  if (relay_before) {
    __CPROVER_assert(!allowed, "relay malfunction blocks 0x169");
  }
  if (!controls_before && lka_active) {
    __CPROVER_assert(!allowed, "active LKA blocked when disengaged");
  }
  if (max_tq > 100U) {
    __CPROVER_assert(!allowed, "LKAS.MAX_TORQUE > 100 (1.0 Nm) always blocked");
  }
  if (!lka_active && (angle > max_inact || angle < min_inact)) {
    __CPROVER_assert(!allowed, "inactive angle far from measured angle blocked");
  }
  if (allowed && lka_active && speed_min >= 16000) {
    int hi = last_before + ((last_before > 0) ? 16 : 41);
    int lo = last_before - ((last_before >= 0) ? 41 : 16);
    __CPROVER_assert(angle <= hi && angle >= lo, "highway angle rate bounded by 16 up / 41 down");
  }
  if (allowed && lka_active && speed_min <= 1000) {
    __CPROVER_assert(angle <= last_before + 501 && angle >= last_before - 501,
                     "low-speed angle rate bounded by 501");
  }
  if (!relay_before && controls_before && lka_active && max_tq <= 100U && angle == 0 && last_before == 0) {
    __CPROVER_assert(allowed, "clean 0-deg active command while engaged is allowed");
  }
  if (!controls_before && max_tq <= 100U) {
    __CPROVER_assert(safety_a.state.desired_angle_last == expected_reset,
                     "desired_angle_last resets to clamped current angle when disengaged");
  }
  if (max_tq > 100U) {
    __CPROVER_assert(safety_a.state.desired_angle_last == last_before,
                     "rejected MAX_TORQUE frame does not mutate desired_angle_last");
  }
}

// Multi-step safety check: a rejected 0x169 LKAS frame (e.g. MAX_TORQUE > 100) while engaged
// must not advance desired_angle_last so that the next accepted frame exceeds the rate limit.
void proof_nissan_tx_0x169_rejected_rate_bypass(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, 0U) == 0, "init succeeds");

  safety_a.state.controls_allowed = true;
  safety_a.state.relay_malfunction = false;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.angle_meas.values[i] = 100;
    safety_a.state.vehicle_speed.values[i] = 20000;  // 20 m/s -> delta_up = 16, delta_down = 41
  }
  safety_a.state.angle_meas.min = 100;
  safety_a.state.angle_meas.max = 100;
  safety_a.state.vehicle_speed.min = 20000;
  safety_a.state.vehicle_speed.max = 20000;
  safety_a.state.desired_angle_last = 100;
  sync_safety_copies();

  CANPacket_t f1 = nondet_can_packet_for(0x169U, 0U, 8U);
  CANPacket_t f2 = nondet_can_packet_for(0x169U, 0U, 8U);
  cbmc_timer_val = 0U;

  bool allowed1 = safety_tx_hook(&f1);
  bool allowed2 = safety_tx_hook(&f2);

  if (!allowed1 && allowed2) {
    bool active2 = GET_BIT(&f2, 52U);
    int angle2 = nissan_flip_angle(GET_BYTES_BE(&f2, 0, 3) >> 6);
    if (active2) {
      __CPROVER_assert(angle2 <= 116 && angle2 >= 59,
                       "rejected 0x169 frame must not let next accepted frame exceed single-frame rate limit");
    }
  }
}

void proof_nissan_tx_buttons_0x20b(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  uint8_t bus = nondet_bool() ? 1U : 2U;
  CANPacket_t msg = nondet_can_packet_for(0x20bU, bus, 6U);
  cbmc_timer_val = nondet_uint32_t();

  bool allowed = safety_tx_hook(&msg);
  bool expected = !safety_a.state.relay_malfunction && ((msg.data[1] & 0x3dU) == 0U);
  __CPROVER_assert(allowed == expected, "0x20b ACC buttons allow cancel-only bit mask exact");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "0x20b preserves dual-copy equality");
}

void proof_nissan_rx_no_ub_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  nissan_set_all_rx_valid(safety_a.setup.nissan_alt_eps, false);
  safety_a.state.controls_allowed = true;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  safety_a.state.angle_meas = nondet_valid_sample(-131143, 131000);
  safety_a.state.vehicle_speed = nondet_valid_sample(0, 92000);
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);
  __CPROVER_assert(valid, "Nissan RX checks have no checksum/counter/qf rejections");

  bool relay_hit = ((msg.bus == 0U) && ((msg.addr == 0x169U) || (msg.addr == 0x2b1U) || (msg.addr == 0x4ccU))) ||
                   ((msg.bus == 2U) && (msg.addr == 0x280U));
  if (cnt_before > 1U && relay_hit) {
    __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay TX addr sets relay_malfunction");
  }
}

void proof_nissan_rx_disengage_and_signals(void) {
  uint8_t variant = nondet_uint8_t();
  __CPROVER_assume(variant < 3U);  // 0=X-Trail, 1=Altima (alt_eps), 2=Leaf
  bool alt_eps = (variant == 1U);
  bool leaf = (variant == 2U);

  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, alt_eps ? 1U : 0U) == 0, "init succeeds");
  cbmc_timer_val = 200000U;
  nissan_set_all_rx_valid(alt_eps, leaf);

  uint8_t scenario = nondet_uint8_t();
  __CPROVER_assume(scenario < 5U);
  uint8_t eps_bus = alt_eps ? 1U : 0U;
  uint8_t crz_bus = alt_eps ? 1U : 2U;

  if (scenario == 0U) {
    // Brake (0x454 bit 23 on X-Trail/Altima, 0x239 bit 37 on Leaf) disengages on rising edge or moving
    safety_a.state.controls_allowed = true;
    safety_a.state.brake_pressed_prev = nondet_bool();
    safety_a.state.vehicle_moving = nondet_bool();
    sync_safety_copies();
    bool prev_brk = safety_a.state.brake_pressed_prev;
    bool moving = safety_a.state.vehicle_moving;

    CANPacket_t msg = leaf ? nondet_can_packet_for(0x239U, 0U, 8U)
                           : nondet_can_packet_for(0x454U, eps_bus, 8U);
    bool brk = leaf ? GET_BIT(&msg, 37U) : GET_BIT(&msg, 23U);

    __CPROVER_assert(safety_rx_hook(&msg), "brake rx accepted");
    __CPROVER_assert(safety_a.state.brake_pressed == brk, "brake_pressed exact");
    if (brk && (!prev_brk || moving)) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "brake rising edge or moving exits controls");
    }
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "brake rx preserves dual-copy");
  } else if (scenario == 1U) {
    // Gas (0x15c > 3 on X-Trail/Altima, 0x239 data[0] > 3 on Leaf)
    CANPacket_t msg = leaf ? nondet_can_packet_for(0x239U, 0U, 8U)
                           : nondet_can_packet_for(0x15cU, eps_bus, 8U);
    bool gas = leaf ? (msg.data[0] > 3U) : ((GET_BYTES_BE(&msg, 5, 2) >> 6) > 3U);

    __CPROVER_assert(safety_rx_hook(&msg), "gas rx accepted");
    __CPROVER_assert(safety_a.state.gas_pressed == gas, "gas_pressed > 3 threshold exact");
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "gas rx preserves dual-copy");
  } else if (scenario == 2U) {
    // Cruise (0x30f bit 3 on bus 2 or bus 1)
    bool prev_cruise = nondet_bool();
    bool controls_before = nondet_bool();
    safety_a.state.controls_allowed = controls_before;
    safety_a.state.cruise_engaged_prev = prev_cruise;
    sync_safety_copies();

    CANPacket_t msg = nondet_can_packet_for(0x30fU, crz_bus, 3U);
    bool cruise = GET_BIT(&msg, 3U);
    __CPROVER_assert(safety_rx_hook(&msg), "0x30f cruise rx accepted");
    if (!cruise) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "cruise off exits controls");
    } else if (!prev_cruise) {
      __CPROVER_assert(safety_a.state.controls_allowed, "cruise rising edge enters controls");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed == controls_before, "cruise held preserves controls");
    }
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "cruise rx preserves dual-copy");
  } else if (scenario == 3U) {
    // Angle sensor (0x185 bus 0): inverted around 1310 deg
    CANPacket_t msg = nondet_can_packet_for(0x185U, 0U, 8U);
    int expected = nissan_flip_angle(GET_BYTES_BE(&msg, 2, 3) >> 6);
    current_copy = &safety_a;
    safety_ts = cbmc_timer_val;
    __CPROVER_assert(rx_hook_copy(&msg), "0x185 angle rx accepted");
    __CPROVER_assert(safety_a.state.angle_meas.values[0] == expected, "0x185 flipped angle exact");
  } else {
    // Wheel speeds rear (0x285 bus eps_bus): vehicle_moving exact
    CANPacket_t msg = nondet_can_packet_for(0x285U, eps_bus, 8U);
    uint32_t rr = GET_BYTES_BE(&msg, 0, 2);
    uint32_t rl = GET_BYTES_BE(&msg, 2, 2);
    current_copy = &safety_a;
    safety_ts = cbmc_timer_val;
    __CPROVER_assert(rx_hook_copy(&msg), "0x285 speed rx accepted");
    __CPROVER_assert(safety_a.state.vehicle_moving == ((rr | rl) != 0U), "0x285 vehicle_moving exact");
  }
}

void proof_nissan_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, param) == 0, "init succeeds");

  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  if (safety_a.state.relay_malfunction || (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay fault or invalid bus blocks forwarding");
  } else if (bus_num == 0) {
    __CPROVER_assert(dst == ((addr == 0x280) ? -1 : 2), "bus 0 blocks 0x280 only and forwards rest to bus 2");
  } else {
    bool blocked = (addr == 0x169) || (addr == 0x2b1) || (addr == 0x4cc);
    __CPROVER_assert(dst == (blocked ? -1 : 0), "bus 2 blocks 0x169, 0x2b1, 0x4cc only");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy");

  // 1s stale RX timeout
  cbmc_timer_val = 2000000U;
  nissan_set_all_rx_valid(safety_a.setup.nissan_alt_eps, false);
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
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX sets rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy");
}

void proof_nissan_end_to_end_rx_then_tx(void) {
  bool leaf = nondet_bool();
  __CPROVER_assert(set_safety_hooks(SAFETY_NISSAN, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  nissan_set_all_rx_valid(false, leaf);
  safety_a.state.controls_allowed = true;
  safety_a.state.cruise_engaged_prev = true;
  safety_a.state.brake_pressed_prev = false;
  safety_a.state.angle_meas = nondet_valid_sample(-60000, 60000);
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    safety_a.state.vehicle_speed.values[i] = 15000;
  }
  safety_a.state.vehicle_speed.min = 15000;
  safety_a.state.vehicle_speed.max = 15000;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 3U);

  if (event == 0U) {
    // Brake press (0x454 or Leaf 0x239) -> active 0x169 steering blocked
    CANPacket_t rx = leaf ? nondet_can_packet_for(0x239U, 0U, 8U)
                          : nondet_can_packet_for(0x454U, 0U, 8U);
    if (leaf) {
      rx.data[4] |= (1U << 5);  // bit 37
    } else {
      rx.data[2] |= (1U << 7);  // bit 23
    }
    __CPROVER_assert(safety_rx_hook(&rx), "brake rx accepted");
  } else if (event == 1U) {
    // Cruise off (0x30f bus 2) -> active 0x169 steering blocked
    CANPacket_t rx = nondet_can_packet_for(0x30fU, 2U, 3U);
    rx.data[0] &= (uint8_t)~(1U << 3);
    __CPROVER_assert(safety_rx_hook(&rx), "cruise off rx accepted");
  } else {
    // Stale RX (>1s) caught by safety_tick -> active 0x169 steering blocked
    cbmc_timer_val = 2000000U;
    safety_tick();
  }

  CANPacket_t tx_str = nondet_can_packet_for(0x169U, 0U, 8U);
  tx_str.data[6] |= (1U << 4);  // bit 52 = LKA_ACTIVE = 1
  tx_str.data[4] = 50U;         // valid MAX_TORQUE <= 100
  __CPROVER_assert(!safety_tx_hook(&tx_str), "disengage blocks subsequent active 0x169 steering");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy equality");
}
