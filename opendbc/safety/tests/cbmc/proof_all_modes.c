#include "opendbc/safety/tests/cbmc/cbmc_common.h"

#ifndef TEST_MODE
#define TEST_MODE SAFETY_TOYOTA
#endif

static void set_all_rx_valid_generic(void) {
  int n = safety_a.setup.current_safety_config.rx_checks_len;
  for (int i = 0; i < n; i++) {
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

static void init_symbolic_state_generic(void) {
  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  safety_a.state.gas_pressed = nondet_bool();
  safety_a.state.gas_pressed_prev = nondet_bool();
  safety_a.state.brake_pressed = nondet_bool();
  safety_a.state.brake_pressed_prev = nondet_bool();
  safety_a.state.regen_braking = nondet_bool();
  safety_a.state.regen_braking_prev = nondet_bool();
  safety_a.state.steering_disengage = nondet_bool();
  safety_a.state.steering_disengage_prev = nondet_bool();
  safety_a.state.cruise_engaged_prev = nondet_bool();
  safety_a.state.vehicle_moving = nondet_bool();
  safety_a.state.acc_main_on = nondet_bool();
  safety_a.state.cruise_button_prev = nondet_uint8_t();

  safety_a.state.vehicle_speed = nondet_valid_sample(-15000, 80000);
  safety_a.state.vehicle_speed_2 = nondet_valid_sample(-15000, 80000);
  safety_a.state.torque_meas = nondet_valid_sample(-5000, 5000);
  safety_a.state.torque_driver = nondet_valid_sample(-5000, 5000);
  safety_a.state.angle_meas = nondet_valid_sample(-10000, 10000);

  safety_a.state.desired_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_torque_last >= -5000 && safety_a.state.desired_torque_last <= 5000);
  safety_a.state.rt_torque_last = nondet_int();
  __CPROVER_assume(safety_a.state.rt_torque_last >= -5000 && safety_a.state.rt_torque_last <= 5000);
  safety_a.state.valid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.valid_steer_req_count >= 0 && safety_a.state.valid_steer_req_count <= 200);
  safety_a.state.invalid_steer_req_count = nondet_int();
  __CPROVER_assume(safety_a.state.invalid_steer_req_count >= 0 && safety_a.state.invalid_steer_req_count <= 20);
  safety_a.state.ts_torque_check_last = nondet_uint32_t();
  safety_a.state.ts_steer_req_mismatch_last = nondet_uint32_t();

  safety_a.state.rt_angle_msgs = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.rt_angle_msgs <= 1000U);
  safety_a.state.ts_angle_check_last = nondet_uint32_t();
  safety_a.state.desired_angle_last = nondet_int();
  __CPROVER_assume(safety_a.state.desired_angle_last >= -10000 && safety_a.state.desired_angle_last <= 10000);

  safety_a.state.curvature_state.desired_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.desired_last >= -5000 && safety_a.state.curvature_state.desired_last <= 5000);
  safety_a.state.curvature_state.rt_msgs = nondet_uint32_t();
  safety_a.state.curvature_state.rt_msgs_prev = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.curvature_state.rt_msgs <= 1000U && safety_a.state.curvature_state.rt_msgs_prev <= 1000U);
  safety_a.state.curvature_state.ts_check_last = nondet_uint32_t();
  safety_a.state.curvature_state.steer_power_last = nondet_int();
  __CPROVER_assume(safety_a.state.curvature_state.steer_power_last >= 0 && safety_a.state.curvature_state.steer_power_last <= 1000);
  safety_a.state.curvature_state.meas = nondet_valid_sample(-5000, 5000);

  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);

  safety_a.state.honda_brake = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.honda_brake <= 1023U);
  safety_a.state.honda_brake_switch_prev = nondet_bool();
  safety_a.state.honda_fwd_brake = nondet_bool();
  safety_a.state.hyundai_last_button_interaction = nondet_uint8_t();
  safety_a.state.tesla_stock_aeb = nondet_bool();
  safety_a.state.tesla_stock_lkas = nondet_bool();
  safety_a.state.tesla_stock_lkas_prev = nondet_bool();
  safety_a.state.tesla_autopark = nondet_bool();
  safety_a.state.tesla_autopark_prev = nondet_bool();
  safety_a.state.volkswagen_set_button_prev = nondet_bool();
  safety_a.state.volkswagen_resume_button_prev = nondet_bool();
  safety_a.state.volkswagen_brake_pedal_switch = nondet_bool();
  safety_a.state.volkswagen_brake_pressure_detected = nondet_bool();

  sync_safety_copies();
}

void proof_mode_init(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(TEST_MODE, param);
  __CPROVER_assert(status == 0, "set_safety_hooks succeeds for all params");
  if (TEST_MODE != SAFETY_ALLOUTPUT) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "ALLOUTPUT starts with controls allowed");
  }
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");

  const safety_config *cfg = &safety_a.setup.current_safety_config;
  const safety_hooks *hooks = safety_a.setup.current_hooks;
  __CPROVER_assert(hooks != NULL, "current_hooks non-null");
  __CPROVER_assert(cfg->rx_checks_len >= 0 && cfg->rx_checks_len <= (int)MAX_RX_CHECKS,
                   "rx_checks_len within [0, MAX_RX_CHECKS]");
  __CPROVER_assert(cfg->tx_msgs_len >= 0, "tx_msgs_len non-negative");

  // Verify every configured RX check has valid hooks and metadata
  for (int i = 0; i < cfg->rx_checks_len; i++) {
    for (uint8_t j = 0U; j < MAX_ADDR_CHECK_MSGS && cfg->rx_checks[i].msg[j].addr != 0U; j++) {
      const CanMsgCheck *m = &cfg->rx_checks[i].msg[j];
      __CPROVER_assert(m->len <= CANPACKET_DATA_SIZE_MAX, "rx check len <= 64");
      __CPROVER_assert(m->frequency >= 10U, "rx check frequency >= 10 Hz");
      if (!m->ignore_checksum) {
        __CPROVER_assert(hooks->get_checksum != NULL && hooks->compute_checksum != NULL,
                         "checksum hooks present when checksum checked");
      }
      if (!m->ignore_counter) {
        __CPROVER_assert(hooks->get_counter != NULL && m->max_counter > 0U,
                         "counter hook and max_counter > 0 present when counter checked");
      }
      if (!m->ignore_quality_flag) {
        __CPROVER_assert(hooks->get_quality_flag_valid != NULL,
                         "quality_flag hook present when quality flag checked");
      }
    }
  }
}

void proof_mode_rx_ub_and_invariants(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(TEST_MODE, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  init_symbolic_state_generic();
  if (nondet_bool()) {
    set_all_rx_valid_generic();
  }
  safety_a.state.controls_allowed = true;
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;

  current_copy = &safety_a;
  bool valid = rx_hook_copy(&msg);

  // Rule 1: Invalid monitored RX message ALWAYS clears controls_allowed
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid RX always exits controls");
  }

  // Rule 2: Seeing a check_relay TX address on its bus after transition timeout sets relay_malfunction
  if (cnt_before > 1U) {
    const safety_config *cfg = &safety_a.setup.current_safety_config;
    for (int i = 0; i < cfg->tx_msgs_len; i++) {
      const CanMsg *m = &cfg->tx_msgs[i];
      if (m->check_relay && (m->addr == msg.addr) && (m->bus == msg.bus)) {
        __CPROVER_assert(safety_a.state.relay_malfunction, "check_relay RX triggers relay_malfunction");
      }
    }
  }
}

void proof_mode_tx_ub_whitelist_and_relay(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(TEST_MODE, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  init_symbolic_state_generic();
  safety_ts = cbmc_timer_val;

  CANPacket_t msg = nondet_can_packet();
  bool relay_before = safety_a.state.relay_malfunction;
  bool whitelisted = tx_msg_safety_check(&msg,
                                         safety_a.setup.current_safety_config.tx_msgs,
                                         safety_a.setup.current_safety_config.tx_msgs_len);

  current_copy = &safety_a;
  bool allowed = tx_hook_copy(&msg);

  // Rule 1: Relay malfunction ALWAYS blocks TX
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all TX");
  }

  // Rule 2: Non-whitelisted messages ALWAYS blocked (except ALLOUTPUT and ELM327)
  if (TEST_MODE != SAFETY_ALLOUTPUT && TEST_MODE != SAFETY_ELM327) {
    if (!whitelisted) {
      __CPROVER_assert(!allowed, "non-whitelisted TX message blocked");
    }
  }
}

void proof_mode_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(TEST_MODE, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  init_symbolic_state_generic();

  int bus_num = nondet_int();
  int addr = nondet_int();
  int dst = safety_fwd_hook(bus_num, addr);

  // Rule 1: Destination bus always in {-1, 0, 2}
  __CPROVER_assert(dst == -1 || dst == 0 || dst == 2, "fwd returns valid bus or -1");

  // Rule 2: relay_malfunction, disable_forwarding, or non-{0,2} bus ALWAYS blocks forwarding
  if (safety_a.state.relay_malfunction ||
      safety_a.setup.current_safety_config.disable_forwarding ||
      (bus_num != 0 && bus_num != 2)) {
    __CPROVER_assert(dst == -1, "relay/disable_fwd/invalid-bus blocks forwarding");
  }

  // Rule 3: Static blocking on check_relay && !disable_static_blocking messages
  int expected_dst = (bus_num == 0) ? 2 : ((bus_num == 2) ? 0 : -1);
  if (expected_dst != -1) {
    const safety_config *cfg = &safety_a.setup.current_safety_config;
    for (int i = 0; i < cfg->tx_msgs_len; i++) {
      const CanMsg *m = &cfg->tx_msgs[i];
      if (m->check_relay && !m->disable_static_blocking &&
          (m->addr == (uint32_t)addr) && (m->bus == (unsigned int)expected_dst)) {
        __CPROVER_assert(dst == -1, "static check_relay TX addr blocked from forwarding");
      }
    }
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Rule 4: Stale RX (> 1s) exits controls on safety_tick()
  int n = safety_a.setup.current_safety_config.rx_checks_len;
  if (n > 0) {
    cbmc_timer_val = 2000000U;
    set_all_rx_valid_generic();
    safety_a.state.controls_allowed = true;
    int stale_idx = nondet_int();
    __CPROVER_assume(stale_idx >= 0 && stale_idx < n);
    uint32_t age = nondet_uint32_t();
    __CPROVER_assume(age <= 2000000U);
    safety_a.state.rx_status[stale_idx].last_timestamp = cbmc_timer_val - age;
    sync_safety_copies();

    safety_tick();

    if (age > 1000000U) {
      __CPROVER_assert(!safety_a.state.controls_allowed, "stale RX (>1s) exits controls");
      __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale RX flags rx_checks_invalid");
    } else {
      __CPROVER_assert(safety_a.state.controls_allowed, "fresh RX preserves controls");
      __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh RX keeps rx_checks valid");
    }
    __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
  }
}
