#include "opendbc/safety/tests/cbmc/cbmc_common.h"

// Helper: set expected 4-bit rolling counter in byte 6 low nibble for 0x201.
static void body_set_counter_on_msg(CANPacket_t *msg, uint8_t cnt) {
  msg->data[6] = (uint8_t)((msg->data[6] & 0xF0U) | (cnt & 0x0FU));
}

// Helper: populate valid Body CRC-8 (poly 0xD5, reverse byte order) in byte 7.
static void body_set_valid_checksum(CANPacket_t *msg) {
  msg->data[7] = (uint8_t)body_compute_checksum(msg);
}

// Helper: mark the Body RX check (0x201) valid and fresh at cbmc_timer_val.
static void body_set_all_rx_valid(void) {
  safety_a.state.rx_status[0].msg_seen = true;
  safety_a.state.rx_status[0].index = 0U;
  safety_a.state.rx_status[0].valid_checksum = true;
  safety_a.state.rx_status[0].valid_quality_flag = true;
  safety_a.state.rx_status[0].wrong_counters = 0;
  safety_a.state.rx_status[0].lagging = false;
  safety_a.state.rx_status[0].last_timestamp = cbmc_timer_val;
  safety_a.state.rx_status[0].last_counter = 0U;
  sync_safety_copies();
}

void proof_body_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_BODY, param);

  __CPROVER_assert(status == 0, "SAFETY_BODY init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.current_safety_config.disable_forwarding, "forwarding disabled for body");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 1, "1 Body RX check (0x201)");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks[0].msg[0].addr == 0x201U &&
                   safety_a.setup.current_safety_config.rx_checks[0].msg[0].bus == 0U &&
                   safety_a.setup.current_safety_config.rx_checks[0].msg[0].len == 8U,
                   "Body RX check is 0x201 on bus 0 len 8");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 4, "4 Body TX whitelist entries");
  for (int i = 0; i < 4; i++) {
    __CPROVER_assert(!safety_a.setup.current_safety_config.tx_msgs[i].check_relay,
                     "Body TX entries do not check relay");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_body_tx_whitelist_and_flasher(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool controls_before = safety_a.state.controls_allowed;
  bool relay_before = safety_a.state.relay_malfunction;

  bool is_flasher_addr = msg_matches(&msg, 0x1U, 0U, 8U);
  bool is_250_len8 = msg_matches(&msg, 0x250U, 0U, 8U);
  bool is_250_len6 = msg_matches(&msg, 0x250U, 0U, 6U);
  bool is_251_len5 = msg_matches(&msg, 0x251U, 0U, 5U);
  bool is_whitelisted = is_250_len8 || is_250_len6 || is_251_len5 || is_flasher_addr;
  bool is_magic_250 = is_250_len8 && (GET_BYTES_64_LE(&msg, 0, 8) == 0x0AB00B1EDEADFACEULL);

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Exact specification across ALL arbitrary packets and states
  bool expected = !relay_before && is_whitelisted && (controls_before || is_flasher_addr || is_magic_250);
  __CPROVER_assert(allowed == expected,
                   "Body TX exact spec: whitelist + !relay + (controls_allowed or 0x1 or magic 0x250)");

  // Rule 2: Explicit checks when controls disallowed
  if (!controls_before && allowed) {
    __CPROVER_assert(is_flasher_addr || is_magic_250,
                     "disengaged Body TX permits only 0x1 len 8 or magic 0x250 len 8");
  }
  // Rule 3: Non-vacuity — magic 0x250 (0x0AB00B1EDEADFACEULL) and 0x1 both pass when disengaged
  if (!controls_before && !relay_before && (is_flasher_addr || is_magic_250)) {
    __CPROVER_assert(allowed, "CAN flasher 0x1 and magic 0x250 allowed when disengaged (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_body_rx_no_ub_and_validation(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, param) == 0, "init succeeds");

  cbmc_timer_val = nondet_uint32_t();
  body_set_all_rx_valid();
  bool controls_before = nondet_bool();
  safety_a.state.controls_allowed = controls_before;
  safety_a.state.relay_malfunction = false;
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool is_motors_data = msg_matches(&msg, 0x201U, 0U, 8U);

  bool valid = safety_rx_hook(&msg);

  // Rule 1: Invalid 0x201 exits controls
  if (!valid) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "invalid 0x201 exits controls");
  }
  // Rule 2: Valid 0x201 enters controls; non-0x201 RX never enters controls
  if (is_motors_data && valid) {
    __CPROVER_assert(safety_a.state.controls_allowed, "valid 0x201 enters controls");
  }
  if (!is_motors_data) {
    __CPROVER_assert(valid, "non-0x201 RX returns valid");
    __CPROVER_assert(safety_a.state.controls_allowed == controls_before,
                     "non-0x201 RX never changes controls_allowed");
  }
  // Rule 3: Body has no check_relay TX messages, so RX never triggers relay_malfunction
  __CPROVER_assert(!safety_a.state.relay_malfunction, "Body RX never sets relay_malfunction");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");
}

void proof_body_rx_bad_checksum_counter_blocks(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, 0U) == 0, "init succeeds");
  cbmc_timer_val = 100000U;
  body_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet_for(0x201U, 0U, 8U);

  if (nondet_bool()) {
    // Bad CRC-8 (poly 0xD5) checksum
    uint32_t comp = body_compute_checksum(&msg);
    __CPROVER_assume(msg.data[7] != (uint8_t)comp);
  } else {
    // 5th wrong counter
    safety_a.state.rx_status[0].wrong_counters = MAX_WRONG_COUNTERS - 1;
    safety_a.state.rx_status[0].last_counter = 0U;
    sync_safety_copies();
    uint8_t actual_cnt = body_get_counter(&msg);
    __CPROVER_assume(actual_cnt != 1U);
    body_set_valid_checksum(&msg);
  }

  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(!valid, "bad CRC-8 or 5th wrong counter rejects 0x201 RX");
  __CPROVER_assert(!safety_a.state.controls_allowed, "rejected 0x201 RX exits controls");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after rejected RX");
}

void proof_body_fwd_and_tick(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, 0U) == 0, "init succeeds");

  // Part 1: Forwarding is ALWAYS disabled for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  int bus_num = nondet_int();
  int addr = nondet_int();
  __CPROVER_assert(safety_fwd_hook(bus_num, addr) == -1,
                   "Body forwarding always returns -1 (disable_forwarding)");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 2: 1s stale RX timeout on 0x201
  cbmc_timer_val = 2000000U;
  body_set_all_rx_valid();
  safety_a.state.controls_allowed = true;
  uint32_t age = nondet_uint32_t();
  __CPROVER_assume(age <= 2000000U);
  safety_a.state.rx_status[0].last_timestamp = cbmc_timer_val - age;
  sync_safety_copies();

  safety_tick();

  if (age > 1000000U) {
    __CPROVER_assert(!safety_a.state.controls_allowed, "stale 0x201 (>1s) exits controls");
    __CPROVER_assert(safety_a.state.safety_rx_checks_invalid, "stale 0x201 flags rx_checks_invalid");
  } else {
    __CPROVER_assert(safety_a.state.controls_allowed, "fresh 0x201 (<=1s) preserves controls");
    __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "fresh 0x201 keeps rx_checks valid");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}

void proof_body_end_to_end_rx_then_tx(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_BODY, 0U) == 0, "init succeeds");
  cbmc_timer_val = 500000U;
  sync_safety_copies();

  uint8_t event = nondet_uint8_t();
  __CPROVER_assume(event < 3U);

  if (event == 0U) {
    // 1. Cold start -> valid 0x201 RX enables controls -> torque command 0x250 len 6 allowed
    CANPacket_t torque_tx = nondet_can_packet_for(0x250U, 0U, 6U);
    __CPROVER_assert(!safety_tx_hook(&torque_tx), "0x250 len 6 blocked before valid 0x201 RX");

    // Full 8-byte CRC-8 coverage is proved in proof_body_rx_no_ub_and_validation and
    // proof_body_rx_bad_checksum_counter_blocks; pin middle bytes so E2E CRC stays fast.
    CANPacket_t rx = {0};
    rx.addr = 0x201U;
    rx.bus = 0U;
    rx.data_len_code = 8U;
    rx.data[0] = nondet_uint8_t();
    body_set_counter_on_msg(&rx, 1U);
    body_set_valid_checksum(&rx);
    __CPROVER_assert(safety_rx_hook(&rx), "valid 0x201 RX accepted");
    __CPROVER_assert(safety_tx_hook(&torque_tx), "0x250 len 6 allowed after valid 0x201 RX");
  } else if (event == 1U) {
    // 2. Engaged -> bad CRC-8 on 0x201 exits controls -> blocks non-magic 0x250 & 0x251
    body_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    CANPacket_t bad_rx = {0};
    bad_rx.addr = 0x201U;
    bad_rx.bus = 0U;
    bad_rx.data_len_code = 8U;
    bad_rx.data[0] = nondet_uint8_t();
    bad_rx.data[7] = (uint8_t)(body_compute_checksum(&bad_rx) ^ 0xFFU);
    __CPROVER_assert(!safety_rx_hook(&bad_rx), "bad CRC-8 rejected");

    CANPacket_t tx_251 = nondet_can_packet_for(0x251U, 0U, 5U);
    __CPROVER_assert(!safety_tx_hook(&tx_251), "bad CRC-8 blocks subsequent 0x251 TX");

    CANPacket_t tx_250 = nondet_can_packet_for(0x250U, 0U, 8U);
    __CPROVER_assume(GET_BYTES_64_LE(&tx_250, 0, 8) != 0x0AB00B1EDEADFACEULL);
    __CPROVER_assert(!safety_tx_hook(&tx_250), "bad CRC-8 blocks subsequent non-magic 0x250 TX");
  } else {
    // 3. Engaged -> stale 0x201 (>1s) tick -> blocks 0x250 len 6, still permits flasher magic 0x250 len 8
    body_set_all_rx_valid();
    safety_a.state.controls_allowed = true;
    sync_safety_copies();

    cbmc_timer_val = 2000000U;
    safety_tick();

    CANPacket_t tx_torque = nondet_can_packet_for(0x250U, 0U, 6U);
    __CPROVER_assert(!safety_tx_hook(&tx_torque), "stale 0x201 tick blocks 0x250 len 6 TX");

    CANPacket_t tx_magic = {0};
    tx_magic.addr = 0x250U;
    tx_magic.bus = 0U;
    tx_magic.data_len_code = 8U;
    tx_magic.data[0] = 0xCEU;
    tx_magic.data[1] = 0xFAU;
    tx_magic.data[2] = 0xADU;
    tx_magic.data[3] = 0xDEU;
    tx_magic.data[4] = 0x1EU;
    tx_magic.data[5] = 0x0BU;
    tx_magic.data[6] = 0xB0U;
    tx_magic.data[7] = 0x0AU;
    __CPROVER_assert(safety_tx_hook(&tx_magic), "flasher magic 0x250 still allowed after stale timeout");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "end-to-end sequence preserves dual-copy redundancy");
}
