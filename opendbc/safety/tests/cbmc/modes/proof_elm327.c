#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_elm327_init_and_config(void) {
  uint16_t param = nondet_uint16_t();
  int status = set_safety_hooks(SAFETY_ELM327, param);

  __CPROVER_assert(status == 0, "SAFETY_ELM327 init succeeds for all params");
  __CPROVER_assert(!safety_a.state.controls_allowed, "controls start disallowed");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "relay_malfunction starts false");
  __CPROVER_assert(safety_a.setup.current_safety_mode == SAFETY_ELM327, "mode set to SAFETY_ELM327");
  __CPROVER_assert(safety_a.setup.current_safety_param == param, "safety_param recorded");
  __CPROVER_assert(safety_a.setup.current_safety_config.rx_checks_len == 0, "ELM327 has 0 RX checks");
  __CPROVER_assert(safety_a.setup.current_safety_config.tx_msgs_len == 0, "ELM327 uses dynamic TX rules");
  __CPROVER_assert(safety_a.setup.current_safety_config.disable_forwarding, "ELM327 disables forwarding");
  __CPROVER_assert(safety_a.setup.current_hooks->rx == NULL && safety_a.setup.current_hooks->fwd == NULL,
                   "ELM327 has NULL rx and fwd hooks");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after init");
}

void proof_elm327_tx_exact_diagnostic_rules(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_ELM327, param) == 0, "init succeeds");

  safety_a.state.controls_allowed = nondet_bool();
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  cbmc_timer_val = nondet_uint32_t();

  bool relay_before = safety_a.state.relay_malfunction;
  uint32_t len = GET_LEN(&msg);
  uint32_t addr = msg.addr;
  uint8_t frame_type = msg.data[0] >> 4;

  // The 5 exact ISO 15765-4 / GM camera diagnostic address classes
  bool is_29bit_functional = (addr == 0x18DB33F1U);
  bool is_29bit_physical = ((addr & 0x1FFF00FFU) == 0x18DA00F1U);
  bool is_11bit_600 = (addr >= 0x600U && addr <= 0x6FFU);
  bool is_11bit_700 = (addr >= 0x700U && addr <= 0x7FFU);
  bool is_gm_camera = (addr == 0x24BU);
  bool addr_allowed = is_29bit_functional || is_29bit_physical || is_11bit_600 || is_11bit_700 || is_gm_camera;
  bool gm_pci_ok = !is_gm_camera || (frame_type <= 3U);

  bool allowed = safety_tx_hook(&msg);

  // Rule 1: Relay malfunction ALWAYS blocks TX
  if (relay_before) {
    __CPROVER_assert(!allowed, "relay_malfunction blocks all ELM327 TX");
  }
  // Rule 2: Length MUST be exactly 8 bytes (DLC == 8; all 0..7 and 12..64 blocked)
  if (len != 8U) {
    __CPROVER_assert(!allowed, "non-8-byte message blocked in ELM327 TX");
  }
  // Rule 3: Any address outside the 5 diagnostic classes ALWAYS blocked
  if (!addr_allowed) {
    __CPROVER_assert(!allowed, "non-diagnostic address blocked in ELM327 TX");
  }
  // Rule 4: GM camera diagnostic address (0x24B) blocks reserved ISO 15765-2 frame types (4..15)
  if (is_gm_camera && frame_type > 3U) {
    __CPROVER_assert(!allowed, "GM camera diag 0x24B blocks reserved ISO-TP frame types > 3");
  }
  // Rule 5: Exact equivalence across all 2^29 addresses, all buses, all DLCs, all payloads
  bool expected = !relay_before && (len == 8U) && addr_allowed && gm_pci_ok;
  __CPROVER_assert(allowed == expected, "ELM327 TX hook matches exact ISO 15765-4 + GM 0x24B spec");

  // Rule 6: Non-vacuity — every allowed diagnostic class passes when !relay_before and len == 8
  if (!relay_before && (len == 8U) &&
      (is_29bit_functional || is_29bit_physical || is_11bit_600 || is_11bit_700 ||
       (is_gm_camera && frame_type <= 3U))) {
    __CPROVER_assert(allowed, "every valid diagnostic class is allowed (non-vacuous)");
  }
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(),
                   "safety_tx_hook preserves dual-copy equality");
}

void proof_elm327_tx_boundary_and_collision_rejects(void) {
  __CPROVER_assert(set_safety_hooks(SAFETY_ELM327, 0U) == 0, "init succeeds");
  safety_a.state.relay_malfunction = false;
  sync_safety_copies();

  // Representative boundary addresses and vehicle control addresses MUST be blocked on all buses & payloads
  uint32_t blocked_addrs[16] = {
    0x000U, 0x100U, 0x122U, 0x1E2U,
    0x24AU, 0x24CU, 0x2E4U, 0x3F2U,
    0x488U, 0x5FFU, 0x800U, 0x18DA00F0U,
    0x18DA00F2U, 0x18DB00F1U, 0x18DB33F0U, 0x18DC33F1U,
  };
  uint8_t idx = nondet_uint8_t();
  __CPROVER_assume(idx < 16U);

  CANPacket_t msg = nondet_can_packet();
  msg.addr = blocked_addrs[idx];
  __CPROVER_assert(!safety_tx_hook(&msg), "boundary and control addresses always blocked in ELM327");

  // GM camera 0x24B with wrong length OR reserved ISO-TP frame type (4..15) MUST be blocked
  CANPacket_t gm_bad = nondet_can_packet();
  gm_bad.addr = 0x24BU;
  __CPROVER_assume((GET_LEN(&gm_bad) != 8U) || ((gm_bad.data[0] >> 4) > 3U));
  __CPROVER_assert(!safety_tx_hook(&gm_bad), "malformed 0x24B (bad len or frame type > 3) blocked");

  // Valid 11-bit UDS 0x700 with any non-8 length (including CAN-FD 12..64) MUST be blocked
  CANPacket_t uds_bad_len = nondet_can_packet();
  uds_bad_len.addr = 0x700U;
  __CPROVER_assume(uds_bad_len.data_len_code != 8U);
  __CPROVER_assert(!safety_tx_hook(&uds_bad_len), "non-8-byte UDS 0x700 blocked");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "copies equal after reject checks");
}

void proof_elm327_rx_fwd_and_tick(void) {
  uint16_t param = nondet_uint16_t();
  __CPROVER_assert(set_safety_hooks(SAFETY_ELM327, param) == 0, "init succeeds");

  // Part 1: RX hook on arbitrary packet never dereferences NULL .rx, never enters controls or sets relay fault
  cbmc_timer_val = nondet_uint32_t();
  safety_a.state.safety_mode_cnt = nondet_uint32_t();
  __CPROVER_assume(safety_a.state.safety_mode_cnt <= 10000U);
  sync_safety_copies();

  CANPacket_t msg = nondet_can_packet();
  bool valid = safety_rx_hook(&msg);
  __CPROVER_assert(valid, "ELM327 RX returns valid (0 monitored RX checks)");
  __CPROVER_assert(!safety_a.state.controls_allowed, "ELM327 RX never enables controls");
  __CPROVER_assert(!safety_a.state.relay_malfunction, "ELM327 RX never sets relay_malfunction");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "RX preserves dual-copy equality");

  // Part 2: Forwarding is ALWAYS disabled for all (bus_num, addr)
  safety_a.state.relay_malfunction = nondet_bool();
  sync_safety_copies();
  int bus_num = nondet_int();
  int addr = nondet_int();
  __CPROVER_assert(safety_fwd_hook(bus_num, addr) == -1,
                   "ELM327 forwarding always returns -1 (disable_forwarding)");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "fwd preserves dual-copy equality");

  // Part 3: safety_tick increments safety_mode_cnt cleanly with 0 RX checks
  uint32_t cnt_before = safety_a.state.safety_mode_cnt;
  cbmc_timer_val = nondet_uint32_t();
  safety_tick();
  __CPROVER_assert(safety_a.state.safety_mode_cnt == cnt_before + 1U, "tick increments safety_mode_cnt");
  __CPROVER_assert(!safety_a.state.safety_rx_checks_invalid, "0 RX checks never marked invalid");
  __CPROVER_assert(!safety_redundancy_fault && cbmc_copies_equal(), "tick preserves dual-copy equality");
}
