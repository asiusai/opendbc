#include "opendbc/safety/tests/cbmc/cbmc_common.h"

void proof_ignition_no_ub(void) {
  ignition_can_reset();
  // Two arbitrary CAN packets of any addr, bus, dlc, and payload must never trigger UB
  CANPacket_t m1 = nondet_can_packet();
  CANPacket_t m2 = nondet_can_packet();
  ignition_can_hook(&m1);
  ignition_can_hook(&m2);
}

void proof_ignition_tesla_counter_protection(void) {
  ignition_can_reset();
  __CPROVER_assert(!ignition_can && ignition_can_cnt == 0U, "reset clears ignition state");

  // First 0x221 message on bus 0, len 8: must NEVER change ignition_can (no prior counter)
  CANPacket_t m1 = nondet_can_packet_for(0x221U, 0U, 8U);
  ignition_can_cnt = 42U;
  ignition_can_hook(&m1);
  __CPROVER_assert(!ignition_can, "first Tesla 0x221 never enables ignition");
  __CPROVER_assert(ignition_can_cnt == 42U, "first Tesla 0x221 does not reset counter");

  uint8_t c1 = m1.data[6] >> 4;

  // Second 0x221 message on bus 0, len 8
  CANPacket_t m2 = nondet_can_packet_for(0x221U, 0U, 8U);
  uint8_t c2 = m2.data[6] >> 4;
  uint8_t power_state = (m2.data[0] >> 5U) & 0x3U;
  bool valid_step = (c2 == ((c1 + 1U) % 16U));

  ignition_can_hook(&m2);

  if (valid_step) {
    __CPROVER_assert(ignition_can == (power_state == 3U), "valid counter updates Tesla ignition exact");
    __CPROVER_assert(ignition_can_cnt == 0U, "valid counter resets ignition_can_cnt");
  } else {
    __CPROVER_assert(!ignition_can, "invalid counter never enables Tesla ignition");
    __CPROVER_assert(ignition_can_cnt == 42U, "invalid counter does not reset ignition_can_cnt");
  }
}

void proof_ignition_rivian_vw_psa_counter_protection(void) {
  // Verify that no counter-protected message can enable ignition on its first frame
  ignition_can_reset();

  uint8_t which = nondet_uint8_t();
  __CPROVER_assume(which < 4U);
  CANPacket_t m1;
  if (which == 0U) {
    m1 = nondet_can_packet_for(0x152U, 0U, 8U);  // Rivian
  } else if (which == 1U) {
    m1 = nondet_can_packet_for(0x3C0U, 0U, 4U);  // VW MEB
  } else if (which == 2U) {
    m1 = nondet_can_packet_for(0x432U, 0U, 8U);  // PSA bus 0
  } else {
    m1 = nondet_can_packet_for(0x432U, 2U, 8U);  // PSA bus 2
  }

  ignition_can_hook(&m1);
  __CPROVER_assert(!ignition_can, "first frame of counter-protected ignition msg never enables ignition");
}
