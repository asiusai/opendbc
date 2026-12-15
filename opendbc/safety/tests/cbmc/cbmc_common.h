#ifndef CBMC_COMMON_H
#define CBMC_COMMON_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

_Static_assert(sizeof(int) == 4, "int must be 32-bit");
_Static_assert(sizeof(uint32_t) == 4, "uint32_t must be 32-bit");
_Static_assert(sizeof(uint64_t) == 8, "uint64_t must be 64-bit");
_Static_assert(sizeof(float) == 4, "float must be 32-bit IEEE-754");

// CBMC nondeterministic primitives
bool nondet_bool(void);
uint8_t nondet_uint8_t(void);
uint16_t nondet_uint16_t(void);
uint32_t nondet_uint32_t(void);
uint64_t nondet_uint64_t(void);
int nondet_int(void);
float nondet_float(void);

// Symbolic platform timer used by safety_rx_hook, safety_tx_hook, safety_tick
static uint32_t cbmc_timer_val = 0U;

uint32_t microsecond_timer_get(void) {
  return cbmc_timer_val;
}

#include "opendbc/safety/can.h"
#include "opendbc/safety/safety.h"
#include "opendbc/safety/ignition.h"

// Build an arbitrary CANPacket_t whose bitfields and payload bytes are unconstrained.
static CANPacket_t nondet_can_packet(void) {
  CANPacket_t msg;
  msg.fd = nondet_uint8_t() & 1U;
  msg.bus = nondet_uint8_t() & 7U;
  msg.data_len_code = nondet_uint8_t() & 0xFU;
  msg.rejected = nondet_uint8_t() & 1U;
  msg.returned = nondet_uint8_t() & 1U;
  msg.extended = nondet_uint8_t() & 1U;
  msg.addr = nondet_uint32_t() & 0x1FFFFFFFU;
  msg.checksum = nondet_uint8_t();
  for (uint32_t i = 0U; i < CANPACKET_DATA_SIZE_MAX; i++) {
    msg.data[i] = nondet_uint8_t();
  }
  return msg;
}

// Build a CANPacket_t with specific addr, bus, and dlc, and arbitrary payload bytes.
static CANPacket_t nondet_can_packet_for(uint32_t addr, uint8_t bus, uint8_t dlc) {
  CANPacket_t msg = nondet_can_packet();
  msg.addr = addr & 0x1FFFFFFFU;
  msg.bus = bus & 7U;
  msg.data_len_code = dlc & 0xFU;
  return msg;
}

// Build a valid sample_t invariant: min <= values[i] <= max and both are achieved.
static struct sample_t nondet_valid_sample(int lo, int hi) {
  struct sample_t s;
  for (int i = 0; i < MAX_SAMPLE_VALS; i++) {
    s.values[i] = nondet_int();
    __CPROVER_assume(s.values[i] >= lo && s.values[i] <= hi);
  }
  s.min = s.values[0];
  s.max = s.values[0];
  for (int i = 1; i < MAX_SAMPLE_VALS; i++) {
    if (s.values[i] < s.min) {
      s.min = s.values[i];
    }
    if (s.values[i] > s.max) {
      s.max = s.values[i];
    }
  }
  return s;
}

// Mirror safety_a into safety_b so dual-copy redundancy starts synchronized.
static void sync_safety_copies(void) {
  safety_b = safety_a;
  current_copy = &safety_a;
  safety_redundancy_fault = false;
}

// Byte-level equality check between safety_a and safety_b.
static bool cbmc_copies_equal(void) {
  return safety_states_equal();
}

#endif  // CBMC_COMMON_H
