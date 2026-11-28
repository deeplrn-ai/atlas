// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "rng.h"

static uint64_t state = 123456789ULL;

void rng_seed(uint64_t seed) { state = seed; }

uint64_t splitmix_64(void) {
	uint64_t z = (state += 0x9e3779b97f4a7c15ULL);

	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;

	return z ^ (z >> 31);
}

double rng_uniform(void) {
	return (splitmix_64() >> 11) * 0x1p-53;
}

int64_t rand_tern(void) {
	return (int64_t)(splitmix_64() % 3) - 1;
}

uint64_t rand_bin(void) {
	return splitmix_64() & 1ULL;
}
