// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_RNG_H
#define ATLAS_RNG_H

#include <stdint.h>

void rng_seed(uint64_t seed);
uint64_t splitmix_64(void);
double rng_uniform(void);
int64_t rand_tern(void);
uint64_t rand_bin(void);

#endif
