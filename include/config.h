// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_CONFIG_H
#define ATLAS_CONFIG_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
	size_t seq_len;
	size_t embed_dim;
	size_t hidden_dim;
	size_t vocab_size;
} Config;

typedef struct {
	int64_t ref;
	uint64_t max_dist;
	size_t n_negs;
	double temp;
	double beta1;
	double beta2;
	double eps;
	double lr_E;
	double lr_W;
} HParams;

#endif
