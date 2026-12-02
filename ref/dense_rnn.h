// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_DENSE_RNN_H
#define ATLAS_DENSE_RNN_H

#include "arena.h"
#include "config.h"
#include <stddef.h>

typedef struct {
	double* E;
	double* W_he;
	double* W_hh;
	double* W_yh;
	double* b_h;
	double* b_y;
} DRNN;

typedef struct {
	double* hi;
	double* h;
	double* z;
	double* y;
	double loss;
} DRNNCache;

DRNN drnn_alloc(Config* cfg, Arena* arena);
DRNNCache dcache_alloc(Config* cfg, Arena* arena);
void dgemm(double* a, double* b, double* c, size_t rows, size_t cols, size_t in);
void dense_fwd(Config* cfg, DRNN* model, DRNNCache* cache, HParams* hp, int* tokens, int* neg_ids);

#endif
