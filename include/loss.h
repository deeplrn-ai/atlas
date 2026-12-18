// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_LOSS_H
#define ATLAS_LOSS_H

#include "pmat.h"
#include "config.h"
#include <stdint.h>

typedef struct {
	double* s_pos;
	double* s_negs;
	double* max_s;
	double* sum_exp;
	int64_t* pos_ids;
} INCECache;

INCECache icache_alloc(Config* cfg, HParams* hp, Arena* arena);
double loss_infonce(int64_t* preds, int64_t* E, PMat* pE, int pos_id, int* neg_ids, size_t embed_dim, size_t n_negs, double temp, size_t t, INCECache* icache);

void grad_infonce(int64_t* preds, double* dpreds, int64_t* E, double* dE, int* neg_ids, size_t embed_dim, size_t n_negs, double temp, size_t t, INCECache* icache);

#endif
