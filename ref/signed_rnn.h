// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_SIGNED_RNN_H
#define ATLAS_SIGNED_RNN_H

#include "arena.h"
#include "config.h"
#include "loss.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
	int64_t* E;
	int64_t* W_he;
	int64_t* W_hh;
	int64_t* W_yh;
	int64_t* b_h;
	int64_t* b_y;
} SRNN;

typedef struct {
	int64_t* hi;
	int64_t* h;
	int64_t* z;
	int64_t* y;
	double loss;
	INCECache icache;
} SRNNCache;

typedef struct {
	double* dE;
	double* dW_he;
	double* dW_hh;
	double* dW_yh;
	double* db_h;
	double* db_y;
} SRNNGrads;

SRNN smodel_alloc(Config* cfg, Arena* arena);
SRNNCache scache_alloc(Config* cfg, HParams* hp, Arena* arena);
SRNNGrads sgrads_alloc(Config* cfg, Arena* arena);
void zero_sgrads(Config* cfg, SRNNGrads* grads);
void sgemm(int64_t* a, int64_t* b, int64_t* c, size_t a_rows, size_t b_rows, size_t fan_in);
void ternarize(int64_t* src, size_t len);
void signed_fwd(Config* cfg, SRNN* model, SRNNCache* cache, HParams* hp, int* tokens, int* neg_ids);
void signed_bwd(Config* cfg, SRNN* model, SRNNCache* cache, SRNNGrads* grads, HParams* hp, int* tokens, int* neg_ids);

#endif
