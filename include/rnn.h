// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_RNN_H
#define ATLAS_RNN_H

#include "pmat.h"
#include "gemm.h"
#include "loss.h"
#include "model.h"

typedef struct {
	int64_t* z;
	PMat h;
	int64_t* y;
	double loss;
	INCECache icache;
} RNNCache;

typedef struct {
	double* dE;
	double* dW_he;
	double* dW_hh;
	double* dW_yh;
	double* db_h;
	double* db_y;
} RNNGrads;

RNNCache cache_alloc(Config* cfg, HParams* hp, Arena* arena);
void rnn_forward(Config* cfg, RNN* model, RNNCache* cache, HParams* hp, int* tokens, int* neg_ids);

RNNGrads grads_alloc(Config* cfg, Arena* arena);
void zero_grads(Config* cfg, RNNGrads* grads);
void rnn_backward(Config* cfg, RNN* model, RNNCache* cache, RNNGrads* grads, HParams* hp, int* tokens, int* neg_ids);

#endif
