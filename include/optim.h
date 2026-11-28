// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_OPTIM_H
#define ATLAS_OPTIM_H

#include "arena.h"
#include "model.h"
#include "config.h"
#include "rnn.h"

typedef struct {
	float* masters;
	float* m;
	float* v;
	size_t n;
} OptTensor;

typedef struct {
	OptTensor E;
	OptTensor W_he;
	OptTensor W_hh;
	OptTensor W_yh;
	OptTensor b_h;
	OptTensor b_y;
	size_t t;
} Optim;

Optim optim_alloc(Config* cfg, Arena* arena, const RNN* model, const int64_t* W_he, const int64_t* W_hh, const int64_t* W_yh);
void optim_step_tensor(OptTensor* ot, HParams* hp, double* grads, double lr, double cbound, size_t t);
int64_t tern_quant(float master);
void sync_packed(OptTensor* ot, PMat* dest);
void optim_sync(Config* cfg, Optim* optim, RNN* model);
void optim_step(Optim* optim, HParams* hp, RNNGrads* grads, double lr, double cbound);

#endif
