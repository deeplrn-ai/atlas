// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_CONV2D_H
#define ATLAS_CONV2D_H

#include "arena.h"
#include "pmat.h"
#include "ptensor.h"

typedef struct {
	size_t D;
	size_t D_out;
	size_t K;
	size_t C_in;
	size_t C_out;
	size_t pad;
	size_t dil;
	size_t stride;
	size_t pool_i;
	size_t pool_j;
	size_t P_out;
	size_t p_pad;
} CNNConfig;

typedef struct {
	double* d_input;
	double* d_kernel;
	double* d_bias;
} CNNGrads;

typedef struct {
	double* dz;
	int64_t* z;
	int64_t* inp;
	int64_t* ker;
} CNNGradCache;

void pad_2d(PMat* in, size_t pad, PMat* out);
void conv2d_sc(PMat* input, PMat* padded, PMat* kernel, CNNConfig* cfg, int64_t* output, PMat* slc);
PTensor conv2d(PTensor* input, PTensor* kernel, int64_t* bias, CNNConfig* cfg, Arena* arena);
void maxpool2d_sc(PMat* input, PMat* padded, CNNConfig* cfg, int64_t* output, PMat* slc);
PTensor maxpool2d(PTensor* input, CNNConfig* cfg, Arena* arena);

CNNGrads cgrads_alloc(CNNConfig* cfg, Arena* arena);
CNNGradCache cgcache_alloc(CNNConfig* cfg, Arena* arena);
void conv2d_bw(PTensor* input, PTensor* kernel, double* delta, PTensor* zt, CNNConfig* cfg, CNNGrads* grads, CNNGradCache* cache);

#endif
