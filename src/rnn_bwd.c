// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "rnn.h"
#include "loss.h"
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

static void tern_ste(int64_t* z_row, double* mask_row, size_t n) {
	memset(mask_row, 0.0, n * sizeof(double));
	for (size_t i = 0; i < n; ++i) {
		if (llabs(z_row[i]) <= 1) mask_row[i] = 1;
	}
}

/* static void tern_outer(double* dW, PMat* pA_row, double* b_row, size_t b_n) {
	for (size_t i = 0; i < b_n; ++i) {
		double* dW_row = dW + i * pA_row->cols;
		for (size_t j = 0; j < pA_row->cols; ++j) {
			size_t id = j >> 6;
			uint64_t mask = 1ULL << (j & 63);
			if (pA_row->m[id] & mask) {
				uint64_t sign = pA_row->s[id] & mask;
				dW_row[j] += sign ? -b_row[i] : b_row[i];
			}
		}
	}
} */

static void tern_outer(double* dW, PMat* pA_row, double* b_row, size_t b_n) {
	for (size_t i = 0; i < pA_row->cols; ++i) {
		size_t id = i >> 6;
		uint64_t mask = 1ULL << (i & 63);
		if (pA_row->m[id] & mask) {
			uint64_t sign = pA_row->s[id] & mask;
			for (size_t j = 0; j < b_n; ++j) {
				double* dW_row = dW + j * pA_row->cols;
				dW_row[i] += sign ? -b_row[j] : b_row[j];
			}
		}
	}
}

static void tern_transpose(double* out_row, double* in_row, PMat* pW) {
	for (size_t i = 0; i < pW->rows; ++i) {
		PMat pW_row = pmat_get_row(pW, i);
		for (size_t j = 0; j < pW->cols; ++j) {
			size_t id = j >> 6;
			uint64_t mask = 1ULL << (j & 63);
			if (pW_row.m[id] & mask) {
				uint64_t sign = pW_row.s[id] & mask;
				out_row[j] += sign ? -in_row[i] : in_row[i];
			}
		}
	}
}

RNNGrads grads_alloc(Config* cfg, Arena* arena) {
	RNNGrads out;
	out.dE = (double*)arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(double));
	out.dW_he = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->embed_dim * sizeof(double));
	out.dW_hh = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->hidden_dim * sizeof(double));
	out.dW_yh = (double*)arena_alloc(arena, cfg->embed_dim * cfg->hidden_dim * sizeof(double));
	out.db_h = (double*)arena_alloc(arena, cfg->hidden_dim * sizeof(double));
	out.db_y = (double*)arena_alloc(arena, cfg->embed_dim * sizeof(double));

	return out;
}

void zero_grads(Config* cfg, RNNGrads* grads) {
	memset(grads->dE, 0, cfg->vocab_size * cfg->embed_dim * sizeof(double));
	memset(grads->dW_he, 0, cfg->hidden_dim * cfg->embed_dim * sizeof(double));
	memset(grads->dW_hh, 0, cfg->hidden_dim * cfg->hidden_dim * sizeof(double));
	memset(grads->dW_yh, 0, cfg->embed_dim * cfg->hidden_dim * sizeof(double));
	memset(grads->db_h, 0, cfg->hidden_dim * sizeof(double));
	memset(grads->db_y, 0, cfg->embed_dim * sizeof(double));
}

void rnn_backward(Config* cfg, RNN* model, RNNCache* cache, RNNGrads* grads, HParams* hp, int* tokens, int* neg_ids) {
	double dh_future[cfg->hidden_dim];
	memset(dh_future, 0.0, sizeof(dh_future));
	for (ssize_t t = cfg->seq_len - 2; t >= 0; --t) {
		double dh[cfg->hidden_dim];
		double dz[cfg->hidden_dim];
		double dy[cfg->embed_dim];
		PMat h_next = pmat_get_row(&cache->h, t + 1);
		PMat h_cur = pmat_get_row(&cache->h, t);
		PMat e_t = pmat_get_row(&model->pE, tokens[t]);

		memset(dh, 0.0, sizeof(dh));
		memset(dz, 0.0, sizeof(dz));
		memset(dy, 0.0, sizeof(dy));

		int64_t* y_t = cache->y + t * cfg->embed_dim;
		grad_infonce(y_t, dy, model->E, grads->dE, neg_ids + t * hp->n_negs, cfg->embed_dim, hp->n_negs, hp->temp, t, &cache->icache);

		for (size_t i = 0; i < cfg->embed_dim; ++i)
			grads->db_y[i] += dy[i];

		tern_transpose(dh, dy, &model->pW_yh);
		tern_outer(grads->dW_yh, &h_next, dy, cfg->embed_dim);

		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			dh[i] += dh_future[i];

		memset(dh_future, 0.0, sizeof(dh_future));

		tern_ste(cache->z + t * cfg->hidden_dim, dz, cfg->hidden_dim);
		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			dz[i] *= dh[i];
		}

		tern_outer(grads->dW_hh, &h_cur, dz, cfg->hidden_dim);
	
		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			grads->db_h[i] += dz[i];

		tern_outer(grads->dW_he, &e_t, dz, cfg->hidden_dim);

		tern_transpose(dh_future, dz, &model->pW_hh);
	}
}
