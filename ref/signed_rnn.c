// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "signed_rnn.h"
#include "loss.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>

SRNN smodel_alloc(Config* cfg, Arena* arena) {
	SRNN out;
	out.E = (int64_t*)arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(int64_t));
	out.W_he = (int64_t*)arena_alloc(arena, cfg->hidden_dim * cfg->embed_dim * sizeof(int64_t));
	out.W_hh = (int64_t*)arena_alloc(arena, cfg->hidden_dim * cfg->hidden_dim * sizeof(int64_t));
	out.W_yh = (int64_t*)arena_alloc(arena, cfg->embed_dim * cfg->hidden_dim * sizeof(int64_t));
	out.b_h = (int64_t*)arena_alloc(arena, cfg->hidden_dim * sizeof(int64_t));
	out.b_y = (int64_t*)arena_alloc(arena, cfg->embed_dim * sizeof(int64_t));

	return out;
}

SRNNCache scache_alloc(Config* cfg, Arena* arena) {
	SRNNCache out;
	out.hi = (int64_t*)arena_alloc(arena, cfg->hidden_dim * sizeof(int64_t));
	out.h = (int64_t*)arena_alloc(arena, (cfg->seq_len + 1) * cfg->hidden_dim * sizeof(int64_t));
	memset(out.h, 0, cfg->hidden_dim * sizeof(int64_t));

	out.z = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->hidden_dim * sizeof(int64_t));
	out.y = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->embed_dim * sizeof(int64_t));
	out.loss = 0;

	return out;
}

SRNNGrads sgrads_alloc(Config* cfg, Arena* arena) {
	SRNNGrads out;
	out.dE = (double*)arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(double));
	out.dW_he = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->embed_dim * sizeof(double));
	out.dW_hh = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->hidden_dim * sizeof(double));
	out.dW_yh = (double*)arena_alloc(arena, cfg->embed_dim * cfg->hidden_dim * sizeof(double));
	out.db_h = (double*)arena_alloc(arena, cfg->hidden_dim * sizeof(double));
	out.db_y = (double*)arena_alloc(arena, cfg->embed_dim * sizeof(double));

	return out;
}

void zero_sgrads(Config* cfg, SRNNGrads* grads) {
	memset(grads->dE, 0, cfg->vocab_size * cfg->embed_dim * sizeof(double));
	memset(grads->dW_he, 0, cfg->hidden_dim * cfg->embed_dim * sizeof(double));
	memset(grads->dW_hh, 0, cfg->hidden_dim * cfg->hidden_dim * sizeof(double));
	memset(grads->dW_yh, 0, cfg->embed_dim * cfg->hidden_dim * sizeof(double));
	memset(grads->db_h, 0, cfg->hidden_dim * sizeof(double));
	memset(grads->db_y, 0, cfg->embed_dim * sizeof(double));
}

void sgemm(int64_t* a, int64_t* b, int64_t* c, size_t a_rows, size_t b_rows, size_t fan_in) {
	for (size_t i = 0; i < a_rows; ++i) {
		for (size_t j = 0; j < b_rows; ++j) {
			int64_t acc = 0;
			int64_t* a_row = a + i * fan_in;
			int64_t* b_row = b + j * fan_in;
			for (size_t k = 0; k < fan_in; ++k) {
				acc += a_row[k] * b_row[k];
			}
			c[i * b_rows + j] = acc;
		}
	}
}

void ternarize(int64_t* src, size_t len) {
	for (size_t i = 0; i < len; ++i) {
		src[i] = src[i] > 1 ? 1 : (src[i] < -1 ? -1 : src[i]);
	}
}

void signed_fwd(Config* cfg, SRNN* model, SRNNCache* cache, HParams* hp, int* tokens, int* neg_ids) {
	for (size_t t = 0; t < cfg->seq_len; ++t) {
		int64_t* e_t = model->E + tokens[t] * cfg->embed_dim;
		sgemm(e_t, model->W_he, cache->hi, 1, cfg->hidden_dim, cfg->embed_dim);

		int64_t* h_prev = cache->h + t * cfg->hidden_dim;
		int64_t* h_t = cache->h + (t+1) * cfg->hidden_dim;
		sgemm(h_prev, model->W_hh, h_t, 1, cfg->hidden_dim, cfg->hidden_dim);

		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			h_t[i] += cache->hi[i] + model->b_h[i];

		memcpy(cache->z + t * cfg->hidden_dim, h_t, cfg->hidden_dim * sizeof(int64_t));
		ternarize(h_t, cfg->hidden_dim);

		int64_t* y_t = cache->y + t * cfg->embed_dim;
		sgemm(h_t, model->W_yh, y_t, 1, cfg->embed_dim, cfg->hidden_dim);

		for (size_t i = 0; i < cfg->embed_dim; ++i)
			y_t[i] += model->b_y[i];

		if (t < cfg->seq_len - 1) {
			int* neg_ids_t = neg_ids + t * hp->n_negs;
			cache->loss += loss_infonce(y_t, model->E, tokens[t+1], neg_ids_t, cfg->embed_dim, hp->n_negs, hp->temp);		
		}
	}
}

static void clip_bw(int64_t* z, double* dz, size_t n) {
	memset(dz, 0, n * sizeof(double));
	for (size_t i = 0; i < n; ++i) {
		if (llabs(z[i]) <= 1) dz[i] = 1;
	}
}

void signed_bwd(Config* cfg, SRNN* model, SRNNCache* cache, SRNNGrads* grads, HParams* hp, int* tokens, int* neg_ids) {
	double dh_future[cfg->hidden_dim];
	memset(dh_future, 0, sizeof(dh_future));
	for (ssize_t t = cfg->seq_len-2; t >= 0; --t) {
		double dh[cfg->hidden_dim];
		double dz[cfg->hidden_dim];
		double dy[cfg->embed_dim];

		memset(dh, 0, sizeof(dh));
		memset(dz, 0, sizeof(dz));
		memset(dy, 0, sizeof(dy));

		
		grad_infonce(cache->y + t * cfg->embed_dim, dy, model->E, grads->dE, tokens[t+1], neg_ids + t * hp->n_negs, cfg->embed_dim, hp->n_negs, hp->temp);

		for (size_t i = 0; i < cfg->embed_dim; ++i) {
			grads->db_y[i] += dy[i];
		}

		for (size_t i = 0; i < cfg->embed_dim; ++i) {
			int64_t* W_yh_i = model->W_yh + i * cfg->hidden_dim;
			for (size_t j = 0; j < cfg->hidden_dim; ++j) {
				dh[j] += dy[i] * W_yh_i[j];
			}
		}
	
		int64_t* h_t = cache->h + (t+1) * cfg->hidden_dim;
		for (size_t i = 0; i < cfg->embed_dim; ++i) {
			double* dW_yh_i = grads->dW_yh + i * cfg->hidden_dim;
			for (size_t j = 0; j < cfg->hidden_dim; ++j) {
				dW_yh_i[j] += dy[i] * h_t[j];
			}
		}

		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			dh[i] += dh_future[i];
		}

		memset(dh_future, 0, sizeof(dh_future));

		clip_bw(cache->z + t * cfg->hidden_dim, dz, cfg->hidden_dim);
		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			dz[i] *= dh[i];
		}

		int64_t* h_prev = cache->h + t * cfg->hidden_dim;
		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			double* dW_hh_i = grads->dW_hh + i * cfg->hidden_dim;
			for (size_t j = 0; j < cfg->hidden_dim; ++j) {
				dW_hh_i[j] += dz[i] * h_prev[j];
			}
		}

		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			grads->db_h[i] += dz[i];

		int64_t* e_t = model->E + tokens[t] * cfg->embed_dim;
		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			double* dW_he_i = grads->dW_he + i * cfg->embed_dim;
			for (size_t j = 0; j < cfg->embed_dim; ++j) {
				dW_he_i[j] += dz[i] * e_t[j];
			}
		}

		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			int64_t* W_hh_i = model->W_hh + i * cfg->hidden_dim;
			for (size_t j = 0; j < cfg->hidden_dim; ++j) {
				dh_future[j] += dz[i] * W_hh_i[j];
			}
		}
	}
}
