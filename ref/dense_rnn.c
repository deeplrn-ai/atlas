// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "dense_rnn.h"
#include <string.h>
#include <math.h>

DRNN drnn_alloc(Config* cfg, Arena* arena) {
	DRNN out;
	out.E = (double*)arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(double));
	out.W_he = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->embed_dim * sizeof(double));
	out.W_hh = (double*)arena_alloc(arena, cfg->hidden_dim * cfg->hidden_dim * sizeof(double));
	out.W_yh = (double*)arena_alloc(arena, cfg->embed_dim * cfg->hidden_dim * sizeof(double));
	out.b_h = (double*)arena_alloc(arena, cfg->hidden_dim * sizeof(double));
	out.b_y = (double*)arena_alloc(arena, cfg->embed_dim * sizeof(double));

	return out;
}

DRNNCache dcache_alloc(Config* cfg, Arena* arena) {
	DRNNCache out;
	out.hi = (double*)arena_alloc(arena, cfg->hidden_dim * sizeof(double));
	out.h = (double*)arena_alloc(arena, cfg->seq_len * cfg->hidden_dim * sizeof(double));
	out.z = (double*)arena_alloc(arena, cfg->seq_len * cfg->hidden_dim * sizeof(double));
	out.y = (double*)arena_alloc(arena, cfg->seq_len * cfg->embed_dim * sizeof(double));
	out.loss = 0;

	return out;
}

void dgemm(double* a, double* b, double* c, size_t a_rows, size_t b_rows, size_t cols) {
	for (size_t i = 0; i < a_rows; ++i) {
		for (size_t j = 0; j < b_rows; ++j) {
			double acc = 0;
			double* a_row = a + i * cols;
			double* b_row = b + j * cols;
			for (size_t k = 0; k < cols; ++k) {
				acc += a_row[k] * b_row[k];
			}
			c[i * b_rows + j] = acc;
		}
	}
}

static void ternarize(double* src, size_t len) {
	for (size_t i = 0; i < len; ++i) {
		src[i] = src[i] > 1 ? 1 : (src[i] < -1 ? -1 : src[i]);
	}
}

static double vector_dot(double* a, double* b, size_t n) {
	double out = 0;
	for (size_t i = 0; i < n; ++i) {
		out += a[i] * b[i];
	}

	return out;
}

static double loss_infonce(double* preds, double* E, int pos_id, int* neg_ids, size_t embed_dim, size_t n_negs, double temp) {
	double* pos = E + pos_id * embed_dim;
	double s_pos = vector_dot(preds, pos, embed_dim);
	double max_s = s_pos;

	double s_negs[n_negs];
	for (size_t i = 0; i < n_negs; ++i) {
		double* neg_i = E + neg_ids[i] * embed_dim;
		s_negs[i] = vector_dot(preds, neg_i, embed_dim);
		max_s = s_negs[i] > max_s ? s_negs[i] : max_s;
	}

	double sum_exp = exp((s_pos - max_s) / temp);
	for (size_t i = 0; i < n_negs; ++i) {
		sum_exp += exp((s_negs[i] - max_s) / temp);
	}

	return log(sum_exp) - s_pos / temp + max_s / temp;
}

static void grad_infonce(double* preds, double* dpreds, double* E, double* dE, int pos_id, int* neg_ids, size_t embed_dim, size_t n_negs, double temp) {
	double* pos = E + pos_id * embed_dim;
	double s_pos = vector_dot(preds, pos, embed_dim);
	double max_s = s_pos;

	double s_negs[n_negs];
	for (size_t i = 0; i < n_negs; ++i) {
		double* neg_i = E + neg_ids[i] * embed_dim;
		s_negs[i] = vector_dot(preds, neg_i, embed_dim);
		max_s = s_negs[i] > max_s ? s_negs[i] : max_s;
	}

	double sum_exp = exp((s_pos - max_s) / temp);
	for (size_t i = 0; i < n_negs; ++i) {
		sum_exp += exp((s_negs[i] - max_s) / temp);
	}

	double c_pos = ((exp((s_pos - max_s) / temp) / sum_exp) - 1) / temp;
	double* dE_pos = dE + pos_id * embed_dim;
	for (size_t i = 0; i < embed_dim; ++i) {
		dpreds[i] += c_pos * dE_pos[i];
		dE_pos[i] += c_pos * dpreds[i];
	}

	for (size_t i = 0; i < n_negs; ++i) {
		double* dE_neg = dE + neg_ids[i] * embed_dim;
		double c_neg = exp((s_negs[i] - max_s) / temp) / temp;
		for (size_t j = 0; j < embed_dim; ++j) {
			dpreds[j] += c_neg * dE_neg[j];
			dE_neg[j] += c_neg * dpreds[j];
		}
	}
}

void dense_fwd(Config* cfg, DRNN* model, DRNNCache* cache, HParams* hp, int* tokens, int* neg_ids) {
	for (size_t t = 0; t < cfg->seq_len; ++t) {
		double* e_t = model->E + tokens[t] * cfg->embed_dim;
		dgemm(e_t, model->W_he, cache->hi, 1, cfg->hidden_dim, cfg->embed_dim);

		double* h_prev = cache->h + t * cfg->hidden_dim;
		double* h_t = cache->h + (t+1) * cfg->hidden_dim;
		dgemm(h_prev, model->W_hh, h_t, 1, cfg->hidden_dim, cfg->hidden_dim);

		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			h_t[i] += cache->hi[i] + model->b_h[i];

		memcpy(cache->z + t * cfg->hidden_dim, h_t, cfg->hidden_dim * sizeof(double));
		ternarize(h_t, cfg->hidden_dim);

		double* y_t = cache->y + t * cfg->embed_dim;
		dgemm(h_t, model->W_yh, y_t, 1, cfg->embed_dim, cfg->hidden_dim);

		if (t < cfg->seq_len - 1) {
			int* neg_ids_t = neg_ids + t * hp->n_negs;
			cache->loss += loss_infonce(y_t, model->E, tokens[t+1], neg_ids_t, cfg->embed_dim, hp->n_negs, hp->temp);		
		}
	}
}
