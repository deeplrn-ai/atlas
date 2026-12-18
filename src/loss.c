// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "loss.h"
#include <math.h>

static int64_t signed_dot(int64_t* arr_1, int64_t* arr_2, size_t n) {
	int64_t out = 0;
	for (size_t i = 0; i < n; ++i) {
		out += arr_1[i] * arr_2[i];
	}

	return out;
}

INCECache icache_alloc(Config* cfg, HParams* hp, Arena* arena) {
	INCECache out;
	out.s_pos = (double*)arena_alloc(arena, cfg->seq_len * sizeof(double));
	out.s_negs = (double*)arena_alloc(arena, cfg->seq_len * hp->n_negs * sizeof(double));
	out.max_s = (double*)arena_alloc(arena, cfg->seq_len * sizeof(double));
	out.sum_exp = (double*)arena_alloc(arena, cfg->seq_len * sizeof(double));
	out.pos_ids = (int64_t*)arena_alloc(arena, cfg->seq_len * sizeof(int64_t));

	return out;
}

double loss_infonce(int64_t* preds, int64_t* E, PMat* pE, int pos_id, int* neg_ids, size_t embed_dim, size_t n_negs, double temp, size_t t, INCECache* icache) {
	icache->pos_ids[t] = pos_id;
	if (pE) {
		PMat rows[n_negs + 1];
		rows[0] = pmat_get_row(pE, pos_id);
		icache->s_pos[t] = 0;
		for (size_t i = 1; i < n_negs + 1; ++i) {
			icache->s_negs[t * n_negs + (i-1)] = 0;
			rows[i] = pmat_get_row(pE, neg_ids[i-1]);
		}
	
		for (size_t i = 0; i < embed_dim; ++i) {
			size_t id = i >> 6;
			uint64_t mask = 1ULL << (i & 63);
			for (size_t r = 0; r < n_negs + 1; ++r) {
				if (rows[r].m[id] & mask) {
					uint64_t sign = rows[r].s[id] & mask;
					if (r == 0) {
						icache->s_pos[t] += sign ? -preds[i] : preds[i];
					} else {
						icache->s_negs[t * n_negs + r-1] += sign ? -preds[i] : preds[i];
					}
				}
			}
		}
	} else {
		int64_t* pos = E + icache->pos_ids[t] * embed_dim;
		icache->s_pos[t] = (double)signed_dot(preds, pos, embed_dim);
		for (size_t i = 0; i < n_negs; ++i) {
			icache->s_negs[t * n_negs + i] = 	
				(double)signed_dot(preds, E + neg_ids[i] * embed_dim, embed_dim);
		}
	}
	
	icache->max_s[t] = icache->s_pos[t];
	for (size_t i = 0; i < n_negs; ++i) {
		icache->max_s[t] = 
			icache->s_negs[t * n_negs + i] > icache->max_s[t] ? 
			icache->s_negs[t * n_negs + i] : icache->max_s[t];
	}

	icache->sum_exp[t] = exp((icache->s_pos[t] - icache->max_s[t]) / temp);
	for (size_t i = 0; i < n_negs; ++i) {
		icache->sum_exp[t] += exp((icache->s_negs[t * n_negs + i] - icache->max_s[t]) / temp);
	}

	return log(icache->sum_exp[t]) - (icache->s_pos[t] / temp) + (icache->max_s[t] / temp);
}

void grad_infonce(int64_t* preds, double* dpreds, int64_t* E, double* dE, int* neg_ids, size_t embed_dim, size_t n_negs, double temp, size_t t, INCECache* icache) {
	int64_t* pos = E + icache->pos_ids[t] * embed_dim;
	double c_pos = 
		((exp((icache->s_pos[t] - icache->max_s[t]) / temp) / icache->sum_exp[t]) - 1) / temp;
	double* dE_pos = dE + icache->pos_ids[t] * embed_dim;
	for (size_t i = 0; i < embed_dim; ++i) {
		dpreds[i] += c_pos * pos[i];
		dE_pos[i] += c_pos * preds[i];
	}

	for (size_t i = 0; i < n_negs; ++i) {
		double c_neg = 
			(exp((icache->s_negs[t * n_negs + i] - icache->max_s[t]) / temp) 
			/ icache->sum_exp[t]) / temp;
		int64_t* E_neg = E + neg_ids[i] * embed_dim;
		double* dE_neg = dE + neg_ids[i] * embed_dim;
		for (size_t j = 0; j < embed_dim; ++j) {
			dpreds[j] += c_neg * E_neg[j];
			dE_neg[j] += c_neg * preds[j];
		}
	}
}
