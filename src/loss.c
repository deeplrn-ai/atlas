// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "loss.h"
#include <math.h>

static int64_t signed_dot(int64_t* arr_1, int64_t* arr_2, size_t n) {
	double out = 0;
	for (size_t i = 0; i < n; ++i) {
		out += arr_1[i] * arr_2[i];
	}

	return out;
}

double loss_infonce(int64_t* preds, int64_t* E, int pos_id, int* neg_ids, int tokens, size_t embed_dim, size_t n_negs, double temp) {
	int64_t* pos = E + pos_id * embed_dim;
	double s_pos = (double)signed_dot(preds, pos, embed_dim);
	double max_s = s_pos;

	double s_negs[n_negs];
	for (size_t i = 0; i < n_negs; ++i) {
		s_negs[i] = (double)signed_dot(preds, E + neg_ids[i] * embed_dim, embed_dim);
		max_s = s_negs[i] > max_s ? s_negs[i] : max_s;
	}

	double sum_exp = exp((s_pos - max_s) / temp);
	for (size_t i = 0; i < n_negs; ++i) {
		sum_exp += exp((s_negs[i] - max_s) / temp);
	}

	return log(sum_exp) - (s_pos / temp) + max_s;
}

void grad_infonce(int64_t* preds, double* dpreds, int64_t* E, double* dE, int pos_id, int* neg_ids, size_t embed_dim, size_t n_negs, double temp) {
	int64_t* pos = E + pos_id * embed_dim;
	double s_pos = (double)signed_dot(preds, pos, embed_dim);
	double max_s = s_pos;

	double s_negs[n_negs];
	for (size_t i = 0; i < n_negs; ++i) {
		s_negs[i] = (double)signed_dot(preds, E + neg_ids[i] * embed_dim, embed_dim);
		max_s = s_negs[i] > max_s ? s_negs[i] : max_s;
	}

	double sum_exp = exp((s_pos - max_s) / temp);
	for (size_t i = 0; i < n_negs; ++i) {
		sum_exp += exp((s_negs[i] - max_s) / temp);
	}

	double c_pos = ((exp((s_pos - max_s) / temp) / sum_exp) - 1) / temp;
	double* dE_pos = dE + pos_id * embed_dim;
	for (size_t i = 0; i < embed_dim; ++i) {
		dpreds[i] += c_pos * pos[i];
		dE_pos[i] += c_pos * preds[i];
	}

	for (size_t i = 0; i < n_negs; ++i) {
		double c_neg = (exp((s_negs[i] - max_s) / temp) / sum_exp) / temp;
		int64_t* E_neg = E + neg_ids[i] * embed_dim;
		double* dE_neg = dE + neg_ids[i] * embed_dim;
		for (size_t j = 0; j < embed_dim; ++j) {
			dpreds[j] += c_neg * E_neg[j];
			dE_neg[j] += c_neg * preds[j];
		}
	}
}
