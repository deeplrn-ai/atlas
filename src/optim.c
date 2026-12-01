// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "optim.h"
#include <math.h>
#include <string.h>

Optim optim_alloc(Config* cfg, Arena* arena, const RNN* model, const int64_t* W_he, const int64_t* W_hh, const int64_t* W_yh) {
	Optim out;

	out.E.n = cfg->vocab_size * cfg->embed_dim;
	out.E.masters = (float*)arena_alloc(arena, out.E.n * sizeof(float));
	for (size_t i = 0; i < out.E.n; ++i) {
		out.E.masters[i] = (float)model->E[i];
	}
	out.E.m = (float*)arena_alloc(arena, out.E.n * sizeof(float));
	memset(out.E.m, 0, out.E.n * sizeof(float));
	out.E.v = (float*)arena_alloc(arena, out.E.n * sizeof(float));
	memset(out.E.v, 0, out.E.n * sizeof(float));

	out.W_he.n = cfg->hidden_dim * cfg->embed_dim;
	out.W_he.masters = (float*)arena_alloc(arena, out.W_he.n * sizeof(float));
	for (size_t i = 0; i < out.W_he.n; ++i) {
		out.W_he.masters[i] = (float)W_he[i];
	}
	out.W_he.m = (float*)arena_alloc(arena, out.W_he.n * sizeof(float));
	memset(out.W_he.m, 0, out.W_he.n * sizeof(float));
	out.W_he.v = (float*)arena_alloc(arena, out.W_he.n * sizeof(float));
	memset(out.W_he.v, 0, out.W_he.n * sizeof(float));

	out.W_hh.n = cfg->hidden_dim * cfg->hidden_dim;
	out.W_hh.masters = (float*)arena_alloc(arena, out.W_hh.n * sizeof(float));
	for (size_t i = 0; i < out.W_hh.n; ++i) {
		out.W_hh.masters[i] = (float)W_hh[i];
	}
	out.W_hh.m = (float*)arena_alloc(arena, out.W_hh.n * sizeof(float));
	memset(out.W_hh.m, 0, out.W_hh.n * sizeof(float));
	out.W_hh.v = (float*)arena_alloc(arena, out.W_hh.n * sizeof(float));
	memset(out.W_hh.v, 0, out.W_hh.n * sizeof(float));

	out.W_yh.n = cfg->embed_dim * cfg->hidden_dim;
	out.W_yh.masters = (float*)arena_alloc(arena, out.W_yh.n * sizeof(float));
	for (size_t i = 0; i < out.W_yh.n; ++i) {
		out.W_yh.masters[i] = (float)W_yh[i];
	}
	out.W_yh.m = (float*)arena_alloc(arena, out.W_yh.n * sizeof(float));
	memset(out.W_yh.m, 0, out.W_yh.n * sizeof(float));
	out.W_yh.v = (float*)arena_alloc(arena, out.W_yh.n * sizeof(float));
	memset(out.W_yh.v, 0, out.W_yh.n * sizeof(float));

	out.b_h.n = cfg->hidden_dim;
	out.b_h.masters = (float*)arena_alloc(arena, out.b_h.n * sizeof(float));
	for (size_t i = 0; i < out.b_h.n; ++i) {
		out.b_h.masters[i] = (float)model->b_h[i];
	}
	out.b_h.m = (float*)arena_alloc(arena, out.b_h.n * sizeof(float));
	memset(out.b_h.m, 0, out.b_h.n * sizeof(float));
	out.b_h.v = (float*)arena_alloc(arena, out.b_h.n * sizeof(float));
	memset(out.b_h.v, 0, out.b_h.n * sizeof(float));

	out.b_y.n = cfg->embed_dim;
	out.b_y.masters = (float*)arena_alloc(arena, out.b_y.n * sizeof(float));
	for (size_t i = 0; i < out.b_y.n; ++i) {
		out.b_y.masters[i] = (float)model->b_y[i];
	}
	out.b_y.m = (float*)arena_alloc(arena, out.b_y.n * sizeof(float));
	memset(out.b_y.m, 0, out.b_y.n * sizeof(float));
	out.b_y.v = (float*)arena_alloc(arena, out.b_y.n * sizeof(float));
	memset(out.b_y.v, 0, out.b_y.n * sizeof(float));

	out.t = 0;

	return out;
}

void optim_step_tensor(OptTensor* ot, HParams* hp, double* grads, double lr, double cbound, size_t t) {
	for (size_t i = 0; i < ot->n; ++i) {
		ot->m[i] = (hp->beta1 * ot->m[i]) + ((1 - hp->beta1) * grads[i]);
		ot->v[i] = (hp->beta2 * ot->v[i]) + ((1 - hp->beta2) * grads[i] * grads[i]);

		float m_hat = ot->m[i] * (1 / (1 - pow(hp->beta1, t)));
		float v_hat = ot->v[i] * (1 / (1 - pow(hp->beta2, t)));

		ot->masters[i] = ot->masters[i] - (lr * (m_hat / (sqrt(v_hat) + hp->eps)));
		ot->masters[i] = ot->masters[i] > cbound ? cbound : ot->masters[i] < -cbound ? 
											-cbound : ot->masters[i];
	}
}

int64_t tern_quant(float master) { return master > 0.5f ? 1 : (master < -0.5f ? -1 : 0); }

void sync_packed(OptTensor* ot, PMat* dest) {
	memset(dest->m, 0, dest->rows * dest->nwords * sizeof(uint64_t));
	memset(dest->s, 0, dest->rows * dest->nwords * sizeof(uint64_t));
	for (size_t i = 0; i < ot->n; ++i) {
		int64_t tern = tern_quant(ot->masters[i]);
		size_t dstr = i / dest->cols;
		size_t dstc = i % dest->cols;
		size_t dstid = dstr * dest->nwords + (dstc >> 6);
		dest->m[dstid] |= (tern != 0) ? (1ULL << (dstc & 63)) : 0;
		dest->s[dstid] |= (tern < 0) ? (1ULL << (dstc & 63)) : 0;
	}
}

void optim_sync(Config* cfg, Optim* optim, RNN* model) {
	for (size_t i = 0; i < cfg->vocab_size * cfg->embed_dim; ++i)
		model->E[i] = tern_quant(optim->E.masters[i]);

	sync_packed(&optim->E, &model->pE);
	sync_packed(&optim->W_he, &model->pW_he);
	sync_packed(&optim->W_hh, &model->pW_hh);
	sync_packed(&optim->W_yh, &model->pW_yh);

	for (size_t i = 0; i < cfg->hidden_dim; ++i) 
		model->b_h[i] = tern_quant(optim->b_h.masters[i]);

	for (size_t i = 0; i < cfg->embed_dim; ++i)
		model->b_y[i] = tern_quant(optim->b_y.masters[i]);
}

void optim_step(Optim* optim, HParams* hp, RNNGrads* grads, double cbound) {
	optim->t++;
	optim_step_tensor(&optim->E, hp, grads->dE, hp->lr_E, cbound, optim->t);
	optim_step_tensor(&optim->W_he, hp, grads->dW_he, hp->lr_W, cbound, optim->t);
	optim_step_tensor(&optim->W_hh, hp, grads->dW_hh, hp->lr_W, cbound, optim->t);
	optim_step_tensor(&optim->W_yh, hp, grads->dW_yh, hp->lr_W, cbound, optim->t);
	optim_step_tensor(&optim->b_h, hp, grads->db_h, hp->lr_W, cbound, optim->t);
	optim_step_tensor(&optim->b_y, hp, grads->db_y, hp->lr_W, cbound, optim->t);
}
