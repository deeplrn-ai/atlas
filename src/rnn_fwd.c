// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "rnn.h"
#include <string.h>

RNNCache cache_alloc(Config* cfg, HParams* hp, Arena* arena) {
	RNNCache out;

	size_t size = sizeof(int64_t);
	out.z = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->hidden_dim * size);
	out.h = pmat_create(arena, cfg->seq_len + 1, cfg->hidden_dim);
	out.y = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->embed_dim * size);
	out.loss = 0;
	out.icache = icache_alloc(cfg, hp, arena);

	return out;
}

void rnn_forward(Config* cfg, RNN* model, RNNCache* cache, HParams* hp, int* tokens, int* neg_ids) {
	for (size_t t = 0; t < cfg->seq_len - 1; ++t) {
		int64_t* z_t = cache->z + t * cfg->hidden_dim;

		PMat e_t = pmat_get_row(&model->pE, tokens[t]);
		tgemm(&e_t, &model->pW_he, z_t);

		PMat h_prev = pmat_get_row(&cache->h, t);
		tgemm_acc(&h_prev, &model->pW_hh, z_t);

		PMat h_t = pmat_get_row(&cache->h, t + 1);
		memset(h_t.m, 0, h_t.nwords * sizeof(int64_t));
		memset(h_t.s, 0, h_t.nwords * sizeof(int64_t));
		for (size_t i = 0; i < cfg->hidden_dim; ++i) {
			z_t[i] += model->b_h[i];
			int64_t val = z_t[i] > 0 ? 1 : (z_t[i] < 0 ? -1 : 0);
			size_t id = i >> 6;
			h_t.m[id] |= (val != 0) ? (1ULL << (i & 63)) : 0;
			h_t.s[id] |= (val < 0) ? (1ULL << (i & 63)) : 0;
		}
	
		int64_t* y_t = cache->y + t * cfg->embed_dim;
		tgemm_bias(&h_t, &model->pW_yh, y_t, model->b_y);

		int* neg_ids_t = neg_ids + t * hp->n_negs;
		cache->loss += loss_infonce(y_t, model->E, &model->pE, tokens[t+1], neg_ids_t, cfg->embed_dim, hp->n_negs, hp->temp, t, &cache->icache);
	}
}
