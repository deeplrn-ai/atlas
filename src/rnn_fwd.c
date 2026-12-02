// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "rnn.h"
#include <string.h>

RNNCache cache_alloc(Arena* arena, Config* cfg) {
	RNNCache out;

	size_t size = sizeof(int64_t);
	out.z = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->hidden_dim * size);
	out.h = pmat_create(arena, cfg->seq_len + 1, cfg->hidden_dim);
	out.ha = (int64_t*)arena_alloc(arena, cfg->hidden_dim * size);
	out.hr = (int64_t*)arena_alloc(arena, cfg->hidden_dim * size);
	out.y = (int64_t*)arena_alloc(arena, cfg->seq_len * cfg->embed_dim * size);
	out.loss = 0;

	return out;
}

void rnn_forward(Config* cfg, RNN* model, RNNCache* cache, HParams* hp, int* tokens, int* neg_ids) {
	for (size_t t = 0; t < cfg->seq_len; ++t) {
		PMat e_t = pmat_get_row(&model->pE, tokens[t]);
		tgemm(&e_t, &model->pW_he, cache->ha);

		PMat h_prev = pmat_get_row(&cache->h, t);
		tgemm(&h_prev, &model->pW_hh, cache->hr);

		for (size_t i = 0; i < cfg->hidden_dim; ++i)
			cache->ha[i] += cache->hr[i] + model->b_h[i];
	
		memcpy(cache->z + t * cfg->hidden_dim, cache->ha, cfg->hidden_dim * sizeof(int64_t));

		PMat h_t = pmat_get_row(&cache->h, t + 1);
		ternarize_and_pack(cache->ha, &h_t);

		int64_t* y_t = cache->y + t * cfg->embed_dim;
		tgemm(&h_t, &model->pW_yh, y_t);

		for (size_t i = 0; i < cfg->embed_dim; ++i)
			y_t[i] += model->b_y[i];

		if (t < cfg->seq_len - 1) {
			int* neg_ids_t = neg_ids + t * hp->n_negs;
			cache->loss += loss_infonce(y_t, model->E, tokens[t+1], neg_ids_t, cfg->embed_dim, hp->n_negs, hp->temp);
		}
	}
}
