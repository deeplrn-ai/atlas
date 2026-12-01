// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "model.h"
#include <string.h>

RNN model_alloc(Config* cfg, Arena* arena) {
	RNN out;

	out.E = (int64_t*)arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(int64_t));
	out.pE = pmat_create(arena, cfg->vocab_size, cfg->embed_dim);
	out.pW_he = pmat_create(arena, cfg->hidden_dim, cfg->embed_dim);
	out.pW_hh = pmat_create(arena, cfg->hidden_dim, cfg->hidden_dim);
	out.pW_yh = pmat_create(arena, cfg->embed_dim, cfg->hidden_dim);
	out.b_h = (int64_t*)arena_alloc(arena, cfg->hidden_dim * sizeof(int64_t));
	out.b_y = (int64_t*)arena_alloc(arena, cfg->embed_dim * sizeof(int64_t));

	return out;
}

void copy_model(Config* cfg, RNN* dest, RNN* src) {
	memcpy(dest->E, src->E, cfg->vocab_size * cfg->embed_dim * sizeof(int64_t));

	memcpy(dest->pE.m, src->pE.m, cfg->vocab_size * dest->pE.nwords * sizeof(uint64_t));
	memcpy(dest->pE.s, src->pE.s, cfg->vocab_size * dest->pE.nwords * sizeof(uint64_t));

	memcpy(dest->pW_he.m, src->pW_he.m, dest->pW_he.rows * dest->pW_he.nwords * sizeof(uint64_t));
	memcpy(dest->pW_he.s, src->pW_he.s, dest->pW_he.rows * dest->pW_he.nwords * sizeof(uint64_t));

	memcpy(dest->pW_hh.m, src->pW_hh.m, dest->pW_hh.rows * dest->pW_hh.nwords * sizeof(uint64_t));
	memcpy(dest->pW_hh.s, src->pW_hh.s, dest->pW_hh.rows * dest->pW_hh.nwords * sizeof(uint64_t));

	memcpy(dest->pW_yh.m, src->pW_yh.m, dest->pW_yh.rows * dest->pW_yh.nwords * sizeof(uint64_t));
	memcpy(dest->pW_yh.s, src->pW_yh.s, dest->pW_yh.rows * dest->pW_yh.nwords * sizeof(uint64_t));

	memcpy(dest->b_h, src->b_h, cfg->hidden_dim * sizeof(int64_t));
	memcpy(dest->b_y, src->b_y, cfg->embed_dim * sizeof(int64_t));
}
