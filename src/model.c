// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "model.h"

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
