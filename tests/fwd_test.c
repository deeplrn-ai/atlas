// Copyright (c) 2027 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "arena.h"
#include "pmat.h"
#include "gemm.h"
#include "loss.h"
#include "rng.h"
#include "config.h"
#include "data.h"
#include "token.h"
#include "model.h"
#include "rnn.h"
#include "dense_rnn.h"
#include <string.h>
#include <stdlib.h>

static void fill_ternary(int64_t* src, size_t len) {
	srand(42);
	for (size_t i = 0; i < len; ++i) {
		int r = rand() & 3;
		src[i] = r == 0 ? -1 : r == 1 ? 0 : 1;
	}
}

static void int2double(double* dest, int64_t* src, size_t len) {
	for (size_t i = 0; i < len; ++i) {
		dest[i] = (double)src[i];
	}
}

static void double2int(int64_t* dest, double* src, size_t len) {
	for (size_t i = 0; i < len; ++i) {
		dest[i] = (int64_t)src[i];
	}
}

static void fill_pmat(PMat* src) {
	for (size_t i = 0; i < src->rows * src->nwords; ++i) {
		src->m[i] = rand_bin();
		src->s[i] = rand_bin();
	}
}

static size_t file_size(char* path) {
	FILE* fptr = fopen(path, "r");

	if (fptr == NULL) {
		printf("Error opening %s\n", path);
		return 0;
	}

	fseek(fptr, 0L, SEEK_END);
	long size = ftell(fptr);
	fclose(fptr);

	return (size_t)size;
}

typedef struct {
	int64_t* E;
	int64_t* W_he;
	int64_t* W_hh;
	int64_t* W_yh;
	int64_t* b_h;
	int64_t* b_y;
} RefRNN;

static RefRNN build_ref(Config* cfg, Arena* arena) {
	RefRNN out;
	out.E = (int64_t*)
			arena_alloc(arena, cfg->vocab_size * cfg->embed_dim * sizeof(int64_t));
	fill_ternary(out.E, cfg->vocab_size * cfg->embed_dim);

	out.W_he = (int64_t*)
			arena_alloc(arena, cfg->hidden_dim * cfg->embed_dim * sizeof(int64_t));
	fill_ternary(out.W_he, cfg->hidden_dim * cfg->embed_dim);

	out.W_hh = (int64_t*)
			arena_alloc(arena, cfg->hidden_dim * cfg->hidden_dim * sizeof(int64_t));
	fill_ternary(out.W_hh, cfg->hidden_dim * cfg->hidden_dim);

	out.W_yh = (int64_t*)
			arena_alloc(arena, cfg->embed_dim * cfg->hidden_dim * sizeof(int64_t));
	fill_ternary(out.W_yh, cfg->embed_dim * cfg->hidden_dim);

	out.b_h = (int64_t*)
			arena_alloc(arena, cfg->hidden_dim * sizeof(int64_t));
	fill_ternary(out.b_h, cfg->hidden_dim);

	out.b_y = (int64_t*)
			arena_alloc(arena, cfg->embed_dim * sizeof(int64_t));
	fill_ternary(out.b_y, cfg->embed_dim);

	return out;
}

int main(void) {
	Arena* arena = arena_init((1UL << 30));

	Config cfg = {
		.embed_dim = 32,
		.hidden_dim = 64,
		.seq_len = 32,
	};
	HParams hp = {
		.n_negs = 3,
		.temp = 1.0,
		.beta1 = 0.9,
		.beta2 = 0.999,
		.eps = 1e-8,
		.lr_E = 0.03,
		.lr_W = 0.03,
	};

	char* path = "data/shakespeare.txt";
	size_t fsize = file_size(path);
	int* tokens = (int*)arena_alloc(arena, fsize * sizeof(int));
	double cdf[TOKENIZER_MAX_VOCAB];
	
	size_t corpus_len = load_data(path, &cfg, tokens);
	build_cdf(tokens, fsize, cdf);

	RefRNN ref = build_ref(&cfg, arena);
	RNN model = model_alloc(&cfg, arena);
	DRNN dmodel = drnn_alloc(&cfg, arena);

	int64_t orig_whh[cfg.hidden_dim * cfg.hidden_dim];
	memcpy(orig_whh, ref.W_hh, cfg.hidden_dim * cfg.hidden_dim * sizeof(int64_t));

	// fill model
	memcpy(model.E, ref.E, cfg.vocab_size * cfg.embed_dim * sizeof(int64_t));
	pack_mat(model.E, &model.pE);
	pack_mat(ref.W_he, &model.pW_he);
	int bf = memcmp(ref.W_hh, orig_whh, cfg.hidden_dim * cfg.hidden_dim * sizeof(int64_t));
	pack_mat(ref.W_hh, &model.pW_hh);
	int af = memcmp(ref.W_hh, orig_whh, cfg.hidden_dim * cfg.hidden_dim * sizeof(int64_t));
	pack_mat(ref.W_yh, &model.pW_yh);
	memcpy(model.b_h, ref.b_h, cfg.hidden_dim * sizeof(int64_t));
	memcpy(model.b_y, ref.b_y, cfg.embed_dim * sizeof(int64_t));

	printf("memcmp before: %d, memcmp after: %d\n", bf, af);

	// fill dmodel
	int2double(dmodel.E, ref.E, cfg.vocab_size * cfg.embed_dim);
	int2double(dmodel.W_he, ref.W_he, cfg.hidden_dim * cfg.embed_dim);
	int2double(dmodel.W_hh, ref.W_hh, cfg.hidden_dim * cfg.hidden_dim);
	int2double(dmodel.W_yh, ref.W_yh, cfg.embed_dim * cfg.hidden_dim);
	int2double(dmodel.b_h, ref.b_h, cfg.hidden_dim);
	int2double(dmodel.b_y, ref.b_y, cfg.embed_dim);

	// Gate 1: tgemm == dgemm equivalence (W_hh * W_hh)
	int g1 = 0;

	int64_t tgemm_out[cfg.hidden_dim * cfg.hidden_dim];
	tgemm(&model.pW_hh, &model.pW_hh, tgemm_out);

	double dgemm_out[cfg.hidden_dim * cfg.hidden_dim];
	dgemm(dmodel.W_hh, dmodel.W_hh, dgemm_out, cfg.hidden_dim, cfg.hidden_dim,
				cfg.hidden_dim);
	int64_t dgemm_int[cfg.hidden_dim * cfg.hidden_dim];
	double2int(dgemm_int, dgemm_out, cfg.hidden_dim * cfg.hidden_dim);
	
	int cmp = memcmp(tgemm_out, dgemm_int, cfg.hidden_dim * cfg.hidden_dim * sizeof(int64_t));
	if (!cmp) {
		g1 = 1;
		printf("Gate 1 passed\n");
	} else {
		printf("Gate 1 failed\n");
	}

	// Gate 2: ternary model == dense model equivalence
	RNNCache cache = cache_alloc(&cfg, &hp, arena);
	DRNNCache dcache = dcache_alloc(&cfg, arena);

	double tlosses[200];
	double dlosses[200];

	for (size_t epoch = 0; epoch < 200; ++epoch) {
		size_t base = (epoch * 32 * cfg.seq_len) % (corpus_len - (32 * cfg.seq_len));
		for (size_t w = 0; w < 32; ++w) {
			size_t start = base + (w * cfg.seq_len);
			int* window = tokens + start;
			int* negs = (int*)arena_alloc(arena, cfg.seq_len * hp.n_negs * sizeof(int));
			for (size_t t = 0; t < cfg.seq_len - 1; ++t) {
				sample_negs(cdf, cfg.vocab_size, window[t+1], negs + t * hp.n_negs, hp.n_negs);
			}
			rnn_forward(&cfg, &model, &cache, &hp, window, negs);
			dense_fwd(&cfg, &dmodel, &dcache, &hp, window, negs);
		}
		tlosses[epoch] = cache.loss;
		dlosses[epoch] = dcache.loss;
	}

	printf("g1=%d\n", g1);

	return 0;
}


