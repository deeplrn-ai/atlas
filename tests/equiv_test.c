// Copyright (c) 2026 Atharva Bhutani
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
#include "optim.h"
#include "signed_rnn.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

static char CORPUS[] = "data/shakespeare.txt";

static long file_size(const char* path) {
	FILE* f = fopen(path, "r");
	if (f == NULL) return 0;
	fseek(f, 0L, SEEK_END);
	long size = ftell(f);
	fclose(f);
	return size;
}

static void fill_ternary(int64_t* src, size_t len) {
	for (size_t i = 0; i < len; ++i)
		src[i] = rand_tern();
}

static int masters_bounded(const float* masters, size_t n, float bound) {
	for (size_t i = 0; i < n; ++i) {
		if (isfinite(masters[i]) && fabsf(masters[i]) <= bound) continue;
		return 0;
	}
	return 1;
}

#define EVAL_WINDOWS 40

static double eval_fixed(Config* cfg, HParams* hp, int* tokens, RNN* model, RNNCache* cache, int* eval_negs) {
	cache->loss = 0.0;
	for (size_t w = 0; w < EVAL_WINDOWS; ++w) {
		int* window = tokens + w * cfg->seq_len;
		int* negs = eval_negs + w * (cfg->seq_len - 1) * hp->n_negs;
		rnn_forward(cfg, model, cache, hp, window, negs);
	}
	return cache->loss;
}

typedef struct {
	RNN model;
	SRNN smodel;
	int* tokens;
	int* neg_ids;
	RNNCache cache;
	SRNNCache scache;
	RNNGrads grads;
	SRNNGrads sgrads;
	RNN rmodel;
	Optim optim;
	Arena* arena;
	size_t corpus_len;
	double cdf[TOKENIZER_MAX_VOCAB];
} Fixture;

static Fixture fixture_alloc(Config* cfg, Arena* arena) {
	Fixture out;
	out.model = model_alloc(cfg, arena);
	out.smodel = smodel_alloc(cfg, arena);

	out.cache = cache_alloc(arena, cfg);
	out.scache = scache_alloc(cfg, arena);

	out.grads = grads_alloc(cfg, arena);
	out.sgrads = sgrads_alloc(cfg, arena);

	out.rmodel = model_alloc(cfg, arena);

	out.tokens = NULL;
	out.neg_ids = NULL;
	out.arena = arena;
	out.corpus_len = 0;

	return out;
}

static int fixture_build(Fixture* f, Config* cfg, uint64_t seed) {
	rng_seed(seed);

	char* path = CORPUS;
	long fbytes = file_size(path);
	if (fbytes <= 0) {
		fprintf(stderr, "fixture_build: cannot size %s\n", path);
		return 1;
	}

	f->tokens = (int*)arena_alloc(f->arena, (size_t)fbytes * sizeof(int));
	f->corpus_len = load_data(path, cfg, f->tokens);
	build_cdf(f->tokens, f->corpus_len, f->cdf);

	fill_ternary(f->smodel.E, cfg->vocab_size * cfg->embed_dim);
	fill_ternary(f->smodel.W_he, cfg->hidden_dim * cfg->embed_dim);
	fill_ternary(f->smodel.W_hh, cfg->hidden_dim * cfg->hidden_dim);
	fill_ternary(f->smodel.W_yh, cfg->embed_dim * cfg->hidden_dim);
	fill_ternary(f->smodel.b_h, cfg->hidden_dim);
	fill_ternary(f->smodel.b_y, cfg->embed_dim);

	memcpy(f->model.E, f->smodel.E, cfg->vocab_size * cfg->embed_dim * sizeof(int64_t));
	pack_mat(f->model.E, &f->model.pE);
	pack_mat(f->smodel.W_he, &f->model.pW_he);
	pack_mat(f->smodel.W_hh, &f->model.pW_hh);
	pack_mat(f->smodel.W_yh, &f->model.pW_yh);
	memcpy(f->model.b_h, f->smodel.b_h, cfg->hidden_dim * sizeof(int64_t));
	memcpy(f->model.b_y, f->smodel.b_y, cfg->embed_dim * sizeof(int64_t));

	f->optim = optim_alloc(cfg, f->arena, &f->model, f->smodel.W_he, f->smodel.W_hh, f->smodel.W_yh);

	memset(f->cache.h.m, 0, f->cache.h.nwords * sizeof(uint64_t));
	memset(f->cache.h.s, 0, f->cache.h.nwords * sizeof(uint64_t));
	memset(f->scache.h, 0, cfg->hidden_dim * sizeof(int64_t));

	return 0;
}

static int compare_int(const char* tag, const int64_t* a, const int64_t* b, size_t n) {
	if (memcmp(a, b, n * sizeof(int64_t)) == 0) return 0;

	size_t first = SIZE_MAX, count = 0;
	for (size_t i = 0; i < n; ++i) {
		if (a[i] != b[i]) {
			if (count == 0) first = i;
			count++;
		}
	}

	fprintf(stderr, "%s: FAIL idx=%zu a=%lld b=%lld count=%zu/%zu\n",
			tag, first, (long long)a[first], (long long)b[first], count, n);

	return 1;
}

static int compare_exact(const char* tag, const void* a, const void* b, size_t n, size_t elem_size) {
	const unsigned char* pa = (const unsigned char*)a;
	const unsigned char* pb = (const unsigned char*)b;

	if (memcmp(a, b, n * elem_size) == 0) return 0;

	size_t first = SIZE_MAX, count = 0;
	for (size_t i = 0; i < n; ++i) {
		if (memcmp(pa + i * elem_size, pb + i * elem_size, elem_size) != 0) {
			if (count == 0) first = i;
			count++;
		}
	}

	fprintf(stderr, "%s: FAIL idx=%zu count=%zu/%zu bytes:", tag, first, count, n);
	for (size_t j = 0; j < elem_size; ++j)
		fprintf(stderr, " %02x/%02x", pa[first * elem_size + j], pb[first * elem_size + j]);
	fprintf(stderr, "\n");

	return 1;
}

static int compare_rel(const char* tag, const double* a, const double* b, size_t n, double tol, double abs_floor) {
	if (memcmp(a, b, n * sizeof(double)) == 0) return 0;

	size_t first = SIZE_MAX, count = 0;
	double max_diff = 0.0;

	for (size_t i = 0; i < n; ++i) {
		double diff = fabs(a[i] - b[i]);
		if (diff > max_diff) max_diff = diff;

		int ok;
		if (isnan(a[i]) || isnan(b[i])) ok = 0;
		else if (a[i] == b[i]) ok = 1;
		else if (isinf(a[i]) || isinf(b[i])) ok = 0;
		else ok = diff <= abs_floor + tol * fmax(fabs(a[i]), fabs(b[i]));

		if (!ok) {
			if (count == 0) first = i;
			count++;
		}
	}

	if (count == 0) return 0;

	fprintf(stderr, "%s: FAIL idx=%zu a=%.17g b=%.17g diff=%.3e max_diff=%.3e count=%zu/%zu tol=%g abs_floor=%g\n",
			tag, first, a[first], b[first], fabs(a[first] - b[first]), max_diff, count, n, tol, abs_floor);

	return 1;
}

int stage_f(Fixture* f, Config* cfg, HParams* hp) {
	int failed = 0;
	size_t corpus = f->corpus_len;
	int* tokens = f->tokens;

	for (size_t epoch = 0; epoch < 200; ++epoch) {
		size_t block = 32 * cfg->seq_len;

		if (cfg->seq_len == 0 || corpus < block) {
			fprintf(stderr, "stage_f: corpus=%zu too small for block=%zu\n", corpus, block);
			return 1;
		}

		size_t span = corpus - block;
		size_t base = span ? (epoch * block) % span : 0;
		for (size_t w = 0; w < 32; ++w) {
			size_t start = base + (w * cfg->seq_len);
			int* window = tokens + start;
			int negs[cfg->seq_len * hp->n_negs];
			memset(negs, 0, cfg->seq_len * hp->n_negs * sizeof(int));
			for (size_t t = 0; t < cfg->seq_len - 1; ++t) {
				sample_negs(f->cdf, cfg->vocab_size, window[t+1], negs + t * hp->n_negs, hp->n_negs);
			}
			
			f->cache.loss = 0;
			f->scache.loss = 0;
			rnn_forward(cfg, &f->model, &f->cache, hp, window, negs);
			signed_fwd(cfg, &f->smodel, &f->scache, hp, window, negs);

			int64_t hunp[(cfg->seq_len + 1) * cfg->hidden_dim];
			unpack_mat(&f->cache.h, hunp);

			failed |= compare_int("z", f->cache.z, f->scache.z, cfg->seq_len * cfg->hidden_dim);
			failed |= compare_int("h", hunp, f->scache.h, (cfg->seq_len + 1) * cfg->hidden_dim);
			failed |= compare_int("y", f->cache.y, f->scache.y, cfg->seq_len * cfg->embed_dim);
			failed |= compare_exact("loss", &f->cache.loss, &f->scache.loss, 1, sizeof(double));
		}
	}

	return failed;
}

int stage_b(Fixture* f, Config* cfg, HParams* hp) {
	int failed = 0;
	size_t corpus = f->corpus_len;
	int* tokens = f->tokens;

	for (size_t epoch = 0; epoch < 200; ++epoch) {
		size_t block = 32 * cfg->seq_len;

		if (cfg->seq_len == 0 || corpus < block) {
			fprintf(stderr, "stage_b: corpus=%zu too small for block=%zu\n", corpus, block);
			return 1;
		}

		size_t span = corpus - block;
		size_t base = span ? (epoch * block) % span : 0;
		int* negs = (int*)arena_alloc(f->arena, cfg->seq_len * hp->n_negs * sizeof(int));
		for (size_t w = 0; w < 32; ++w) {
			size_t start = base + (w * cfg->seq_len);
			int* window = tokens + start;
			for (size_t t = 0; t < cfg->seq_len - 1; ++t) {
				sample_negs(f->cdf, cfg->vocab_size, window[t+1], negs + t * hp->n_negs, hp->n_negs);
			}

			f->cache.loss = 0;
			f->scache.loss = 0;
			rnn_forward(cfg, &f->model, &f->cache, hp, window, negs);
			signed_fwd(cfg, &f->smodel, &f->scache, hp, window, negs);

			zero_grads(cfg, &f->grads);
			zero_sgrads(cfg, &f->sgrads);

			rnn_backward(cfg, &f->model, &f->cache, &f->grads, hp, window, negs);
			signed_bwd(cfg, &f->smodel, &f->scache, &f->sgrads, hp, window, negs);

			failed |= compare_exact("dE", f->grads.dE, f->sgrads.dE, 
									cfg->vocab_size * cfg->embed_dim, sizeof(double));
			failed |= compare_exact("dW_he", f->grads.dW_he, f->sgrads.dW_he, 
									cfg->hidden_dim * cfg->embed_dim, sizeof(double));
			failed |= compare_exact("dW_hh", f->grads.dW_hh, f->sgrads.dW_hh, 
									cfg->hidden_dim * cfg->hidden_dim, sizeof(double));
			failed |= compare_exact("dW_yh", f->grads.dW_yh, f->sgrads.dW_yh, 
									cfg->embed_dim * cfg->hidden_dim, sizeof(double));
			failed |= compare_exact("db_h", f->grads.db_h, f->sgrads.db_h, 
									cfg->hidden_dim, sizeof(double));
			failed |= compare_exact("db_y", f->grads.db_y, f->sgrads.db_y, 
									cfg->embed_dim, sizeof(double));
		}
	}

	return failed;
}

int stage_t(Fixture* f, Config* cfg, HParams* hp) {
	int failed = 0;
	size_t corpus = f->corpus_len;
	int* tokens = f->tokens;

	copy_model(cfg, &f->rmodel, &f->model);

	size_t block = 32 * cfg->seq_len;
	size_t eval_block = EVAL_WINDOWS * cfg->seq_len;
	size_t need = block > eval_block ? block : eval_block;

	if (cfg->seq_len == 0) {
		fprintf(stderr, "stage_t: seq_len=0\n");
		return 1;
	}

	if (corpus < need) {
		fprintf(stderr, "stage_t: corpus=%zu < need=%zu (block=%zu, eval_block=%zu)\n",
				corpus, need, block, eval_block);
		return 1;
	}

	int* eval_negs = (int*)arena_alloc(f->arena, EVAL_WINDOWS * (cfg->seq_len-1) * hp->n_negs * sizeof(int));

	int* dst = eval_negs;
	for (size_t w = 0; w < EVAL_WINDOWS; ++w) {
		int* window = tokens + w * cfg->seq_len;
		for (size_t t = 1; t < cfg->seq_len; ++t) {
			sample_negs(f->cdf, cfg->vocab_size, window[t], dst, hp->n_negs);
			dst += hp->n_negs;
		}
	}

	double loss_init = eval_fixed(cfg, hp, f->tokens, &f->model, &f->cache, eval_negs);

	double epoch_loss[200] = {0};
	for (size_t epoch = 0; epoch < 200; ++epoch) {
		size_t span = corpus - block;
		size_t base = span ? (epoch * block) % span : 0;
		int* negs = (int*)arena_alloc(f->arena, cfg->seq_len * hp->n_negs * sizeof(int));
		for (size_t w = 0; w < 32; ++w) {
			size_t start = base + (w * cfg->seq_len);
			int* window = tokens + start;
			for (size_t t = 0; t < cfg->seq_len - 1; ++t) {
				sample_negs(f->cdf, cfg->vocab_size, window[t+1], negs + t * hp->n_negs, hp->n_negs);
			}
			
			f->cache.loss = 0;
			rnn_forward(cfg, &f->model, &f->cache, hp, window, negs);
			zero_grads(cfg, &f->grads);
			rnn_backward(cfg, &f->model, &f->cache, &f->grads, hp, window, negs);

			optim_step(&f->optim, hp, &f->grads, 0.005, 1.0);
			optim_sync(cfg, &f->optim, &f->model);

			epoch_loss[epoch] += f->cache.loss;
		}
	}

	double loss_final = eval_fixed(cfg, hp, f->tokens, &f->model, &f->cache, eval_negs);

	// Changed (Retired G3)

	failed |= (memcmp(f->model.pW_he.m, f->rmodel.pW_he.m, 
			f->model.pW_he.rows * f->model.pW_he.nwords * sizeof(uint64_t)) == 0) &&
	(memcmp(f->model.pW_he.s, f->rmodel.pW_he.s,
			f->model.pW_he.rows * f->model.pW_he.nwords * sizeof(uint64_t)) == 0);

	failed |= (memcmp(f->model.pW_hh.m, f->rmodel.pW_hh.m,
			f->model.pW_hh.rows * f->model.pW_hh.nwords * sizeof(uint64_t)) == 0) &&
	(memcmp(f->model.pW_hh.s, f->rmodel.pW_hh.s,
			f->model.pW_hh.rows * f->model.pW_hh.nwords * sizeof(uint64_t)) == 0);

	failed |= (memcmp(f->model.pW_yh.m, f->rmodel.pW_yh.m,
			f->model.pW_yh.rows * f->model.pW_yh.nwords * sizeof(uint64_t)) == 0) &&
	(memcmp(f->model.pW_yh.s, f->rmodel.pW_yh.s,
			f->model.pW_yh.rows * f->model.pW_yh.nwords * sizeof(uint64_t)) == 0);

	failed |= (memcmp(f->model.b_h, f->rmodel.b_h, cfg->hidden_dim * sizeof(int64_t)) == 0);
	failed |= (memcmp(f->model.b_y, f->rmodel.b_y, cfg->embed_dim * sizeof(int64_t)) == 0);

	// Bounded (G4)

	for (size_t i = 0; i < 200; ++i) {
		 failed |= (!isfinite(epoch_loss[i]) || epoch_loss[i] < 0);
	}

	failed |= !masters_bounded(f->optim.E.masters, f->optim.E.n, 1.0) ||
			!masters_bounded(f->optim.W_he.masters, f->optim.W_he.n, 1.0) ||
			!masters_bounded(f->optim.W_hh.masters, f->optim.W_hh.n, 1.0) ||
			!masters_bounded(f->optim.W_yh.masters, f->optim.W_yh.n, 1.0) ||
			!masters_bounded(f->optim.b_h.masters, f->optim.b_h.n, 1.0) ||
			!masters_bounded(f->optim.b_y.masters, f->optim.b_y.n, 1.0);

	// Moved (G5)

	size_t e_size = cfg->vocab_size * cfg->embed_dim;
	size_t dct = 0, onct = 0, offct = 0;
	for (size_t i = 0; i < e_size; ++i) {
		if (f->model.E[i] != f->rmodel.E[i]) dct++;
		if (f->rmodel.E[i] == 0 && llabs(f->model.E[i]) == 1) onct++;
		else if (llabs(f->rmodel.E[i]) == 1 && f->model.E[i] == 0) offct++;
	}

	failed |= ((double)dct / e_size < 0.01);
	failed |= (onct < 1 || offct < 1);

	// Descent (G2)

	failed |= loss_final < loss_init ? 0 : 1;
	fprintf(stderr, "stage_t: loss_init=%.6f loss_final=%.6f ratio=%.4f\n", loss_init, loss_final, loss_final / loss_init);
	
	return failed;
}

int main(void) {
	Arena* arena = arena_init(1UL << 30);
	if (arena == NULL) {
		fprintf(stderr, "equiv_test: arena_init failed\n");
		return 1;
	}

	Config cfg = {
		.seq_len = 10,
		.embed_dim = 32,
		.hidden_dim = 64,
	};
	HParams hp = {
		.n_negs = 8,
		.temp = 0.5,
		.beta1 = 0.9,
		.beta2 = 0.999,
		.eps = 1e-8,
	};

	long fbytes = file_size(CORPUS);
	if (fbytes <= 0) {
		fprintf(stderr, "equiv_test: cannot size %s\n", CORPUS);
		arena_destroy(arena);
		return 1;
	}

	int* tmp_tokens = (int*)arena_alloc(arena, (size_t)fbytes * sizeof(int));
	load_data(CORPUS, &cfg, tmp_tokens);
	free_vocab();

	Fixture f = fixture_alloc(&cfg, arena);
	if (fixture_build(&f, &cfg, 42)) {
		arena_destroy(arena);
		return 1;
	}

	int failed = 0;
	failed |= stage_f(&f, &cfg, &hp);
	failed |= stage_b(&f, &cfg, &hp);
	failed |= stage_t(&f, &cfg, &hp);

	free_vocab();
	arena_destroy(arena);

	fprintf(stderr, "equiv_test: %s\n", failed ? "FAIL" : "OK");
	return failed ? 1 : 0;
}
