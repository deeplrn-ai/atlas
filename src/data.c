// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "data.h"
#include "rng.h"
#include "token.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

size_t load_data(char* path, Config* cfg, int* tokens) {
	FILE* fptr = fopen(path, "r");

	if (fptr == NULL) {
		printf("Failed to open %s\n", path);
		return 0;
	}

	fseek(fptr, 0L, SEEK_END);
	long size = ftell(fptr);
	rewind(fptr);
	
	char* input = malloc(size + 1);
	fread(input, 1, size, fptr);
	input[size] = '\0';
	fclose(fptr);

	encode(cfg, input, tokens);
	free(input); input = NULL;
	return (size_t)size;
}

void build_cdf(int* tokens, size_t len, double* cdf) {
	size_t counts[g_vocab_size];
	memset(counts, 0, g_vocab_size * sizeof(size_t));
	for (size_t i = 0; i < len; ++i) {
		counts[tokens[i]]++;
	}

	cdf[0] = pow(counts[0], 0.75);
	for (size_t i = 1; i < g_vocab_size; ++i) {
		cdf[i] = cdf[i-1] + pow(counts[i], 0.75);
	}

	for (size_t i = 0; i < g_vocab_size; ++i) {
		cdf[i] /= cdf[g_vocab_size - 1];
	}
}

int sample_token(const double* cdf, size_t vocab, double u) {
	size_t beg = 0, end = vocab;
	while (beg < end) {
		size_t mid = (beg + end) / 2;
		if (cdf[mid] <= u) beg = mid + 1;
		else end = mid;
	}
	return (int)beg;
}

void sample_negs(const double* cdf, size_t vocab, int pos_id, int* out, size_t n_negs) {
	size_t n = 0;
	while (n < n_negs) {
		double u = rng_uniform();
		int id = sample_token(cdf, vocab, u);
		if (id != pos_id) {
			out[n] = id;
			n++;
		}
	}
}
