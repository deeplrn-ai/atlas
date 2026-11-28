// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "token.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

char* g_vocab[TOKENIZER_MAX_VOCAB];
size_t g_vocab_size = 0;

void free_vocab(void) {
	for (size_t i = 0; i < g_vocab_size; ++i) {
		free(g_vocab[i]); g_vocab[i] = NULL;
	}
	g_vocab_size = 0;
}

static int lookup_or_add(char ch) {
	for (size_t i = 0; i < g_vocab_size; ++i) {
		if (g_vocab[i][0] == ch) return i;
	}
	int idx = g_vocab_size;
	g_vocab[g_vocab_size] = malloc(2);
	g_vocab[g_vocab_size][0] = ch;
	g_vocab[g_vocab_size][1] = '\0';
	g_vocab_size++;
	return idx;
}

static void tokenize(char* input, int* tokens, int (*map_input)(char)) {
	size_t len = strlen(input);
	for (size_t i = 0; i < len; ++i) {
		tokens[i] = map_input(input[i]);
	}
}

void encode(Config* cfg, char* input, int* tokens) {
	tokenize(input, tokens, lookup_or_add);
	cfg->vocab_size = g_vocab_size;
}
