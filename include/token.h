// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_TOKEN_H
#define ATLAS_TOKEN_H

#include "config.h"
#include <stddef.h>

#define TOKENIZER_MAX_VOCAB 256

extern char* g_vocab[TOKENIZER_MAX_VOCAB];
extern size_t g_vocab_size;

void encode(Config* cfg, char* input, int* tokens);
void free_vocab(void);

#endif
