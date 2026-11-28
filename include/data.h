// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_DATA_H
#define ATLAS_DATA_H

#include "config.h"
#include <stddef.h>

size_t load_data(char* path, Config* cfg, int* tokens);
void build_cdf(int* tokens, size_t len, double* cdf);
int sample_token(const double* cdf, size_t vocab, double u);
void sample_negs(const double* cdf, size_t vocab, int pos_id, int* out, size_t n_negs);

#endif
