// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_PMAT_H
#define ATLAS_PMAT_H

#include "arena.h"
#include <stdint.h>

typedef struct {
	uint64_t* m;
	uint64_t* s;
	size_t rows, cols, nwords;
} PMat;

PMat pmat_create(Arena* arena, size_t rows, size_t cols);
PMat pmat_get_row(PMat* pmat, size_t row);
void pack_row(int64_t* in_row, uint64_t* m_row, uint64_t* s_row, size_t ncols);
void unpack_row(uint64_t* m_row, uint64_t* s_row, int64_t* out_row, size_t ncols);
void pack_mat(int64_t* in, PMat* out);
void unpack_mat(PMat* in, int64_t* out);

void slice_mat(PMat* in, size_t r_idx[3], size_t c_idx[3], PMat* out);
int64_t max_value(PMat* in);

#endif
