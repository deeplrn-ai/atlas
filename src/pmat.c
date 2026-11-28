// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "pmat.h"
#include <stdlib.h>
#include <string.h>

static size_t calc_nwords(size_t cols) { return (cols + 63) >> 6; }

PMat pmat_create(Arena* arena, size_t rows, size_t cols) {
	PMat out;
	out.rows = rows;
	out.cols = cols;
	out.nwords = calc_nwords(cols);

	out.m = (uint64_t*)arena_alloc(arena, rows * out.nwords * sizeof(uint64_t));
	out.s = (uint64_t*)arena_alloc(arena, rows * out.nwords * sizeof(uint64_t));

	return out;
}

PMat pmat_get_row(PMat* pmat, size_t row) {
	PMat out;
	out.rows = 1;
	out.cols = pmat->cols;
	out.nwords = pmat->nwords;

	out.m = pmat->m + row * pmat->nwords;
	out.s = pmat->s + row * pmat->nwords;

	return out;
}

void pack_row(int64_t* in_row, uint64_t* m_row, uint64_t* s_row, size_t ncols) {
	size_t nwords = calc_nwords(ncols);
	memset(m_row, 0, nwords * sizeof(uint64_t));
	memset(s_row, 0, nwords * sizeof(uint64_t));
	for (size_t i = 0; i < ncols; ++i) {
		size_t id = i >> 6;
		m_row[id] |= (in_row[i] != 0) ? (1ULL << (i  & 63)) : 0;
		s_row[id] |= (in_row[i] < 0) ? (1ULL << (i & 63)) : 0;
	}
}

void unpack_row(uint64_t* m_row, uint64_t* s_row, int64_t* out_row, size_t ncols) {
	for (size_t i = 0; i < ncols; ++i) {
		size_t id = i >> 6;
		uint64_t mask = 1ULL << (i & 63);
		if (s_row[id] & mask) out_row[i] = -1;
		else if (m_row[id] & mask) out_row[i] = 1;
		else out_row[i] = 0;
	}
}

void pack_mat(int64_t* in, PMat* out) {
	for (size_t i = 0; i < out->rows; ++i) {
		size_t offset = i * out->nwords;
		pack_row(in + i * out->cols, out->m + offset, out->s + offset, out->cols);
	}
}

void unpack_mat(PMat* in, int64_t* out) {
	for (size_t i = 0; i < in->rows; ++i) {
		size_t offset = i * in->nwords;
		unpack_row(in->m + offset, in->s + offset, out + i * in->cols, in->cols);
	}
}
