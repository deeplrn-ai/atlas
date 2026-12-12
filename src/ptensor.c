// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "ptensor.h"
#include "utils.h"
#include <string.h>

static size_t calc_nwords(size_t cols) { return (cols + 63) >> 6; }

PTensor pt_create(Arena* arena, size_t* shape, size_t ndim) {
	PTensor out;
	out.ndim = ndim;
	out.rows = shape[ndim - 2];
	out.cols = shape[ndim - 1];
	out.nwords = calc_nwords(out.cols);

	out.shape = (size_t*)arena_alloc(arena, ndim * sizeof(size_t));
	memcpy(out.shape, shape, (ndim-1) * sizeof(size_t));
	out.shape[ndim - 1] = out.nwords;

	out.size = arr_product(out.shape, out.ndim);
	out.m = (uint64_t*)arena_alloc(arena, out.size * sizeof(uint64_t));
	out.s = (uint64_t*)arena_alloc(arena, out.size * sizeof(uint64_t));

	return out;
}

PMat pt_get_mat(PTensor* pt, size_t idx) {
	PMat out;
	out.rows = pt->rows;
	out.cols = pt->cols;
	out.nwords = pt->nwords;

	out.m = pt->m + (idx * pt->rows * pt->nwords);
	out.s = pt->s + (idx * pt->rows * pt->nwords);

	return out;
}

void pack_tensor(int64_t* in, PTensor* out) {
	for (size_t i = 0; i < arr_product(out->shape, out->ndim-2); ++i) {
		PMat i_mat = pt_get_mat(out, i);
		pack_mat(in + i * out->rows * out->cols, &i_mat);
	}
}

void unpack_tensor(PTensor* in, int64_t* out) {
	for (size_t i = 0; i < arr_product(in->shape, in->ndim-2); ++i) {
		PMat i_mat = pt_get_mat(in, i);
		unpack_mat(&i_mat, out + i * in->rows * in->cols);
	}
}
