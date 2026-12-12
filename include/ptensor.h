// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_PTENSOR_H
#define ATLAS_PTENSOR_H

#include "arena.h"
#include "pmat.h"
#include <stdint.h>

typedef struct {
	size_t ndim;
	size_t* shape;
	size_t rows, cols, nwords, size;
	uint64_t* m;
	uint64_t* s;
} PTensor;

PTensor pt_create(Arena* arena, size_t* shape, size_t ndim);
PMat pt_get_mat(PTensor* pt, size_t idx);
void pack_tensor(int64_t* in, PTensor* out);
void unpack_tensor(PTensor* in, int64_t* out);
#endif
