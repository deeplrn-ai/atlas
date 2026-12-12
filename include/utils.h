// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_UTILS_H
#define ATLAS_UTILS_H

static inline size_t arr_product(size_t* arr, size_t n) {
	size_t out = 1;
	for (size_t i = 0; i < n; ++i) { out *= arr[i]; }
	return out;
}

#endif
