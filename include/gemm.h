// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_GEMM_H
#define ATLAS_GEMM_H

#include "pmat.h"
#include <stdint.h>

int64_t tdot_word(uint64_t ma, uint64_t mb, uint64_t sa, uint64_t sb);
void tgemm(PMat* pa, PMat* pb, int64_t* out);
void tgemm_acc(PMat* pa, PMat* pb, int64_t* out);
void tgemm_bias(PMat* pa, PMat* pb, int64_t* out, int64_t* bias);
int64_t tmul(PMat* pa, PMat* pb);
void ternarize(int64_t* in, size_t n);
void ternarize_and_pack(int64_t* in, PMat* out);
#endif
