// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_MODEL_H
#define ATLAS_MODEL_H

#include "pmat.h"
#include "config.h"
#include <stdint.h>

typedef struct {
	int64_t* E;
	PMat pE;
	PMat pW_he;
	PMat pW_hh;
	PMat pW_yh;
	int64_t* b_h;
	int64_t* b_y;
} RNN;

RNN model_alloc(Config* cfg, Arena* arena);
void copy_model(Config* cfg, RNN* dest, RNN* src);

#endif
