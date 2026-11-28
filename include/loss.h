// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#ifndef ATLAS_LOSS_H
#define ATLAS_LOSS_H

#include "pmat.h"
#include <stdint.h>

double loss_infonce(int64_t* preds, int64_t* E, int pos_id, int* neg_ids, int tokens, size_t embed_dim, size_t n_negs, double temp);

void grad_infonce(int64_t* preds, double* dpreds, int64_t* E, double* E, int pos_id, int* neg_ids, int tokens, size_t embed_dim, size_t n_negs, double temp);

#endif
