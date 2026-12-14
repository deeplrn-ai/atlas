// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "conv2d.h"
#include "gemm.h"
#include <string.h>

void pad_2d(PMat* in, size_t pad, PMat* out) {
	memset(out->m, 0, out->rows * out->nwords * sizeof(uint64_t));
	memset(out->s, 0, out->rows * out->nwords * sizeof(uint64_t));
	for (size_t i = 0; i < in->rows; ++i) {
		uint64_t* imr = in->m + i * in->nwords;
		uint64_t* isr = in->s + i * in->nwords;
		uint64_t* dmr = out->m + (i + pad) * out->nwords;
		uint64_t* dsr = out->s + (i + pad) * out->nwords;
		for (size_t j = 0; j < in->cols; ++j) {
			size_t src_w = j / 64;
			size_t src_o = j % 64;
			size_t dst_w = (j + pad) / 64;
			size_t dst_o = (j + pad) % 64;
			dmr[dst_w] |= ((imr[src_w] >> src_o) & 1ULL) << dst_o;
			dsr[dst_w] |= ((isr[src_w] >> src_o) & 1ULL) << dst_o;
		}
	}
}

void conv2d_sc(PMat* input, PMat* padded, PMat* kernel, CNNConfig* cfg, int64_t* output, PMat* slc) {
	pad_2d(input, cfg->pad, padded);

	for (size_t i = 0; i < cfg->D_out; ++i) {
		for (size_t j = 0; j < cfg->D_out; ++j) {
			size_t r_idx[3] = { i * cfg->stride, i * cfg->stride + cfg->dil * (cfg->K - 1) + 1, cfg->dil };
			size_t c_idx[3] = { j * cfg->stride, j * cfg->stride + cfg->dil * (cfg->K - 1) + 1, cfg->dil };
			slice_mat(padded, r_idx, c_idx, slc);
			output[i * cfg->D_out + j] += tmul(slc, kernel);
		}
	}
}

PTensor conv2d(PTensor* input, PTensor* kernel, int64_t* bias, CNNConfig* cfg, Arena* arena) {
	int64_t* output = 
		(int64_t*)arena_alloc(arena, cfg->C_out * cfg->D_out * cfg->D_out * sizeof(int64_t));
	memset(output, 0, cfg->C_out * cfg->D_out * cfg->D_out * sizeof(int64_t));

	PMat padded = pmat_create(arena, input->rows + 2 * cfg->pad, input->cols + 2 * cfg->pad);
	PMat slc = pmat_create(arena, cfg->K, cfg->K);
	for (size_t i = 0; i < cfg->C_out; ++i) {
		int64_t* out_i = output + (i * cfg->D_out * cfg->D_out);
		for (size_t j = 0; j < cfg->C_in; ++j) {
			PMat ker_ij = pt_get_mat(kernel, i * cfg->C_in + j);
			PMat inp_j = pt_get_mat(input, j);
			conv2d_sc(&inp_j, &padded, &ker_ij, cfg, out_i, &slc);
		}
	}

	for (size_t i = 0; i < cfg->C_out; ++i) {
		int64_t* out_i = output + (i * cfg->D_out * cfg->D_out);
		for (size_t j = 0; j < cfg->D_out * cfg->D_out; ++j) {
			out_i[j] += bias[i];
		}
	}
	
	size_t out_shape[] = {cfg->C_out, cfg->D_out, cfg->D_out};
	PTensor out = pt_create(arena, out_shape, 3);
	ternarize(output, cfg->C_out * cfg->D_out * cfg->D_out);
	pack_tensor(output, &out);

	return out;
}

void maxpool2d_sc(PMat* input, PMat* padded, CNNConfig* cfg, int64_t* output, PMat* slc) {
	pad_2d(input, cfg->p_pad, padded);

	for (size_t i = 0; i < cfg->P_out; ++i) {
		for (size_t j = 0; j < cfg->P_out; ++j) {
			size_t r_idx[3] = {i * cfg->stride, i * cfg->stride + cfg->pool_i, 1};
			size_t c_idx[3] = {j * cfg->stride, j * cfg->stride + cfg->pool_j, 1};
			slice_mat(padded, r_idx, c_idx, slc);
			output[i * cfg->P_out + j] = max_value(slc);
		}
	}
}

PTensor maxpool2d(PTensor* input, CNNConfig* cfg, Arena* arena) {
	int64_t* output = 
		(int64_t*)arena_alloc(arena, cfg->C_out * cfg->P_out * cfg->P_out * sizeof(int64_t));
	memset(output, 0, cfg->C_out * cfg->P_out * cfg->P_out * sizeof(int64_t));

	PMat padded = pmat_create(arena, input->rows + 2 * cfg->p_pad, input->cols + 2 * cfg->p_pad);
	PMat slc = pmat_create(arena, cfg->pool_i, cfg->pool_j);
	for (size_t c = 0; c < cfg->C_out; ++c) {
		PMat cmat = pt_get_mat(input, c);
		int64_t* out_c = output + (c * cfg->P_out * cfg->P_out);
		maxpool2d_sc(&cmat, &padded, cfg, out_c, &slc);
	}

	size_t out_shape[] = {cfg->C_out, cfg->P_out, cfg->P_out};
	PTensor out = pt_create(arena, out_shape, 3);
	pack_tensor(output, &out);

	return out;
}
