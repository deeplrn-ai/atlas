// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "conv2d.h"
#include <string.h>
#include <stdlib.h>

CNNGrads cgrads_alloc(CNNConfig* cfg, Arena* arena) {
	CNNGrads out;
	out.d_input = (double*)arena_alloc(arena, cfg->C_in * cfg->D * cfg->D * sizeof(double));
	memset(out.d_input, 0, cfg->C_in * cfg->D * cfg->D * sizeof(double));
	out.d_kernel = (double*)arena_alloc(arena, cfg->C_out * cfg->C_in * cfg->K * cfg->K * sizeof(double));
	memset(out.d_kernel, 0, cfg->C_out * cfg->C_in * cfg->K * cfg->K * sizeof(double));
	out.d_bias = (double*)arena_alloc(arena, cfg->C_out * sizeof(double));
	memset(out.d_bias, 0, cfg->C_out * sizeof(double));

	return out;
}

static void tern_ste(int64_t* z_row, double* mask_row, size_t n) {
	memset(mask_row, 0.0, n * sizeof(double));
	for (size_t i = 0; i < n; ++i) {
		if (llabs(z_row[i]) <= 1) mask_row[i] = 1;
	}
}

CNNGradCache cgcache_alloc(CNNConfig* cfg, Arena* arena) {
	CNNGradCache out;
	out.dz = (double*)arena_alloc(arena, cfg->C_out * cfg->D_out * cfg->D_out * sizeof(double));
	memset(out.dz, 0, cfg->C_out * cfg->D_out * cfg->D_out * sizeof(double));

	out.z = (int64_t*)arena_alloc(arena, cfg->C_out * cfg->D_out * cfg->D_out * sizeof(int64_t));
	out.inp = (int64_t*)arena_alloc(arena, cfg->D * cfg->D * sizeof(int64_t));
	out.ker = (int64_t*)arena_alloc(arena, cfg->K * cfg->K * sizeof(int64_t));

	return out;
}

void conv2d_bw(PTensor* input, PTensor* kernel, double* delta, PTensor* zt, CNNConfig* cfg, CNNGrads* grads, CNNGradCache* cache) {
	
	unpack_tensor(zt, cache->z);
	tern_ste(cache->z, cache->dz, cfg->C_out * cfg->D_out * cfg->D_out);
	for (size_t i = 0; i < cfg->C_out * cfg->D_out * cfg->D_out; ++i) {
		cache->dz[i] *= delta[i];
	}
		
	for (size_t co = 0; co < cfg->C_out; ++co) {
		double* c_dker = grads->d_kernel + co * (cfg->C_in * cfg->K * cfg->K);
		double* c_del = cache->dz + co * (cfg->D_out * cfg->D_out);

		for (size_t ci = 0; ci < cfg->C_in; ++ci) {
			double* d_ker = c_dker + ci * (cfg->K * cfg->K);
			double* d_inp = grads->d_input + ci * (cfg->D * cfg->D);

			PMat inp_mat = pt_get_mat(input, ci);
			unpack_mat(&inp_mat, cache->inp);

			PMat ker_mat = pt_get_mat(kernel, co * cfg->C_in + ci);
			unpack_mat(&ker_mat, cache->ker);

			for (size_t i = 0; i < cfg->D; ++i) {
				for (size_t j = 0; j < cfg->D; ++j) {

					ssize_t rc[3] = {i * cfg->stride, (i * cfg->stride) + cfg->dil * (cfg->K - 1) + 1, cfg->dil};
					ssize_t cc[3] = {j * cfg->stride, (j * cfg->stride) + cfg->dil * (cfg->K - 1) + 1, cfg->dil};

					for (size_t k = 0; k < cfg->K; ++k) {
						int64_t* i_slc = cache->inp + ((rc[0] + k*rc[2] - (ssize_t)cfg->pad) * cfg->D);
						double* di_slc = d_inp + ((rc[0] + k*rc[2] - (ssize_t)cfg->pad) * cfg->D);
						for (size_t l = 0; l < cfg->K; ++l) {
							di_slc[cc[0] + l*cc[2] - (ssize_t)cfg->pad] += 
									c_del[i * cfg->D_out + j] * cache->ker[k * cfg->K + l];
							d_ker[k * cfg->K + l] += 
									c_del[i * cfg->D_out + j] * i_slc[cc[0] + l*cc[2] - (ssize_t)cfg->pad];
						}
					}
				}
			}
		}
	}

	for (size_t i = 0; i < cfg->C_out; ++i) {
		for (size_t j = 0; j < cfg->D_out * cfg->D_out; ++j) {
			grads->d_bias[i] += cache->dz[i * cfg->D_out * cfg->D_out + j];
		}
	}
}
