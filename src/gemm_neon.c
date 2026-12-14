// Copyright (c) 2026 Atharva Bhutani
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "gemm.h"
#include <arm_neon.h>

int64_t tdot_word(uint64_t ma, uint64_t mb, uint64_t sa, uint64_t sb) {
	uint64_t both = ma & mb;
	uint64_t diff = both & (sa ^ sb);
	return (int64_t)__builtin_popcountll(both) 
					- 2 * (int64_t)__builtin_popcountll(diff);
}

void tgemm(PMat* pa, PMat* pb, int64_t* out) {
	for (size_t i = 0; i < pa->rows; ++i) {
		for (size_t j = 0; j < pb->rows; ++j) {
			int64_t acc = 0;
			if (pa->nwords == 1) {
				acc = tdot_word(pa->m[i * pa->nwords], pb->m[j * pb->nwords],
							pa->s[i * pa->nwords], pb->s[j * pb->nwords]);
			} else {
				size_t k = 0;
				for (; k < pa->nwords - 1; k += 2) {
					size_t pa_id = i * pa->nwords + k;
					size_t pb_id = j * pb->nwords + k;
					uint64x2_t m_a = vld1q_u64(&pa->m[pa_id]);
					uint64x2_t m_b = vld1q_u64(&pb->m[pb_id]);
					uint64x2_t s_a = vld1q_u64(&pa->s[pa_id]);
					uint64x2_t s_b = vld1q_u64(&pb->s[pb_id]);
					uint64x2_t mand = vandq_u64(m_a, m_b);
					// cnzct: common non-zero count
					int64_t cnzct = vaddlvq_u8(vcntq_u8((uint8x16_t)mand));
					// osct: opposite-sign count
					int64_t osct = 
						vaddlvq_u8(vcntq_u8((uint8x16_t)vandq_u64(mand, veorq_u64(s_a, s_b))));
					acc += cnzct - 2 * osct;
				}
				if (k < pa->nwords) {
					acc += tdot_word(pa->m[i * pa->nwords + k], pb->m[j * pb->nwords + k],
									pa->s[i * pa->nwords + k], pb->s[j * pb->nwords + k]);
				}
			}
			out[i * pb->rows + j] = acc;
		}
	}
}

int64_t tmul(PMat* pa, PMat* pb) {
	int64_t out = 0;
	for (size_t i = 0; i < pa->rows; ++i) {
		size_t j = 0;
		for (; j < pa->nwords - 1; j += 2) {
			size_t pa_id = i * pa->nwords + j;
			size_t pb_id = i * pb->nwords + j;
			uint64x2_t m_a = vld1q_u64(&pa->m[pa_id]);
			uint64x2_t m_b = vld1q_u64(&pb->m[pb_id]);
			uint64x2_t s_a = vld1q_u64(&pa->s[pa_id]);
			uint64x2_t s_b = vld1q_u64(&pb->s[pb_id]);
			uint64x2_t mand = vandq_u64(m_a, m_b);
			// cnzct: common non-zero count
			int64_t cnzct = vaddlvq_u8(vcntq_u8((uint8x16_t)mand));
			// osct: opposite-sign count
			int64_t osct = 
				vaddlvq_u8(vcntq_u8((uint8x16_t)vandq_u64(mand, veorq_u64(s_a, s_b))));
			out += cnzct - 2 * osct;
		}
		if (j < pa->nwords) {
			out += tdot_word(pa->m[i * pa->nwords + j], 
						pb->m[i * pb->nwords + j], pa->s[i * pa->nwords + j], 
						pb->s[i * pb->nwords + j]);
		}
	}

	return out;
}

void ternarize(int64_t* in, size_t n) {
	for (size_t i = 0; i < n; ++i) {
		in[i] = in[i] > 0 ? 1 : (in[i] < 0 ? -1 : 0);
	}
}

void ternarize_and_pack(int64_t* in, PMat* out) {
	ternarize(in, out->rows * out->cols);
	pack_mat(in, out);
}
