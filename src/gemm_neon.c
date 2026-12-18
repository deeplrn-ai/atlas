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

static void tgemm_impl(PMat* pa, PMat* pb, int64_t* out, int mode, int64_t* bias) {
	for (size_t i = 0; i < pa->rows; ++i) {
		uint64_t* pa_m = pa->m + i * pa->nwords;
		uint64_t* pa_s = pa->s + i * pa->nwords;
		if (pa->nwords == 1) {
			for (size_t j = 0; j < pb->rows; ++j) {
				int64_t acc = 0;
				if (mode == 1) acc = out[i * pb->rows + j];
				else if (mode == 2) acc = bias[j];
				acc += tdot_word(pa_m[0], pb->m[j * pb->nwords],
							pa_s[0], pb->s[j * pb->nwords]);
				out[i * pb->rows + j] = acc;
			}
		} else {
			size_t j = 0;
			for (; j + 1 < pb->rows; j += 2) {
				int64_t acc1 = 0, acc2 = 0;
				if (mode == 1) {
					acc1 = out[i * pb->rows + j];
					acc2 = out[i * pb->rows + j + 1];
				}
				else if (mode == 2) acc1 = bias[j], acc2 = bias[j + 1];

				uint16x8_t cnzct1 = vdupq_n_u16(0);
				uint16x8_t cnzct2 = vdupq_n_u16(0);
				uint16x8_t osct1 = vdupq_n_u16(0);
				uint16x8_t osct2 = vdupq_n_u16(0);
				size_t k = 0;
				for (; k < pa->nwords - 1; k += 2) {
					size_t pb_id = j * pb->nwords + k;
					uint64x2_t m_a = vld1q_u64(&pa_m[k]);
					uint64x2_t m_b = vld1q_u64(&pb->m[pb_id]);
					uint64x2_t s_a = vld1q_u64(&pa_s[k]);
					uint64x2_t s_b = vld1q_u64(&pb->s[pb_id]);
					uint64x2_t mand = vandq_u64(m_a, m_b);
					cnzct1 = vpadalq_u8(cnzct1, vcntq_u8((uint8x16_t)mand));
					osct1 = 
						vpadalq_u8(osct1, vcntq_u8((uint8x16_t)vandq_u64(mand, veorq_u64(s_a, s_b))));

					pb_id = (j + 1) * pb->nwords + k;
					m_b = vld1q_u64(&pb->m[pb_id]);
					s_b = vld1q_u64(&pb->s[pb_id]);
					mand = vandq_u64(m_a, m_b);
					cnzct2 = vpadalq_u8(cnzct2, vcntq_u8((uint8x16_t)mand));
					osct2 = 
						vpadalq_u8(osct2, vcntq_u8((uint8x16_t)vandq_u64(mand, veorq_u64(s_a, s_b))));
				}
				acc1 += (int64_t)vaddlvq_u16(cnzct1) - 2 * (int64_t)vaddlvq_u16(osct1);
				acc2 += (int64_t)vaddlvq_u16(cnzct2) - 2 * (int64_t)vaddlvq_u16(osct2);
				if (k < pa->nwords) {
					acc1 += tdot_word(pa_m[k], pb->m[j * pb->nwords + k],
									pa_s[k], pb->s[j * pb->nwords + k]);
					acc2 += tdot_word(pa_m[k], pb->m[(j + 1) * pb->nwords + k],
									pa_s[k], pb->s[(j + 1) * pb->nwords + k]);
				}
				out[i * pb->rows + j] = acc1;
				out[i * pb->rows + j + 1] = acc2;
			}
			if (j < pb->rows) {
				int64_t acc = 0;
				if (mode == 1) acc = out[i * pb->rows + j];
				else if (mode == 2) acc = bias[j];

				uint16x8_t cnzct = vdupq_n_u16(0);
				uint16x8_t osct = vdupq_n_u16(0);
				size_t k = 0;
				for (; k < pa->nwords - 1; k += 2) {
					size_t pb_id = j * pb->nwords + k;
					uint64x2_t m_a = vld1q_u64(&pa_m[k]);
					uint64x2_t m_b = vld1q_u64(&pb->m[pb_id]);
					uint64x2_t s_a = vld1q_u64(&pa_s[k]);
					uint64x2_t s_b = vld1q_u64(&pb->s[pb_id]);
					uint64x2_t mand = vandq_u64(m_a, m_b);
					cnzct = vpadalq_u8(cnzct, vcntq_u8((uint8x16_t)mand));
					osct = 
						vpadalq_u8(osct, vcntq_u8((uint8x16_t)vandq_u64(mand, veorq_u64(s_a, s_b))));
				}
		 		if (k < pa->nwords) {
					acc += tdot_word(pa_m[k], pb->m[j * pb->nwords + k],
									pa_s[k], pb->s[j * pb->nwords + k]);
				}
				acc += (int64_t)vaddlvq_u16(cnzct) - 2 * (int64_t)vaddlvq_u16(osct);
				out[i * pb->rows + j] = acc;
			}
		}
	}
}

void tgemm(PMat* pa, PMat* pb, int64_t* out) {
	tgemm_impl(pa, pb, out, 0, NULL);
}

void tgemm_acc(PMat* pa, PMat* pb, int64_t* out) {
	tgemm_impl(pa, pb, out, 1, NULL);
}

void tgemm_bias(PMat* pa, PMat* pb, int64_t* out, int64_t* bias) {
	tgemm_impl(pa, pb, out, 2, bias);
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
