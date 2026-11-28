#include "sparse_gemm.h"
#include <arm_neon.h>
#include <omp.h>

int gemm_sparse_openmp_tiled_neon(const float *a, const sparse_weights *w, float *c, size_t m) {
    
    #pragma omp parallel for
    for (size_t i_tile = 0; i_tile < m; i_tile += 4) {
        
        size_t i_end = (i_tile + 4 < m) ? (i_tile + 4) : m;

        for (size_t g = 0; g < w->n / 4; ++g) {
            
            // v_acc[4]: array di 4 registri NEON (uno per ciascuna riga del tile, ognuno contiene 4 colonne)
            float32x4_t v_acc[4];
            
            for (size_t i = i_tile; i < i_end; ++i) {
                v_acc[i - i_tile] = vdupq_n_f32(0.0f);
            }

            for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {
                
                size_t k0 = 4 * (size_t)w->block_row_idx[p];
                
                for (size_t r = 0; r < 4; ++r) {
                    
                    float32x4_t v_w = vld1q_f32(&w->block_values[16 * p + 4 * r]);
                    
                    for (size_t i = i_tile; i < i_end; ++i) {
                        
                        float av = a[i * w->k + k0 + r];
                        float32x4_t v_av = vdupq_n_f32(av);
                        v_acc[i - i_tile] = vfmaq_f32(v_acc[i - i_tile], v_w, v_av);
                    }
                }
            }

            for (size_t i = i_tile; i < i_end; ++i) {
                vst1q_f32(&c[i * w->n + 4 * g], v_acc[i - i_tile]);
            }
        }
    }
    return SPARSE_OK;
}