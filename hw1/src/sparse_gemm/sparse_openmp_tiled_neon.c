#include "sparse_gemm.h"
#include <arm_neon.h>
#include <omp.h>

int gemm_sparse_openmp_tiled_neon(const float *a, const sparse_weights *w, float *c, size_t m) {
    
    #pragma omp parallel for
    // 1° FOR: Scorre le righe di A a pacchetti 'i_tile' di 4 righe alla volta (0, 4, 8...)
    for (size_t i_tile = 0; i_tile < m; i_tile += 4) {
        
        // i_end: limite superiore del tile corrente (gestisce il caso in cui m non sia divisibile per 4)
        size_t i_end = (i_tile + 4 < m) ? (i_tile + 4) : m;

        // 2° FOR: Scorre i gruppi 'g' di 4 colonne adiacenti di output
        for (size_t g = 0; g < w->n / 4; ++g) {
            
            // v_acc[4]: array di 4 registri NEON (uno per ciascuna riga del tile, ognuno contiene 4 colonne)
            float32x4_t v_acc[4];
            
            // 3° FOR: Scorre le righe 'i' nel tile per inizializzare a 0.0 tutti e 4 gli accumulatori vettoriali
            for (size_t i = i_tile; i < i_end; ++i) {
                v_acc[i - i_tile] = vdupq_n_f32(0.0f);
            }

            // 4° FOR: Scorre i blocchi 4x4 non nulli 'p' appartenenti al gruppo 'g'
            for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {
                
                // k0: indice globale della prima colonna di A / prima riga di W per il blocco 'p'
                size_t k0 = 4 * (size_t)w->block_row_idx[p];
                
                // 5° FOR: Scorre le 4 righe locali 'r' (0..3) all'interno del blocco di pesi 'p'
                for (size_t r = 0; r < 4; ++r) {
                    
                    // v_w: carica una sola volta i 4 pesi della riga 'r' del blocco 'p' in un registro NEON
                    float32x4_t v_w = vld1q_f32(&w->block_values[16 * p + 4 * r]);
                    
                    // 6° FOR: Scorre le righe 'i' del tile attivo per riutilizzare v_w su tutte e 4 le righe di A
                    for (size_t i = i_tile; i < i_end; ++i) {
                        
                        float av = a[i * w->k + k0 + r];
                        float32x4_t v_av = vdupq_n_f32(av);
                        v_acc[i - i_tile] = vfmaq_f32(v_acc[i - i_tile], v_w, v_av);
                    }
                }
            }

            // 7° FOR: Scorre le righe 'i' del tile per scrivere i rispettivi vettori NEON nella matrice C in RAM
            for (size_t i = i_tile; i < i_end; ++i) {
                vst1q_f32(&c[i * w->n + 4 * g], v_acc[i - i_tile]);
            }
        }
    }
    return SPARSE_OK;
}