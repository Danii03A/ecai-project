#include <stdio.h>
#include "sparse_gemm.h"

int gemm_sparse_tiled(const float *a, const sparse_weights *w, float *c,
                      size_t m)
{
    if (!a || !w || !c)
        return SPARSE_ERROR;

    // Process exactly four input rows per tile
    for (size_t i = 0; i + 4 <= m; i += 4) {
        for (size_t g = 0; g < w->n / 4; ++g) {

            // Four output columns x four input rows
            float acc[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f}
            };

            // Iterate over retained sparse blocks
            for (size_t p = w->block_col_ptr[g]; p < w->block_col_ptr[g + 1]; ++p) {

                size_t k0 = 4 * (size_t)w->block_row_idx[p];

                // Load weights once and reuse for all four input rows
                for (size_t r = 0; r < 4; ++r) {

                    float av[4];
                    av[0] = a[i * w->k + k0 + r];
                    av[1] = a[(i + 1) * w->k + k0 + r];
                    av[2] = a[(i + 2) * w->k + k0 + r];
                    av[3] = a[(i + 3) * w->k + k0 + r];

                    for (size_t col = 0; col < 4; ++col) {

                        float weight = w->block_values[16 * p + 4 * r + col];

                        acc[col][0] += av[0] * weight;
                        acc[col][1] += av[1] * weight;
                        acc[col][2] += av[2] * weight;
                        acc[col][3] += av[3] * weight;
                    }
                }
            }

            // Store results for all four input rows
            for (size_t ii = 0; ii < 4; ++ii) {
                for (size_t col = 0; col < 4; ++col) {
                    c[(i + ii) * w->n + 4 * g + col] = acc[col][ii];
                }
            }
        }
    }

    return SPARSE_OK;
}