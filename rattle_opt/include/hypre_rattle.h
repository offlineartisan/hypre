/* C ABI header for libhypre_rattle.so (Rattle proved multi-vector CSR SpMM kernels).
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 */

#ifndef HYPRE_RATTLE_H
#define HYPRE_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void hypre_spmm_csr_f64_base(
    const uint32_t *row_map, size_t row_map_len,
    const uint32_t *cols, size_t cols_len,
    const double *vals, size_t vals_len,
    const double *x, size_t x_len,
    size_t nrows, size_t nv, size_t ix, size_t vx,
    double *y, size_t y_len, size_t iy, size_t vy);

void hypre_spmm_csr_f64_opt(
    const uint32_t *row_map, size_t row_map_len,
    const uint32_t *cols, size_t cols_len,
    const double *vals, size_t vals_len,
    const double *x, size_t x_len,
    size_t nrows, size_t nv, size_t ix, size_t vx,
    double *y, size_t y_len, size_t iy, size_t vy);

void hypre_spmm_csr_rownnz_f64_base(
    const uint32_t *row_map, size_t row_map_len,
    const uint32_t *rownnz, size_t rownnz_len,
    const uint32_t *cols, size_t cols_len,
    const double *vals, size_t vals_len,
    const double *x, size_t x_len,
    size_t nv, size_t ix, size_t vx,
    double *y, size_t y_len, size_t iy, size_t vy);

void hypre_spmm_csr_rownnz_f64_opt(
    const uint32_t *row_map, size_t row_map_len,
    const uint32_t *rownnz, size_t rownnz_len,
    const uint32_t *cols, size_t cols_len,
    const double *vals, size_t vals_len,
    const double *x, size_t x_len,
    size_t nv, size_t ix, size_t vx,
    double *y, size_t y_len, size_t iy, size_t vy);

#ifdef __cplusplus
}
#endif

#endif /* HYPRE_RATTLE_H */
