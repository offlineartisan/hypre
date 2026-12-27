/* Standalone oracle, parity & pinned CPU-0 benchmark harness for
 * hypre_CSRMatrixMatvecOutOfPlaceHost (num_vectors >= 5 multi-vector SpMM).
 *
 * SPDX-License-Identifier: (Apache-2.0 OR MIT)
 */

#include "_hypre_seq_mv.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef USE_RATTLE_FFI
#include "hypre_rattle.h"
#endif

/* Minimal stubs for symbols referenced by csr_matvec.c.o outside this path. */
hypre_Vector *hypre_SeqVectorCloneDeep(hypre_Vector *vector)
{
   hypre_Vector *v = (hypre_Vector *)malloc(sizeof(hypre_Vector));
   if (!v) return NULL;
   *v = *vector;
   size_t total = (size_t)vector->size * (size_t)vector->num_vectors;
   v->data = (HYPRE_Complex *)malloc(total * sizeof(HYPRE_Complex));
   if (!v->data) { free(v); return NULL; }
   memcpy(v->data, vector->data, total * sizeof(HYPRE_Complex));
   v->owns_data = 1;
   return v;
}

HYPRE_Int hypre_SeqVectorDestroy(hypre_Vector *vector)
{
   if (vector)
   {
      if (vector->owns_data) free(vector->data);
      free(vector);
   }
   return 0;
}

HYPRE_Int hypre_CSRMatrixGetLoadBalancedPartitionBegin(hypre_CSRMatrix *A)
{
   (void)A;
   return 0;
}

HYPRE_Int hypre_CSRMatrixGetLoadBalancedPartitionEnd(hypre_CSRMatrix *A)
{
   (void)A;
   return 0;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t xorshift64(void)
{
   uint64_t x = rng_state;
   x ^= x << 13;
   x ^= x >> 7;
   x ^= x << 17;
   rng_state = x;
   return x;
}

static double rand_double(void)
{
   return ((double)(int32_t)(xorshift64() & 0xFFFFU) - 32768.0) / 16384.0;
}

static uint64_t fnv1a_bytes(const void *data, size_t nbytes)
{
   const uint8_t *p = (const uint8_t *)data;
   uint64_t h = 14695981039346656037ULL;
   for (size_t i = 0; i < nbytes; i++)
   {
      h ^= p[i];
      h *= 1099511628211ULL;
   }
   return h;
}

static double now_sec(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
   double da = *(const double *)a;
   double db = *(const double *)b;
   return (da > db) - (da < db);
}

/* Build a deterministic CSR matrix with variable row lengths & optional rownnz sparsity. */
static hypre_CSRMatrix *make_csr(HYPRE_Int nrows, HYPRE_Int ncols, HYPRE_Int avg_nnz, int sparse_rows, uint64_t seed)
{
   rng_state = seed;
   hypre_CSRMatrix *A = (hypre_CSRMatrix *)calloc(1, sizeof(hypre_CSRMatrix));
   A->num_rows = nrows;
   A->num_cols = ncols;
   A->i = (HYPRE_Int *)calloc((size_t)(nrows + 1), sizeof(HYPRE_Int));
   A->rownnz = (HYPRE_Int *)malloc((size_t)nrows * sizeof(HYPRE_Int));

   HYPRE_Int nnz = 0;
   HYPRE_Int nrnnz = 0;
   for (HYPRE_Int r = 0; r < nrows; r++)
   {
      A->i[r] = nnz;
      HYPRE_Int len;
      if (sparse_rows && (r % 2 == 1))
      {
         len = 0;
      }
      else if (avg_nnz == 0)
      {
         len = 0;
      }
      else
      {
         len = (HYPRE_Int)(xorshift64() % (uint64_t)(2 * avg_nnz + 1));
         if (len > ncols) len = ncols;
      }
      nnz += len;
      if (len > 0) A->rownnz[nrnnz++] = r;
   }
   A->i[nrows] = nnz;
   A->num_nonzeros = nnz;
   A->num_rownnz = nrnnz;
   A->j = (HYPRE_Int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(HYPRE_Int));
   A->data = (HYPRE_Complex *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(HYPRE_Complex));

   for (HYPRE_Int p = 0; p < nnz; p++)
   {
      A->j[p] = (HYPRE_Int)(xorshift64() % (uint64_t)(ncols > 0 ? ncols : 1));
      A->data[p] = (HYPRE_Complex)rand_double();
   }
   return A;
}

static void free_csr(hypre_CSRMatrix *A)
{
   free(A->i);
   free(A->j);
   free(A->data);
   free(A->rownnz);
   free(A);
}

static hypre_Vector *make_vec(HYPRE_Int size, HYPRE_Int nvec, int row_major, uint64_t seed)
{
   rng_state = seed;
   hypre_Vector *v = (hypre_Vector *)calloc(1, sizeof(hypre_Vector));
   v->size = size;
   v->num_vectors = nvec;
   if (row_major)
   {
      v->vecstride = 1;
      v->idxstride = nvec;
      v->multivec_storage_method = 1;
   }
   else
   {
      v->vecstride = size;
      v->idxstride = 1;
      v->multivec_storage_method = 0;
   }
   size_t total = (size_t)size * (size_t)nvec;
   v->data = (HYPRE_Complex *)malloc((total > 0 ? total : 1) * sizeof(HYPRE_Complex));
   for (size_t k = 0; k < total; k++)
   {
      v->data[k] = (HYPRE_Complex)rand_double();
   }
   v->owns_data = 1;
   return v;
}

static void free_vec(hypre_Vector *v)
{
   free(v->data);
   free(v);
}

/* Independent exact-order scalar reference (identical to original default: loop order). */
static void ref_matvec(HYPRE_Complex alpha, const hypre_CSRMatrix *A, const hypre_Vector *x,
                       HYPRE_Complex beta, const hypre_Vector *b, hypre_Vector *y, HYPRE_Int offset)
{
   HYPRE_Int nrows = A->num_rows - offset;
   HYPRE_Int nv = x->num_vectors;
   const HYPRE_Int *Ai = A->i + offset;
   const HYPRE_Complex *bd = b->data + offset;
   HYPRE_Complex *yd = y->data + offset;
   if (alpha == 0.0)
   {
      for (HYPRE_Int i = 0; i < nrows * nv; i++) yd[i] = beta * bd[i];
      return;
   }
   HYPRE_Complex temp = beta / alpha;
   for (HYPRE_Int i = 0; i < nrows * nv; i++)
   {
      if (temp == 0.0) yd[i] = 0.0;
      else if (temp == 1.0) yd[i] = bd[i];
      else if (temp == -1.0) yd[i] = -bd[i];
      else yd[i] = temp * bd[i];
   }
   if (A->num_rownnz < 0.7 * nrows)
   {
      for (HYPRE_Int i = 0; i < A->num_rownnz; i++)
      {
         HYPRE_Int m = A->rownnz[i];
         for (HYPRE_Int j = 0; j < nv; j++)
         {
            HYPRE_Complex s = 0.0;
            for (HYPRE_Int jj = Ai[m]; jj < Ai[m + 1]; jj++)
               s += A->data[jj] * x->data[j * x->vecstride + A->j[jj] * x->idxstride];
            yd[j * y->vecstride + m * y->idxstride] += s;
         }
      }
   }
   else
   {
      for (HYPRE_Int i = 0; i < nrows; i++)
      {
         for (HYPRE_Int j = 0; j < nv; j++)
         {
            HYPRE_Complex s = 0.0;
            for (HYPRE_Int jj = Ai[i]; jj < Ai[i + 1]; jj++)
               s += A->data[jj] * x->data[j * x->vecstride + A->j[jj] * x->idxstride];
            yd[j * y->vecstride + i * y->idxstride] += s;
         }
      }
   }
   if (alpha != 1.0)
   {
      for (HYPRE_Int i = 0; i < nrows * nv; i++) yd[i] *= alpha;
   }
}

static int verify_all(void)
{
   const HYPRE_Int nvecs[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 23, 32};
   const size_t nnvecs = sizeof(nvecs) / sizeof(nvecs[0]);
   const HYPRE_Complex alphas[] = {0.0, 1.0, -1.0, 1.25};
   const HYPRE_Complex betas[] = {0.0, 1.0, -1.0, -0.5};
   uint64_t combined_hash = 14695981039346656037ULL;
   int fails = 0;
   int checks = 0;

   for (int sparse = 0; sparse <= 1; sparse++)
   {
      for (int row_major = 0; row_major <= 1; row_major++)
      {
         HYPRE_Int nrows = 37;
         HYPRE_Int ncols = 29;
         hypre_CSRMatrix *A = make_csr(nrows, ncols, 7, sparse, 0x1234ULL + (uint64_t)sparse * 99 + (uint64_t)row_major);
         for (size_t ni = 0; ni < nnvecs; ni++)
         {
            HYPRE_Int nv = nvecs[ni];
            hypre_Vector *x = make_vec(ncols, nv, row_major, 0xabc0ULL + (uint64_t)nv);
            hypre_Vector *b = make_vec(nrows, nv, row_major, 0xdef0ULL + (uint64_t)nv);
            hypre_Vector *y = make_vec(nrows, nv, row_major, 0x7770ULL + (uint64_t)nv);
            hypre_Vector *yr = make_vec(nrows, nv, row_major, 0x7770ULL + (uint64_t)nv);

            for (size_t ai = 0; ai < 4; ai++)
            {
               for (size_t bi = 0; bi < 4; bi++)
               {
                  HYPRE_Complex a = alphas[ai], bt = betas[bi];
                  memset(y->data, 0x55, (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex));
                  memset(yr->data, 0x55, (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex));
                  hypre_CSRMatrixMatvecOutOfPlace(a, A, x, bt, b, y, 0);
                  ref_matvec(a, A, x, bt, b, yr, 0);
                  size_t nb = (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex);
                  if (memcmp(y->data, yr->data, nb) != 0)
                  {
                     fprintf(stderr, "MISMATCH sparse=%d rm=%d nv=%d alpha=%g beta=%g\n",
                             sparse, row_major, (int)nv, (double)a, (double)bt);
                     fails++;
                  }
                  combined_hash ^= fnv1a_bytes(y->data, nb);
                  combined_hash *= 1099511628211ULL;
                  checks++;
               }
            }

            /* Test in-place (x == y) when square-ish? Just check separate b == y alias */
            memcpy(y->data, b->data, (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex));
            memcpy(yr->data, b->data, (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex));
            hypre_CSRMatrixMatvecOutOfPlace(1.5, A, x, -0.25, y, y, 0);
            ref_matvec(1.5, A, x, -0.25, yr, yr, 0);
            if (memcmp(y->data, yr->data, (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex)) != 0)
            {
               fprintf(stderr, "MISMATCH b==y sparse=%d rm=%d nv=%d\n", sparse, row_major, (int)nv);
               fails++;
            }
            checks++;

            /* Test offset > 0 on full-row matrix (rownnz not valid with offset in hypre) */
            if (!sparse)
            {
               HYPRE_Int off = 5;
               size_t nb = (size_t)nrows * (size_t)nv * sizeof(HYPRE_Complex);
               memcpy(y->data, b->data, nb);
               memcpy(yr->data, b->data, nb);
               hypre_CSRMatrixMatvecOutOfPlace(1.25, A, x, 0.5, b, y, off);
               ref_matvec(1.25, A, x, 0.5, b, yr, off);
               if (memcmp(y->data, yr->data, nb) != 0)
               {
                  fprintf(stderr, "MISMATCH offset=%d rm=%d nv=%d\n", (int)off, row_major, (int)nv);
                  fails++;
               }
               checks++;
            }

#ifdef USE_RATTLE_FFI
            if (nv >= 5 && sizeof(HYPRE_Complex) == sizeof(double))
            {
               /* Verify Rattle FFI parity for both full-row and rownnz paths (alpha=1, beta=1) */
               size_t total = (size_t)nrows * (size_t)nv;
               double *y_rbase = (double *)malloc(total * sizeof(double));
               double *y_ropt  = (double *)malloc(total * sizeof(double));
               uint32_t *rmap  = (uint32_t *)malloc((size_t)(nrows + 1) * sizeof(uint32_t));
               uint32_t *cols  = (uint32_t *)malloc((size_t)(A->num_nonzeros > 0 ? A->num_nonzeros : 1) * sizeof(uint32_t));
               uint32_t *rn    = (uint32_t *)malloc((size_t)(A->num_rownnz > 0 ? A->num_rownnz : 1) * sizeof(uint32_t));
               for (HYPRE_Int k = 0; k <= nrows; k++) rmap[k] = (uint32_t)A->i[k];
               for (HYPRE_Int k = 0; k < A->num_nonzeros; k++) cols[k] = (uint32_t)A->j[k];
               for (HYPRE_Int k = 0; k < A->num_rownnz; k++) rn[k] = (uint32_t)A->rownnz[k];

               memcpy(y_rbase, b->data, total * sizeof(double));
               memcpy(y_ropt,  b->data, total * sizeof(double));
               memcpy(y->data, b->data, total * sizeof(double));

               hypre_CSRMatrixMatvecOutOfPlace(1.0, A, x, 1.0, b, y, 0);
               if (sparse)
               {
                  hypre_spmm_csr_rownnz_f64_base(
                     rmap, (size_t)(nrows + 1), rn, (size_t)A->num_rownnz,
                     cols, (size_t)A->num_nonzeros, A->data, (size_t)A->num_nonzeros,
                     x->data, (size_t)ncols * (size_t)nv,
                     (size_t)nv, (size_t)x->idxstride, (size_t)x->vecstride,
                     y_rbase, total, (size_t)y->idxstride, (size_t)y->vecstride);
                  hypre_spmm_csr_rownnz_f64_opt(
                     rmap, (size_t)(nrows + 1), rn, (size_t)A->num_rownnz,
                     cols, (size_t)A->num_nonzeros, A->data, (size_t)A->num_nonzeros,
                     x->data, (size_t)ncols * (size_t)nv,
                     (size_t)nv, (size_t)x->idxstride, (size_t)x->vecstride,
                     y_ropt, total, (size_t)y->idxstride, (size_t)y->vecstride);
               }
               else
               {
                  hypre_spmm_csr_f64_base(
                     rmap, (size_t)(nrows + 1), cols, (size_t)A->num_nonzeros,
                     A->data, (size_t)A->num_nonzeros, x->data, (size_t)ncols * (size_t)nv,
                     (size_t)nrows, (size_t)nv, (size_t)x->idxstride, (size_t)x->vecstride,
                     y_rbase, total, (size_t)y->idxstride, (size_t)y->vecstride);
                  hypre_spmm_csr_f64_opt(
                     rmap, (size_t)(nrows + 1), cols, (size_t)A->num_nonzeros,
                     A->data, (size_t)A->num_nonzeros, x->data, (size_t)ncols * (size_t)nv,
                     (size_t)nrows, (size_t)nv, (size_t)x->idxstride, (size_t)x->vecstride,
                     y_ropt, total, (size_t)y->idxstride, (size_t)y->vecstride);
               }
               if (memcmp(y->data, y_rbase, total * sizeof(double)) != 0 ||
                   memcmp(y->data, y_ropt,  total * sizeof(double)) != 0)
               {
                  fprintf(stderr, "RATTLE FFI MISMATCH sparse=%d rm=%d nv=%d\n", sparse, row_major, (int)nv);
                  fails++;
               }
               checks++;
               free(y_rbase); free(y_ropt); free(rmap); free(cols); free(rn);
            }
#endif
            free_vec(x); free_vec(b); free_vec(y); free_vec(yr);
         }
         free_csr(A);
      }
   }

   /* Empty matrix (0 nonzeros) and zero-row matrix */
   {
      hypre_CSRMatrix *Ae = make_csr(16, 16, 0, 1, 0x999ULL);
      hypre_Vector *x = make_vec(16, 7, 1, 1);
      hypre_Vector *b = make_vec(16, 7, 1, 2);
      hypre_Vector *y = make_vec(16, 7, 1, 3);
      hypre_Vector *yr = make_vec(16, 7, 1, 3);
      hypre_CSRMatrixMatvecOutOfPlace(1.25, Ae, x, -0.5, b, y, 0);
      ref_matvec(1.25, Ae, x, -0.5, b, yr, 0);
      if (memcmp(y->data, yr->data, 16 * 7 * sizeof(HYPRE_Complex)) != 0) fails++;
      checks++;
      free_csr(Ae); free_vec(x); free_vec(b); free_vec(y); free_vec(yr);
   }

   printf("VERIFY checks=%d fails=%d hash=0x%016llx\n",
          checks, fails, (unsigned long long)combined_hash);
   return fails != 0;
}

static void bench_one(const char *label, HYPRE_Int nrows, HYPRE_Int avg_nnz,
                      HYPRE_Int nv, int row_major, int sparse, int rounds)
{
   hypre_CSRMatrix *A = make_csr(nrows, nrows, avg_nnz, sparse, 0xdeadbeefULL);
   hypre_Vector *x = make_vec(nrows, nv, row_major, 0x1111ULL);
   hypre_Vector *b = make_vec(nrows, nv, row_major, 0x2222ULL);
   hypre_Vector *y = make_vec(nrows, nv, row_major, 0x3333ULL);

   /* Warmup */
   for (int w = 0; w < 3; w++)
      hypre_CSRMatrixMatvecOutOfPlace(1.0, A, x, 1.0, b, y, 0);

   double *times = (double *)malloc((size_t)rounds * sizeof(double));
   for (int r = 0; r < rounds; r++)
   {
      double t0 = now_sec();
      hypre_CSRMatrixMatvecOutOfPlace(1.0, A, x, 1.0, b, y, 0);
      double t1 = now_sec();
      times[r] = (t1 - t0) * 1e3;
   }
   qsort(times, (size_t)rounds, sizeof(double), cmp_double);
   double med = times[rounds / 2];
   double sum = 0.0;
   for (int r = 0; r < rounds; r++) sum += times[r];
   printf("BENCH %-26s rows=%d nnz=%d nv=%2d rm=%d sp=%d med=%.4fms mean=%.4fms min=%.4fms\n",
          label, (int)nrows, (int)A->num_nonzeros, (int)nv, row_major, sparse,
          med, sum / rounds, times[0]);
   free(times);
   free_csr(A); free_vec(x); free_vec(b); free_vec(y);
}

int main(int argc, char **argv)
{
   if (verify_all() != 0) return 1;
   if (argc > 1 && strcmp(argv[1], "--verify-only") == 0) return 0;

   int rounds = 25;
   const char *tag = (argc > 1) ? argv[1] : "run";
   const HYPRE_Int nvs[] = {5, 6, 7, 8, 12, 16, 20, 32};
   for (size_t i = 0; i < sizeof(nvs) / sizeof(nvs[0]); i++)
   {
      bench_one(tag, 20000, 15, nvs[i], 1, 0, rounds);
   }
   for (size_t i = 0; i < sizeof(nvs) / sizeof(nvs[0]); i++)
   {
      bench_one(tag, 20000, 15, nvs[i], 0, 0, rounds);
   }
   /* Sparse rownnz path (< 0.7 * num_rows) */
   bench_one(tag, 20000, 15, 8, 1, 1, rounds);
   bench_one(tag, 20000, 15, 16, 1, 1, rounds);
   bench_one(tag, 20000, 15, 16, 0, 1, rounds);
   return 0;
}
