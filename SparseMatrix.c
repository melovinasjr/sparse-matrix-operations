/*
 * SparseMatrix.c
 * Lab 4 – Sparse Matrix C backend with JNI interface.
 *
 * Triplet format (flat int array):
 *   [numRows, numCols, numTerms, row0, col0, val0, row1, col1, val1, ...]
 *   Index layout:  [0]=numRows  [1]=numCols  [2]=numTerms
 *                  [3+3i]=row_i  [4+3i]=col_i  [5+3i]=val_i
 *
 * All JNI functions receive/return jintArray for both dense (flat) and triplet forms.
 * Return NULL on failure; Java side checks for null.
 */

#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdio.h>

/* ── Platform-portable nanosecond timer ─────────────────────────────────── */
#ifdef _WIN32
  #include <windows.h>
  static long long nano_time(void) {
      LARGE_INTEGER freq, cnt;
      QueryPerformanceFrequency(&freq);
      QueryPerformanceCounter(&cnt);
      return (long long)(cnt.QuadPart * 1000000000LL / freq.QuadPart);
  }
#else
  #include <time.h>
  static long long nano_time(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
  }
#endif

/* ═══════════════════════ INTERNAL C IMPLEMENTATIONS ════════════════════════ */

/* ── Helper: build a jintArray from a C int array ────────────────────────── */
static jintArray make_jintArray(JNIEnv *env, const int *arr, int len) {
    jintArray result = (*env)->NewIntArray(env, len);
    if (result == NULL) return NULL;
    (*env)->SetIntArrayRegion(env, result, 0, len, (const jint *)arr);
    return result;
}

/* ── 1. Convert dense matrix to triplet ──────────────────────────────────── */
/*    flat[]: row-major n*n dense array                                        */
/*    Returns triplet or NULL.                                                 */
static int* c_convert_to_triplet(const int *flat, int rows, int cols, int *out_len) {
    /* Count non-zeros first */
    int nz = 0;
    for (int i = 0; i < rows * cols; i++) if (flat[i] != 0) nz++;

    int len = 3 + 3 * nz;
    int *t = (int*)malloc(len * sizeof(int));
    if (!t) return NULL;

    t[0] = rows; t[1] = cols; t[2] = nz;
    int idx = 3;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            if (flat[i * cols + j] != 0) {
                t[idx++] = i;
                t[idx++] = j;
                t[idx++] = flat[i * cols + j];
            }
    if (out_len) *out_len = len;
    return t;
}

/* ── 2. Transpose dense matrix O(n²) ────────────────────────────────────── */
static int* c_transpose_dense(const int *flat, int n, int *out_len) {
    int *b = (int*)malloc(n * n * sizeof(int));
    if (!b) return NULL;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            b[j * n + i] = flat[i * n + j];
    if (out_len) *out_len = n * n;
    return b;
}

/* ── 3. Simple sparse transpose O(cols * terms) ──────────────────────────── */
static int* c_transpose_sparse(const int *t, int *out_len) {
    int rows = t[0], cols = t[1], nz = t[2];
    int len = 3 + 3 * nz;
    int *b = (int*)malloc(len * sizeof(int));
    if (!b) return NULL;

    b[0] = cols; b[1] = rows; b[2] = nz;
    int cur = 1;
    for (int col = 0; col < cols; col++) {
        for (int k = 1; k <= nz; k++) {
            if (t[3 + (k-1)*3 + 1] == col) {   /* element in current column */
                b[3 + (cur-1)*3]     = t[3 + (k-1)*3 + 1]; /* row = old col */
                b[3 + (cur-1)*3 + 1] = t[3 + (k-1)*3];     /* col = old row */
                b[3 + (cur-1)*3 + 2] = t[3 + (k-1)*3 + 2]; /* value */
                cur++;
            }
        }
    }
    if (out_len) *out_len = len;
    return b;
}

/* ── 4. Fast transpose O(cols + terms) ──────────────────────────────────── */
static int* c_fast_transpose(const int *t, int *out_len) {
    int rows = t[0], cols = t[1], nz = t[2];
    int len = 3 + 3 * nz;
    int *b = (int*)malloc(len * sizeof(int));
    if (!b) return NULL;

    b[0] = cols; b[1] = rows; b[2] = nz;
    if (nz == 0) { if (out_len) *out_len = len; return b; }

    /* count elements per column of original = per row of transpose */
    int *row_terms   = (int*)calloc(cols, sizeof(int));
    int *starting_pos = (int*)malloc(cols * sizeof(int));
    if (!row_terms || !starting_pos) { free(b); free(row_terms); free(starting_pos); return NULL; }

    for (int k = 0; k < nz; k++)
        row_terms[t[3 + k*3 + 1]]++;

    starting_pos[0] = 0;
    for (int i = 1; i < cols; i++)
        starting_pos[i] = starting_pos[i-1] + row_terms[i-1];

    for (int k = 0; k < nz; k++) {
        int c = t[3 + k*3 + 1];
        int pos = starting_pos[c];
        b[3 + pos*3]     = t[3 + k*3 + 1];  /* row = old col */
        b[3 + pos*3 + 1] = t[3 + k*3];      /* col = old row */
        b[3 + pos*3 + 2] = t[3 + k*3 + 2];  /* value */
        starting_pos[c]++;
    }

    free(row_terms);
    free(starting_pos);
    if (out_len) *out_len = len;
    return b;
}

/* ── 5. Add/subtract two sparse matrices ─────────────────────────────────── */
static int* c_add_sparse(const int *t1, const int *t2, int sign, int *out_len) {
    int rows = t1[0], cols = t1[1];
    int nz1 = t1[2], nz2 = t2[2];
    /* worst-case output size */
    int max_nz = nz1 + nz2;
    int *b = (int*)malloc((3 + 3 * max_nz) * sizeof(int));
    if (!b) return NULL;

    int i = 0, j = 0, k = 0;
    while (i < nz1 && j < nz2) {
        int r1 = t1[3+i*3], c1 = t1[3+i*3+1], v1 = t1[3+i*3+2];
        int r2 = t2[3+j*3], c2 = t2[3+j*3+1], v2 = t2[3+j*3+2];

        int cmp = (r1 != r2) ? (r1 - r2) : (c1 - c2);
        if (cmp < 0) {
            b[3+k*3]=r1; b[3+k*3+1]=c1; b[3+k*3+2]=v1; k++; i++;
        } else if (cmp > 0) {
            b[3+k*3]=r2; b[3+k*3+1]=c2; b[3+k*3+2]=sign*v2; k++; j++;
        } else {
            int val = v1 + sign * v2;
            if (val != 0) { b[3+k*3]=r1; b[3+k*3+1]=c1; b[3+k*3+2]=val; k++; }
            i++; j++;
        }
    }
    while (i < nz1) {
        b[3+k*3]=t1[3+i*3]; b[3+k*3+1]=t1[3+i*3+1]; b[3+k*3+2]=t1[3+i*3+2];
        k++; i++;
    }
    while (j < nz2) {
        b[3+k*3]=t2[3+j*3]; b[3+k*3+1]=t2[3+j*3+1]; b[3+k*3+2]=sign*t2[3+j*3+2];
        k++; j++;
    }

    b[0] = rows; b[1] = cols; b[2] = k;
    if (out_len) *out_len = 3 + 3 * k;
    return b;
}

/* ── 6. Traditional dense matrix multiplication O(n³) ────────────────────── */
static int* c_multiply_dense(const int *a, const int *b_mat, int n, int *out_len) {
    int *d = (int*)calloc(n * n, sizeof(int));
    if (!d) return NULL;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            long long sum = 0;
            for (int k = 0; k < n; k++)
                sum += (long long)a[i*n+k] * b_mat[k*n+j];
            d[i*n+j] = (int)sum;
        }
    if (out_len) *out_len = n * n;
    return d;
}

/* ── 7. Sparse matrix multiplication ─────────────────────────────────────── */
/* t1: rows x cols_a,  t2: cols_a x cols_b  (square n×n assumed here)         */
static int* c_multiply_sparse(const int *t1, const int *t2, int *out_len) {
    int rowsA = t1[0], colsA = t1[1], nz1 = t1[2];
    int rowsB = t2[0], colsB = t2[1], nz2 = t2[2];
    if (colsA != rowsB) return NULL;   /* dimension mismatch */

    /* Transpose t2 for efficient column access */
    int t2T_len;
    int *t2T = c_fast_transpose(t2, &t2T_len);
    if (!t2T) return NULL;

    /* Use a dense accumulator row */
    int *row_acc = (int*)calloc(colsB, sizeof(int));
    if (!row_acc) { free(t2T); return NULL; }

    /* Find row boundaries in t1 */
    int *row_start_a = (int*)malloc((rowsA + 1) * sizeof(int));
    /* row_start_a[i] = index into element list of first element of row i */
    int *rs = row_start_a;
    int k = 0;
    for (int i = 0; i < rowsA; i++) {
        rs[i] = k;
        while (k < nz1 && t1[3+k*3] == i) k++;
    }
    rs[rowsA] = nz1;

    /* Find row boundaries in t2T (= columns of t2) */
    int *row_start_b = (int*)malloc((colsB + 1) * sizeof(int));
    k = 0;
    for (int j = 0; j < colsB; j++) {
        row_start_b[j] = k;
        while (k < nz2 && t2T[3+k*3] == j) k++;
    }
    row_start_b[colsB] = nz2;

    /* Allocate result – worst case rowsA*colsB entries */
    int max_nz = rowsA * colsB + 1;
    int *res = (int*)malloc((3 + 3 * max_nz) * sizeof(int));
    if (!res) { free(t2T); free(row_acc); free(row_start_a); free(row_start_b); return NULL; }

    int rnz = 0;
    for (int i = 0; i < rowsA; i++) {
        memset(row_acc, 0, colsB * sizeof(int));
        /* For each element in row i of A */
        for (int pa = rs[i]; pa < rs[i+1]; pa++) {
            int col_a = t1[3+pa*3+1];
            int val_a = t1[3+pa*3+2];
            /* Find matching elements in row col_a of B */
            for (int pb = row_start_b[col_a]; pb < row_start_b[col_a+1]; pb++) {
                int col_b = t2T[3+pb*3+1];  /* Note: t2T stores transposed, so row=j,col=k */
                int val_b = t2T[3+pb*3+2];
                row_acc[col_b] += val_a * val_b;
            }
        }
        /* Flush non-zeros into result */
        for (int j = 0; j < colsB; j++)
            if (row_acc[j] != 0) {
                if (rnz >= max_nz) break;   /* safety */
                res[3+rnz*3]   = i;
                res[3+rnz*3+1] = j;
                res[3+rnz*3+2] = row_acc[j];
                rnz++;
            }
    }
    res[0] = rowsA; res[1] = colsB; res[2] = rnz;

    free(t2T); free(row_acc); free(row_start_a); free(row_start_b);
    if (out_len) *out_len = 3 + 3 * rnz;
    return res;
}

/* ═══════════════════════════ JNI WRAPPERS ══════════════════════════════════ */

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_convertToTripletNative(JNIEnv *env, jobject obj,
        jintArray flatMatrix, jint rows, jint cols) {
    jint *flat = (*env)->GetIntArrayElements(env, flatMatrix, NULL);
    int len;
    int *t = c_convert_to_triplet((const int*)flat, rows, cols, &len);
    (*env)->ReleaseIntArrayElements(env, flatMatrix, flat, JNI_ABORT);
    if (!t) return NULL;
    jintArray res = make_jintArray(env, t, len);
    free(t);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_transposeDenseNative(JNIEnv *env, jobject obj,
        jintArray flatMatrix, jint n) {
    jint *flat = (*env)->GetIntArrayElements(env, flatMatrix, NULL);
    int len;
    int *b = c_transpose_dense((const int*)flat, n, &len);
    (*env)->ReleaseIntArrayElements(env, flatMatrix, flat, JNI_ABORT);
    if (!b) return NULL;
    jintArray res = make_jintArray(env, b, len);
    free(b);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_transposeSparseNative(JNIEnv *env, jobject obj,
        jintArray triplet) {
    jint *t = (*env)->GetIntArrayElements(env, triplet, NULL);
    int len;
    int *b = c_transpose_sparse((const int*)t, &len);
    (*env)->ReleaseIntArrayElements(env, triplet, t, JNI_ABORT);
    if (!b) return NULL;
    jintArray res = make_jintArray(env, b, len);
    free(b);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_fastTransposeNative(JNIEnv *env, jobject obj,
        jintArray triplet) {
    jint *t = (*env)->GetIntArrayElements(env, triplet, NULL);
    int len;
    int *b = c_fast_transpose((const int*)t, &len);
    (*env)->ReleaseIntArrayElements(env, triplet, t, JNI_ABORT);
    if (!b) return NULL;
    jintArray res = make_jintArray(env, b, len);
    free(b);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_addSparseNative(JNIEnv *env, jobject obj,
        jintArray t1arr, jintArray t2arr) {
    jint *t1 = (*env)->GetIntArrayElements(env, t1arr, NULL);
    jint *t2 = (*env)->GetIntArrayElements(env, t2arr, NULL);
    int len;
    int *b = c_add_sparse((const int*)t1, (const int*)t2, +1, &len);
    (*env)->ReleaseIntArrayElements(env, t1arr, t1, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, t2arr, t2, JNI_ABORT);
    if (!b) return NULL;
    jintArray res = make_jintArray(env, b, len);
    free(b);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_subtractSparseNative(JNIEnv *env, jobject obj,
        jintArray t1arr, jintArray t2arr) {
    jint *t1 = (*env)->GetIntArrayElements(env, t1arr, NULL);
    jint *t2 = (*env)->GetIntArrayElements(env, t2arr, NULL);
    int len;
    int *b = c_add_sparse((const int*)t1, (const int*)t2, -1, &len);
    (*env)->ReleaseIntArrayElements(env, t1arr, t1, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, t2arr, t2, JNI_ABORT);
    if (!b) return NULL;
    jintArray res = make_jintArray(env, b, len);
    free(b);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_multiplyDenseNative(JNIEnv *env, jobject obj,
        jintArray aArr, jintArray bArr, jint n) {
    jint *a  = (*env)->GetIntArrayElements(env, aArr, NULL);
    jint *bm = (*env)->GetIntArrayElements(env, bArr, NULL);
    int len;
    int *d = c_multiply_dense((const int*)a, (const int*)bm, n, &len);
    (*env)->ReleaseIntArrayElements(env, aArr, a,  JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, bArr, bm, JNI_ABORT);
    if (!d) return NULL;
    jintArray res = make_jintArray(env, d, len);
    free(d);
    return res;
}

JNIEXPORT jintArray JNICALL
Java_SparseMatrixApp_multiplySparseNative(JNIEnv *env, jobject obj,
        jintArray t1arr, jintArray t2arr) {
    jint *t1 = (*env)->GetIntArrayElements(env, t1arr, NULL);
    jint *t2 = (*env)->GetIntArrayElements(env, t2arr, NULL);
    int len;
    int *d = c_multiply_sparse((const int*)t1, (const int*)t2, &len);
    (*env)->ReleaseIntArrayElements(env, t1arr, t1, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, t2arr, t2, JNI_ABORT);
    if (!d) return NULL;
    jintArray res = make_jintArray(env, d, len);
    free(d);
    return res;
}

/* ── Benchmark: run all operations iters times, return averages ──────────── */
JNIEXPORT jlongArray JNICALL
Java_SparseMatrixApp_benchmarkNative(JNIEnv *env, jobject obj,
        jint n, jdouble density, jint iters) {

    /* Generate two random n×n matrices */
    srand((unsigned)time(NULL));
    int sz = n * n;
    int *A = (int*)calloc(sz, sizeof(int));
    int *B = (int*)calloc(sz, sizeof(int));
    if (!A || !B) { free(A); free(B); return NULL; }

    for (int i = 0; i < sz; i++) {
        A[i] = ((double)rand()/RAND_MAX < density) ? (rand()%10+1) : 0;
        B[i] = ((double)rand()/RAND_MAX < density) ? (rand()%10+1) : 0;
    }

    /* Convert to sparse */
    int lenA, lenB;
    int *tA = c_convert_to_triplet(A, n, n, &lenA);
    int *tB = c_convert_to_triplet(B, n, n, &lenB);

    long long sum[6] = {0,0,0,0,0,0};
    long long t0, t1;

    for (int it = 0; it < iters; it++) {
        /* 0: Dense transpose */
        t0 = nano_time();
        int *tmp = c_transpose_dense(A, n, NULL);
        t1 = nano_time();
        sum[0] += (t1 - t0);
        free(tmp);

        /* 1: Sparse fast transpose */
        t0 = nano_time();
        tmp = c_fast_transpose(tA, NULL);
        t1 = nano_time();
        sum[1] += (t1 - t0);
        free(tmp);

        /* 2: Dense add (simulate via loop) */
        t0 = nano_time();
        int *sumArr = (int*)malloc(sz * sizeof(int));
        for (int i = 0; i < sz; i++) sumArr[i] = A[i] + B[i];
        t1 = nano_time();
        sum[2] += (t1 - t0);
        free(sumArr);

        /* 3: Sparse add */
        t0 = nano_time();
        tmp = c_add_sparse(tA, tB, +1, NULL);
        t1 = nano_time();
        sum[3] += (t1 - t0);
        free(tmp);

        /* 4: Dense multiply – skip for n > 500 to avoid timeout */
        if (n <= 500) {
            t0 = nano_time();
            tmp = c_multiply_dense(A, B, n, NULL);
            t1 = nano_time();
            sum[4] += (t1 - t0);
            free(tmp);
        } else {
            sum[4] = -1;   /* signal "N/A" */
        }

        /* 5: Sparse multiply */
        t0 = nano_time();
        tmp = c_multiply_sparse(tA, tB, NULL);
        t1 = nano_time();
        sum[5] += (t1 - t0);
        free(tmp);
    }

    free(A); free(B); free(tA); free(tB);

    /* Compute averages */
    jlong out[6];
    for (int i = 0; i < 6; i++)
        out[i] = (sum[i] == -1) ? -1 : (jlong)(sum[i] / iters);

    jlongArray res = (*env)->NewLongArray(env, 6);
    if (!res) return NULL;
    (*env)->SetLongArrayRegion(env, res, 0, 6, out);
    return res;
}
