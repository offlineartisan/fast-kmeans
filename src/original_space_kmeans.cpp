/* Authors: Greg Hamerly and Jonathan Drake
 * Feedback: hamerly@cs.baylor.edu
 * See: http://cs.baylor.edu/~hamerly/software/kmeans.php
 * Copyright 2014
 */

#include "original_space_kmeans.h"
#include "general_functions.h"
#include <cmath>
#include <cassert>
#include <cstddef>
#include <numeric>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {

inline double squaredDistance(double const *a, double const *b, int d) {
    int i = 0;
#if defined(__AVX2__)
    if (d >= 16) {
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m256d acc2 = _mm256_setzero_pd();
        __m256d acc3 = _mm256_setzero_pd();
        for (; i + 16 <= d; i += 16) {
            __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
            __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
            __m256d d2 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8));
            __m256d d3 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12));
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
            acc1 = _mm256_fmadd_pd(d1, d1, acc1);
            acc2 = _mm256_fmadd_pd(d2, d2, acc2);
            acc3 = _mm256_fmadd_pd(d3, d3, acc3);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(d2, d2));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(d3, d3));
#endif
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        for (; i + 4 <= d; i += 4) {
            __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
#endif
        }
        __m128d lo = _mm256_castpd256_pd128(acc0);
        __m128d hi = _mm256_extractf128_pd(acc0, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
        double sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
        for (; i < d; ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }
    if (d >= 4) {
        __m256d acc0 = _mm256_setzero_pd();
        for (; i + 4 <= d; i += 4) {
            __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(d0, d0, acc0);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
#endif
        }
        __m128d lo = _mm256_castpd256_pd128(acc0);
        __m128d hi = _mm256_extractf128_pd(acc0, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
        double sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
        for (; i < d; ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }
#elif defined(__SSE2__)
    if (d >= 8) {
        __m128d acc0 = _mm_setzero_pd();
        __m128d acc1 = _mm_setzero_pd();
        __m128d acc2 = _mm_setzero_pd();
        __m128d acc3 = _mm_setzero_pd();
        for (; i + 8 <= d; i += 8) {
            __m128d d0 = _mm_sub_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i));
            __m128d d1 = _mm_sub_pd(_mm_loadu_pd(a + i + 2), _mm_loadu_pd(b + i + 2));
            __m128d d2 = _mm_sub_pd(_mm_loadu_pd(a + i + 4), _mm_loadu_pd(b + i + 4));
            __m128d d3 = _mm_sub_pd(_mm_loadu_pd(a + i + 6), _mm_loadu_pd(b + i + 6));
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(d0, d0));
            acc1 = _mm_add_pd(acc1, _mm_mul_pd(d1, d1));
            acc2 = _mm_add_pd(acc2, _mm_mul_pd(d2, d2));
            acc3 = _mm_add_pd(acc3, _mm_mul_pd(d3, d3));
        }
        acc0 = _mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3));
        for (; i + 2 <= d; i += 2) {
            __m128d d0 = _mm_sub_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i));
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(d0, d0));
        }
        double sum = _mm_cvtsd_f64(_mm_add_sd(acc0, _mm_unpackhi_pd(acc0, acc0)));
        for (; i < d; ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }
#else
    if (d >= 4) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; i + 4 <= d; i += 4) {
            double d0 = a[i] - b[i];
            double d1 = a[i + 1] - b[i + 1];
            double d2 = a[i + 2] - b[i + 2];
            double d3 = a[i + 3] - b[i + 3];
            s0 += d0 * d0;
            s1 += d1 * d1;
            s2 += d2 * d2;
            s3 += d3 * d3;
        }
        double sum = (s0 + s1) + (s2 + s3);
        for (; i < d; ++i) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }
#endif
    double sum = 0.0;
    for (; i < d; ++i) {
        double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline double dotProduct(double const *a, double const *b, int d) {
    int i = 0;
#if defined(__AVX2__)
    if (d >= 16) {
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m256d acc2 = _mm256_setzero_pd();
        __m256d acc3 = _mm256_setzero_pd();
        for (; i + 16 <= d; i += 16) {
            __m256d a0 = _mm256_loadu_pd(a + i);
            __m256d a1 = _mm256_loadu_pd(a + i + 4);
            __m256d a2 = _mm256_loadu_pd(a + i + 8);
            __m256d a3 = _mm256_loadu_pd(a + i + 12);
            __m256d b0 = _mm256_loadu_pd(b + i);
            __m256d b1 = _mm256_loadu_pd(b + i + 4);
            __m256d b2 = _mm256_loadu_pd(b + i + 8);
            __m256d b3 = _mm256_loadu_pd(b + i + 12);
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(a0, b0, acc0);
            acc1 = _mm256_fmadd_pd(a1, b1, acc1);
            acc2 = _mm256_fmadd_pd(a2, b2, acc2);
            acc3 = _mm256_fmadd_pd(a3, b3, acc3);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(a0, b0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(a1, b1));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(a2, b2));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(a3, b3));
#endif
        }
        acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        for (; i + 4 <= d; i += 4) {
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
#endif
        }
        __m128d lo = _mm256_castpd256_pd128(acc0);
        __m128d hi = _mm256_extractf128_pd(acc0, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
        double sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
        for (; i < d; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }
    if (d >= 4) {
        __m256d acc0 = _mm256_setzero_pd();
        for (; i + 4 <= d; i += 4) {
#if defined(__FMA__)
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
#else
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
#endif
        }
        __m128d lo = _mm256_castpd256_pd128(acc0);
        __m128d hi = _mm256_extractf128_pd(acc0, 1);
        __m128d sum2 = _mm_add_pd(lo, hi);
        double sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
        for (; i < d; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }
#elif defined(__SSE2__)
    if (d >= 8) {
        __m128d acc0 = _mm_setzero_pd();
        __m128d acc1 = _mm_setzero_pd();
        __m128d acc2 = _mm_setzero_pd();
        __m128d acc3 = _mm_setzero_pd();
        for (; i + 8 <= d; i += 8) {
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
            acc1 = _mm_add_pd(acc1, _mm_mul_pd(_mm_loadu_pd(a + i + 2), _mm_loadu_pd(b + i + 2)));
            acc2 = _mm_add_pd(acc2, _mm_mul_pd(_mm_loadu_pd(a + i + 4), _mm_loadu_pd(b + i + 4)));
            acc3 = _mm_add_pd(acc3, _mm_mul_pd(_mm_loadu_pd(a + i + 6), _mm_loadu_pd(b + i + 6)));
        }
        acc0 = _mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3));
        for (; i + 2 <= d; i += 2) {
            acc0 = _mm_add_pd(acc0, _mm_mul_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        }
        double sum = _mm_cvtsd_f64(_mm_add_sd(acc0, _mm_unpackhi_pd(acc0, acc0)));
        for (; i < d; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }
#else
    if (d >= 4) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; i + 4 <= d; i += 4) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        double sum = (s0 + s1) + (s2 + s3);
        for (; i < d; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }
#endif
    double sum = 0.0;
    for (; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

} // namespace

OriginalSpaceKmeans::OriginalSpaceKmeans() : centers(NULL), sumNewCenters(NULL) { }

void OriginalSpaceKmeans::free() {
    for (int t = 0; t < numThreads; ++t) {
        delete sumNewCenters[t];
    }
    Kmeans::free();
    delete centers;
    delete [] sumNewCenters;
    centers = NULL;
    sumNewCenters = NULL;
}

/* This method moves the newCenters to their new locations, based on the
 * sufficient statistics in sumNewCenters. It also computes the centerMovement
 * and the center that moved the furthest.
 *
 * Parameters: none
 *
 * Return value: index of the furthest-moving centers
 */
int OriginalSpaceKmeans::move_centers() {
    int furthestMovingCenter = 0;
    for (int j = 0; j < k; ++j) {
        centerMovement[j] = 0.0;
        int totalClusterSize = 0;
        for (int t = 0; t < numThreads; ++t) {
            totalClusterSize += clusterSize[t][j];
        }
        if (totalClusterSize > 0) {
            for (int dim = 0; dim < d; ++dim) {
                double z = 0.0;
                for (int t = 0; t < numThreads; ++t) {
                    z += (*sumNewCenters[t])(j,dim);
                }
                z /= totalClusterSize;
                centerMovement[j] += (z - (*centers)(j, dim)) * (z - (*centers)(j, dim));
                (*centers)(j, dim) = z;
            }
        }
        centerMovement[j] = sqrt(centerMovement[j]);

        if (centerMovement[furthestMovingCenter] < centerMovement[j]) {
            furthestMovingCenter = j;
        }
    }

    #ifdef COUNT_DISTANCES
    numDistances += k;
    #endif

    return furthestMovingCenter;
}

void OriginalSpaceKmeans::initialize(Dataset const *aX, unsigned short aK, unsigned short *initialAssignment, int aNumThreads) {
    Kmeans::initialize(aX, aK, initialAssignment, aNumThreads);

    centers = new Dataset(k, d);
    sumNewCenters = new Dataset *[numThreads];
    centers->fill(0.0);

    for (int t = 0; t < numThreads; ++t) {
        sumNewCenters[t] = new Dataset(k, d, false);
        sumNewCenters[t]->fill(0.0);
        for (int i = start(t); i < end(t); ++i) {
            addVectors(sumNewCenters[t]->data + assignment[i] * d, x->data + i * d, d);
        }
    }

    // put the centers at their initial locations, based on clusterSize and
    // sumNewCenters
    move_centers();
}

void OriginalSpaceKmeans::changeAssignment(int xIndex, int closestCluster, int threadId) {
    unsigned short oldAssignment = assignment[xIndex];
    Kmeans::changeAssignment(xIndex, closestCluster, threadId);
    double *xp = x->data + xIndex * d;
    subVectors(sumNewCenters[threadId]->data +  oldAssignment * d, xp, d);
    addVectors(sumNewCenters[threadId]->data + closestCluster * d, xp, d);
}

double OriginalSpaceKmeans::pointPointInnerProduct(int x1, int x2) const {
    return dotProduct(x->data + static_cast<size_t>(x1) * d,
                      x->data + static_cast<size_t>(x2) * d, d);
}

double OriginalSpaceKmeans::pointCenterInnerProduct(int xndx, unsigned short cndx) const {
    return dotProduct(x->data + static_cast<size_t>(xndx) * d,
                      centers->data + static_cast<size_t>(cndx) * d, d);
}

double OriginalSpaceKmeans::centerCenterInnerProduct(unsigned short c1, unsigned short c2) const {
    return dotProduct(centers->data + static_cast<size_t>(c1) * d,
                      centers->data + static_cast<size_t>(c2) * d, d);
}

double OriginalSpaceKmeans::pointCenterDist2(int x1, unsigned short cndx) const {
    #ifdef COUNT_DISTANCES
    ++numDistances;
    #endif
    return squaredDistance(x->data + static_cast<size_t>(x1) * d,
                           centers->data + static_cast<size_t>(cndx) * d, d);
}

double OriginalSpaceKmeans::centerCenterDist2(unsigned short c1, unsigned short c2) const {
    #ifdef COUNT_DISTANCES
    ++numDistances;
    #endif
    return squaredDistance(centers->data + static_cast<size_t>(c1) * d,
                           centers->data + static_cast<size_t>(c2) * d, d);
}

