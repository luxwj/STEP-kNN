/*
File Name: kNNUtils.cuh
*/

#include "../parameters.h"
#include <cuda_runtime.h>

#ifndef kNNUtils_h
#define kNNUtils_h

#define SQR(x) ((x)*(x))

// shared memory bank conflicts
#define s_bias(n) (n+n/32)

/**
 * @brief swap a and b
 * 
 * @tparam T data type of a and b
 * @return void
 */
template<typename T>
__forceinline__ __device__ void swap(T &a, T &b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// calculate the number of elements in a cluster when averagely (randomly) dividing elements into cl_cnt clusters
// assuming the number of elements in each cluster is padded to a multiple of 16
__forceinline__ __host__ __device__ long long random_split_cluster_size_pad16(int ref_cnt, int cl_cnt, bool last_cl) {
    int element_cnt = (ref_cnt + cl_cnt - 1) / cl_cnt;    // (ref_cnt + cl_cnt - 1) / cl_cnt
    if (last_cl) element_cnt = ref_cnt - element_cnt * (cl_cnt - 1);
    long long size = (element_cnt + 15) / 16 * 16;
    return size;
}

// A macro helps compute the cluster's header and size when randomly splitting clusters
// Usage: Output is the cluster_header & cluster size; input the reference count, cluster count, and cluster index
#define random_split_cluster_pad16_helper(header, size, ref_cnt, cl_cnt, cl_idx) \
    do {    \
        long long regular_element_cnt = (ref_cnt + cl_cnt - 1) / cl_cnt;    \
        size = (regular_element_cnt + 15) / 16 * 16;        \
        header = size * cl_idx;     \
        if (cl_idx == cl_cnt - 1) {     \
            long long last_element_cnt = ref_cnt - regular_element_cnt * (cl_cnt - 1);    \
            size = (last_element_cnt + 15) / 16 * 16;        \
        }   \
    } while(0)


// compute sqrt(vec[idx * dim + 0]^2 + vec[idx * dim + 1]^2 + ...)
// xyzxyzxyz
template<typename T>
__forceinline__ __host__ __device__ FP_GPU norm_AOS_seq(T* vec, int idx, int dim) {
    FP_GPU res = 0;
    for (int d = 0; d < dim; ++d)
        res += SQR(vec[idx * dim + d]);
    return sqrt(res);
}

// compute sqrt(vec[0 * cnt + idx]^2 + vec[1 * cnt + idx]^2 + ...)
// xxxyyyzzz
template<typename T>
__forceinline__ __host__ __device__ FP_GPU norm_SOA_seq(T* vec, int idx, int cnt, int dim) {
    FP_GPU res = 0;
    for (int d = 0; d < dim; ++d)
        res += SQR(vec[d * cnt + idx]);
    return sqrt(res);
}

// calculate the angular distance bwtween vec1 and vec2
// vec1 is AOS (xyzxyzxyz), vec2 is AOS (xyzxyzxyz)
template<typename U, typename V>
__forceinline__ __host__ __device__ FP_GPU ang_dst_AOS_AOS_seq(U* vec1, FP_GPU vec1_norm, int idx1, 
    V* vec2, FP_GPU vec2_norm, int idx2, int dim) {
    FP_GPU ans = 0.0;
    for (int d = 0; d < dim; ++d)
        ans += (FP_GPU) vec1[idx1 * dim + d] * (FP_GPU) vec2[idx2 * dim + d];
    ans = min(ans/vec1_norm/vec2_norm, 1.0);
    ans = acos(ans);
    return ans;
}

// calculate the angular distance bwtween vec1 and vec2
// vec1 is AOS (xyzxyzxyz), vec2 is SOA (xxxyyyzzz)
template<typename U, typename V>
__forceinline__ __host__ __device__ FP_GPU ang_dst_AOS_SOA_seq(U* vec1, FP_GPU vec1_norm, int idx1, 
    V* vec2, FP_GPU vec2_norm, int idx2, int cnt2, int dim) {
    FP_GPU ans = 0.0;
    for (int d = 0; d < dim; ++d)
        ans += (FP_GPU) vec1[idx1 * dim + d] * (FP_GPU) vec2[d * cnt2 + idx2];
    ans = min(ans/vec1_norm/vec2_norm, 1.0);
    ans = acos(ans);
    return ans;
}

// thread 0 has the correct results
template<typename T>
__inline__ __device__ T warpReduceSum(T val, int mask) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(mask, val, offset);
    return val;
}

// thread 0 has the correct results
template<typename T>
__inline__ __device__ T warpReduceMin(T val, int mask) {
    for (int offset = 16; offset > 0; offset /= 2) {
        T tmp = __shfl_down_sync(mask, val, offset);
        if (tmp < val) val = tmp;
    }
    return val;
}

// use a warp to compute sqrt(vec[idx * dim + 0]^2 + vec[idx * dim + 1]^2 + ...)
// thread 0 has the correct result
template<typename T>
__forceinline__ __device__ FP_GPU norm_AOS_warp(T* vec, int idx, int dim, int warp_thid, int mask) {
    FP_GPU res = 0;
    int total_iter = (dim + 31) / 32;
    for (int i = 0; i < total_iter; ++i)
        if (i * 32 + warp_thid < dim)
            res += SQR(vec[idx * dim + i * 32 + warp_thid]);
    res = warpReduceSum(res, FULL_MASK);
    return sqrt(res);
}

// use a warp to compute sqrt(vec[0 * cnt + idx]^2 + vec[1 * cnt + idx]^2 + ...)
// thread 0 has the correct result
template<typename T>
__forceinline__ __device__ FP_GPU norm_SOA_warp(T* vec, int idx, int cnt, int dim, int warp_thid, int mask) {
    FP_GPU res = 0;
    int total_iter = (dim + 31) / 32;
    for (int i = 0; i < total_iter; ++i)
        if (i * 32 + warp_thid < dim)
            res += SQR(vec[idx + (i * 32 + warp_thid) * dim]);
    res = warpReduceSum(res, FULL_MASK);
    return sqrt(res);
}


#endif /* kNNUtils_h */