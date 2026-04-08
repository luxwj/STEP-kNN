/*
File Name: bitonicUtils.cuh
*/

#ifndef bitonicUtils_h
#define bitonicUtils_h

#include "../parameters.h"
#include "kNNUtils.cuh"
#include <cuda_runtime.h>
#include <stdio.h>

// comb_vec must consist of two vectors: the left part followed by a right part
// The length of left and right parts should be padded to size Len with dummy elements
// The two parts must be either monotonic or bitonic, which should be specified in template
// The first step is modified according to IsBitonic
// Len is evaluated at compile time
template<typename T, int Len, bool IsBitonic>
__device__ void bitonicsort_shared_warp_le32(T* comb_vec) {
    int laneId = threadIdx.x & (32 - 1);
    int curId = laneId + laneId / Len * Len, otherId = 0;
    // if the combined vectors are monotinic, reverse the first comparison stage
    if (IsBitonic)
        otherId = curId + Len;
    else
        otherId = curId ^ (2 * Len - 1);

    if (comb_vec[curId] > comb_vec[otherId])
        swap(comb_vec[curId], comb_vec[otherId]);

    for (int stride = Len / 2; stride > 0; stride /= 2) {
        // all threads are active. E.g., when stride = 8, thread 8-15 will compare elements 16-23 with elements 24-31
        int curId = laneId + laneId / stride * stride;
        if (comb_vec[curId] > comb_vec[curId + stride])
            swap(comb_vec[curId], comb_vec[curId + stride]);
    }
}

template <typename T>
__device__ void bitonic_sort_64(T *dst) {
    bitonicsort_shared_warp_le32<T, 1, false>(dst);
    bitonicsort_shared_warp_le32<T, 2, false>(dst);
    bitonicsort_shared_warp_le32<T, 4, false>(dst);
    bitonicsort_shared_warp_le32<T, 8, false>(dst);
    bitonicsort_shared_warp_le32<T, 16, false>(dst);
    bitonicsort_shared_warp_le32<T, 32, false>(dst);
}


template <typename T>
__device__ void bitonic_rebuild(T *arr, int N) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[0] with arr[N-1], arr[1] with arr[N-2], ...
#pragma unroll
    for (int iter = 0; iter < N / 2 / 32; ++iter) {     // divided by 64 because threads iterates over the first half
        int curId = laneId + iter * 32;
        if (curId < N / 2) {
            int otherId = N - 1 - curId;        // no need to use xor
            if (arr[curId] > arr[otherId])
                swap(arr[curId], arr[otherId]);
        }
    }

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)
#pragma unroll
    for (int cur_len = N / 2; cur_len > 64; cur_len /= 2) {                 // one layer in each iter
        for (int iter_out = 0; iter_out < N / cur_len; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in < cur_len / 2 / 32; ++iter_in) {      // process 32 comparisons in each iter, stride = cur_len / 2
                int curId = iter_out * cur_len + iter_in * 32 + laneId;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId])
                    swap(arr[curId], arr[otherId]);
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)
    for (int iter = 0; iter < N / 64; ++iter)
        bitonicsort_shared_warp_le32<T, 32, true>(arr + iter * 64);
}

/*
Bitonic sort with one value array
*/

// comb_key must consist of two vectors: the left part followed by a right part
// The length of left and right parts should be padded to size Len with dummy elements
// The two parts must be either monotonic or bitonic, which should be specified in template
// The first step is modified according to IsBitonic
// Len is evaluated at compile time
template<typename T, typename U, int Len, bool IsBitonic>
__device__ void bitonicsort_shared_warp_le32(T* comb_key, U* comb_val) {
    int laneId = threadIdx.x & (32 - 1);
    int curId = laneId + laneId / Len * Len, otherId = 0;
    // if the combined vectors are monotonic, reverse the first comparison stage
    if (IsBitonic)
        otherId = curId + Len;
    else
        otherId = curId ^ (2 * Len - 1);

    if (comb_key[curId] > comb_key[otherId]) {
        swap(comb_key[curId], comb_key[otherId]);
        swap(comb_val[curId], comb_val[otherId]);
    }

    for (int stride = Len / 2; stride > 0; stride /= 2) {
        // all threads are active. E.g., when stride = 8, thread 8-15 will compare elements 16-23 with elements 24-31
        int curId = laneId + laneId / stride * stride;
        __syncwarp(FULL_MASK);      // results are incorrect without this
        if (comb_key[curId] > comb_key[curId + stride]) {
            swap(comb_key[curId], comb_key[curId + stride]);
            swap(comb_val[curId], comb_val[curId + stride]);
        }
    }
}

template <typename T, typename U>
__device__ void bitonic_sort_64(T *key, U* val) {
    bitonicsort_shared_warp_le32<T, U, 1, false>(key, val);
    bitonicsort_shared_warp_le32<T, U, 2, false>(key, val);
    bitonicsort_shared_warp_le32<T, U, 4, false>(key, val);
    bitonicsort_shared_warp_le32<T, U, 8, false>(key, val);
    bitonicsort_shared_warp_le32<T, U, 16, false>(key, val);
    bitonicsort_shared_warp_le32<T, U, 32, false>(key, val);
}

// The elements are copied to registers and written back after computation
// comb_key must consist of two vectors: the left part followed by a right part
// The length of left and right parts should be padded to size Len with dummy elements
// The two parts must be either monotonic or bitonic, which should be specified in template
// The first step is modified according to IsBitonic
// Len is evaluated at compile time
template<typename T, typename U, int Len, bool IsBitonic>
__device__ void bitonicsort_shared_warp_le32_reg(T* comb_key, U* comb_val) {
    int laneId = threadIdx.x & (32 - 1);
    int curId = laneId + laneId / Len * Len, otherId = 0;
    // if the combined vectors are monotonic, reverse the first comparison stage
    if (IsBitonic)
        otherId = curId + Len;                          // each thread has lane_id and lane_id + Len
    else
        otherId = curId ^ (2 * Len - 1);                // each thread has lane_id and its opposite

    T reg_key[2] = {comb_key[curId], comb_key[otherId]};
    U reg_val[2] = {comb_val[curId], comb_val[otherId]};

    if (reg_key[0] > reg_key[1]) {
        swap(reg_key[0], reg_key[1]);
        swap(reg_val[0], reg_val[1]);
    }

    for (int stride = Len / 2; stride > 0; stride /= 2) {
        int otherLaneId = laneId ^ stride;
        T otherKey0 = __shfl_xor_sync(FULL_MASK, reg_key[0], stride);
        T otherKey1 = __shfl_xor_sync(FULL_MASK, reg_key[1], stride);
        U otherVal0 = __shfl_xor_sync(FULL_MASK, reg_val[0], stride);
        U otherVal1 = __shfl_xor_sync(FULL_MASK, reg_val[1], stride);

        if ((reg_key[0] < otherKey0) ^ (laneId < otherLaneId)) {
            reg_key[0] = otherKey0;
            reg_val[0] = otherVal0;
        }

        if (IsBitonic) {    // similar pattern
            if ((reg_key[1] < otherKey1) ^ (laneId < otherLaneId)) {
                reg_key[1] = otherKey1;
                reg_val[1] = otherVal1;
            }
        } else {            // opposite pattern
            if ((reg_key[1] > otherKey1) ^ (laneId < otherLaneId)) {
                reg_key[1] = otherKey1;
                reg_val[1] = otherVal1;
            }
        }
    }

    comb_key[curId] = reg_key[0]; comb_key[otherId] = reg_key[1]; 
    comb_val[curId] = reg_val[0]; comb_val[otherId] = reg_val[1];
}


template <typename T, typename U>
__device__ void bitonic_sort_64_reg(T *key, U* val) {
    bitonicsort_shared_warp_le32_reg<T, U, 1, false>(key, val);
    bitonicsort_shared_warp_le32_reg<T, U, 2, false>(key, val);
    bitonicsort_shared_warp_le32_reg<T, U, 4, false>(key, val);
    bitonicsort_shared_warp_le32_reg<T, U, 8, false>(key, val);
    bitonicsort_shared_warp_le32_reg<T, U, 16, false>(key, val);
    bitonicsort_shared_warp_le32_reg<T, U, 32, false>(key, val);
}


// merge the two parts of arr with a size of N (twice of each part), 
// the two parts must be monotonic,
// if trashHigher is true, the function will not sort the higher (latter) half of arr
template <typename T, typename U, bool trashHigher>
__device__ void bitonic_rebuild(T* __restrict__ arr, U* __restrict__ val, const int N) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[0] with arr[N-1], arr[1] with arr[N-2], ...
    for (int iter = 0; iter < N / 2 / 32; ++iter) {     // divided by 64 because threads iterates over the first half
        int curId = laneId + iter * 32;
        if (curId < N / 2) {
            int otherId = N - 1 - curId;        // no need to use xor
            if (arr[curId] > arr[otherId]) {
                if (trashHigher) {
                    arr[curId] = arr[otherId];
                    val[curId] = val[otherId];
                } else {
                    swap(arr[curId], arr[otherId]);
                    swap(val[curId], val[otherId]);
                }
            }
        }
    }

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)

    for (int cur_len = N / 2; cur_len > 64; cur_len /= 2) {                 // one layer in each iter
        int total_iter_out = trashHigher ? N / cur_len / 2 : N / cur_len;   // if trashHigher, we don't need to loop over the latter half

        for (int iter_out = 0; iter_out < total_iter_out; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in < cur_len / 2 / 32; ++iter_in) {      // process 32 comparisons in each iter, stride = cur_len / 2
                int curId = iter_out * cur_len + iter_in * 32 + laneId;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId]) {
                    swap(arr[curId], arr[otherId]);
                    swap(val[curId], val[otherId]);
                }
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)

    int total_iter = trashHigher ? N/64/2 : N/64;   // if trashHigher, we don't need to loop over the latter half   

    for (int iter = 0; iter < total_iter; ++iter) {
        bitonicsort_shared_warp_le32_reg<T, U, 32, true>(arr + iter * 64, val + iter * 64);
    }
}

// merge the two parts of arr with a size of N (twice of each part), 
// the two parts must be monotonic,
// if trashHigher is true, the function will not sort the higher (latter) half of arr
template <typename T, typename U, bool trashHigher, int block_size>
__device__ void block_bitonic_rebuild(T* __restrict__ arr, U* __restrict__ val, const int N) {
    const int warp_id = threadIdx.x / 32;
    const int tid = threadIdx.x;

    // first, compare arr[0] with arr[N-1], arr[1] with arr[N-2], ...
    for (int iter = 0; iter * block_size * 2 < N; ++iter) {     // use (block_size * 2) because threads iterates over the first half
        __syncthreads();
        int curId = tid + iter * block_size;
        if (curId < N / 2) {
            int otherId = N - 1 - curId;        // no need to use xor
            if (arr[curId] > arr[otherId]) {
                if (trashHigher) {
                    arr[curId] = arr[otherId];
                    val[curId] = val[otherId];
                } else {
                    swap(arr[curId], arr[otherId]);
                    swap(val[curId], val[otherId]);
                }
            }
        }
    }

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)
    for (int cur_len = N / 2; cur_len > 64; cur_len /= 2) {                 // one layer in each iter
        int total_iter_out = trashHigher ? N / cur_len / 2 : N / cur_len;   // if trashHigher, we don't need to loop over the latter half

        for (int iter_out = 0; iter_out < total_iter_out; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in * block_size * 2 < cur_len; ++iter_in) {      // process BLOCK_DIM comparisons in each iter
                __syncthreads();
                int curId = iter_out * cur_len + iter_in * block_size + tid;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId]) {
                    swap(arr[curId], arr[otherId]);
                    swap(val[curId], val[otherId]);
                }
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)
    // if trashHigher, we don't need to loop over the latter half
    
    const int bound = trashHigher ? N/2 : N, warp_cnt = STEP_BLOCK_DIM / 32;
    for (int iter = 0; iter * 64 * warp_cnt < bound; ++iter) {
        __syncthreads();
        int begin_idx = iter * 64 * warp_cnt + 64 * warp_id;
        bitonicsort_shared_warp_le32<T, U, 32, true>(arr + begin_idx, val + begin_idx);
    }
}

/*
Bitonic sort with two value arrays
*/

// comb_key must consist of two vectors: the left part followed by a right part
// The length of left and right parts should be padded to size Len with dummy elements
// The two parts must be either monotonic or bitonic, which should be specified in template
// The first step is modified according to IsBitonic
// Len is evaluated at compile time
template<typename T, typename U, typename V, int Len, bool IsBitonic>
__device__ void bitonicsort_shared_warp_le32(T* __restrict__ comb_key, U* __restrict__ comb_val1, V* __restrict__ comb_val2) {
    int laneId = threadIdx.x & (32 - 1);
    int curId = laneId + laneId / Len * Len, otherId = 0;
    // if the combined vectors are monotonic, reverse the first comparison stage
    if (IsBitonic)
        otherId = curId + Len;
    else
        otherId = curId ^ (2 * Len - 1);

    if (comb_key[curId] > comb_key[otherId]) {
        swap(comb_key[curId], comb_key[otherId]);
        swap(comb_val1[curId], comb_val1[otherId]);
        swap(comb_val2[curId], comb_val2[otherId]);
    }

    for (int stride = Len / 2; stride > 0; stride /= 2) {
        // all threads are active. E.g., when stride = 8, thread 8-15 will compare elements 16-23 with elements 24-31
        int curId = laneId + laneId / stride * stride;
        __syncwarp(FULL_MASK);      // results are incorrect without this
        if (comb_key[curId] > comb_key[curId + stride]) {
            swap(comb_key[curId], comb_key[curId + stride]);
            swap(comb_val1[curId], comb_val1[curId + stride]);
            swap(comb_val2[curId], comb_val2[curId + stride]);
        }
    }
}

template <typename T, typename U, typename V>
__device__ void bitonic_sort_64(T *key, U* val1, V* val2) {
    bitonicsort_shared_warp_le32<T, U, V, 1, false>(key, val1, val2);
    bitonicsort_shared_warp_le32<T, U, V, 2, false>(key, val1, val2);
    bitonicsort_shared_warp_le32<T, U, V, 4, false>(key, val1, val2);
    bitonicsort_shared_warp_le32<T, U, V, 8, false>(key, val1, val2);
    bitonicsort_shared_warp_le32<T, U, V, 16, false>(key, val1, val2);
    bitonicsort_shared_warp_le32<T, U, V, 32, false>(key, val1, val2);
}



// The elements are copied to registers and written back after computation
// comb_key must consist of two vectors: the left part followed by a right part
// The length of left and right parts should be padded to size Len with dummy elements
// The two parts must be either monotonic or bitonic, which should be specified in template
// The first step is modified according to IsBitonic
// Len is evaluated at compile time
template<typename T, typename U, typename V, int Len, bool IsBitonic>
__device__ void bitonicsort_shared_warp_le32_reg(T* comb_key, U* comb_val1, V* comb_val2) {
    int laneId = threadIdx.x & (32 - 1);
    int curId = laneId + laneId / Len * Len, otherId = 0;
    // if the combined vectors are monotonic, reverse the first comparison stage
    if (IsBitonic)
        otherId = curId + Len;                          // each thread has lane_id and lane_id + Len
    else
        otherId = curId ^ (2 * Len - 1);                // each thread has lane_id and its opposite

    T reg_key[2] = {comb_key[curId], comb_key[otherId]};
    U reg_val1[2] = {comb_val1[curId], comb_val1[otherId]};
    V reg_val2[2] = {comb_val2[curId], comb_val2[otherId]};

    if (reg_key[0] > reg_key[1]) {
        swap(reg_key[0], reg_key[1]);
        swap(reg_val1[0], reg_val1[1]);
        swap(reg_val2[0], reg_val2[1]);
    }

    for (int stride = Len / 2; stride > 0; stride /= 2) {
        int otherLaneId = laneId ^ stride;
        T otherKey0 = __shfl_xor_sync(FULL_MASK, reg_key[0], stride);
        T otherKey1 = __shfl_xor_sync(FULL_MASK, reg_key[1], stride);
        U otherVal1_0 = __shfl_xor_sync(FULL_MASK, reg_val1[0], stride);
        U otherVal1_1 = __shfl_xor_sync(FULL_MASK, reg_val1[1], stride);
        U otherVal2_0 = __shfl_xor_sync(FULL_MASK, reg_val2[0], stride);
        U otherVal2_1 = __shfl_xor_sync(FULL_MASK, reg_val2[1], stride);

        if ((reg_key[0] < otherKey0) ^ (laneId < otherLaneId)) {
            reg_key[0] = otherKey0;
            reg_val1[0] = otherVal1_0;
            reg_val2[0] = otherVal2_0;
        }

        if (IsBitonic) {    // similar pattern
            if ((reg_key[1] < otherKey1) ^ (laneId < otherLaneId)) {
                reg_key[1] = otherKey1;
                reg_val1[1] = otherVal1_1;
                reg_val2[1] = otherVal2_1;
            }
        } else {            // opposite pattern
            if ((reg_key[1] > otherKey1) ^ (laneId < otherLaneId)) {
                reg_key[1] = otherKey1;
                reg_val1[1] = otherVal1_1;
                reg_val2[1] = otherVal2_1;
            }
        }
    }

    comb_key[curId] = reg_key[0]; comb_key[otherId] = reg_key[1]; 
    comb_val1[curId] = reg_val1[0]; comb_val1[otherId] = reg_val1[1];
    comb_val2[curId] = reg_val2[0]; comb_val2[otherId] = reg_val2[1];
}


template <typename T, typename U, typename V>
__device__ void bitonic_sort_64_reg(T *key, U* val1, V* val2) {
    bitonicsort_shared_warp_le32_reg<T, U, V, 1, false>(key, val1, val2);
    bitonicsort_shared_warp_le32_reg<T, U, V, 2, false>(key, val1, val2);
    bitonicsort_shared_warp_le32_reg<T, U, V, 4, false>(key, val1, val2);
    bitonicsort_shared_warp_le32_reg<T, U, V, 8, false>(key, val1, val2);
    bitonicsort_shared_warp_le32_reg<T, U, V, 16, false>(key, val1, val2);
    bitonicsort_shared_warp_le32_reg<T, U, V, 32, false>(key, val1, val2);
}



// merge the two parts of arr with a size of N (twice of each part), 
// the two parts must be monotonic,
// if trashHigher is true, the function will not sort the higher (latter) half of arr
template <typename T, typename U, typename V, bool trashHigher>
__device__ void bitonic_rebuild(T* __restrict__ arr, U* __restrict__ val1, V* __restrict__ val2, int N) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[0] with arr[N-1], arr[1] with arr[N-2], ...
#pragma unroll
    for (int iter = 0; iter < N / 2 / 32; ++iter) {     // divided by 64 because threads iterates over the first half
        int curId = laneId + iter * 32;
        if (curId < N / 2) {
            int otherId = N - 1 - curId;        // no need to use xor
            if (arr[curId] > arr[otherId]) {
                if (trashHigher) {
                    arr[curId] = arr[otherId];
                    val1[curId] = val1[otherId];
                    val2[curId] = val2[otherId];
                } else {
                    swap(arr[curId], arr[otherId]);
                    swap(val1[curId], val1[otherId]);
                    swap(val2[curId], val2[otherId]);
                }
            }
        }
    }

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)
#pragma unroll
    for (int cur_len = N / 2; cur_len > 64; cur_len /= 2) {                 // one layer in each iter

        int total_iter_out = trashHigher ? N / cur_len / 2 : N / cur_len;   // if trashHigher, we don't need to loop over the latter half

        for (int iter_out = 0; iter_out < total_iter_out; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in < cur_len / 2 / 32; ++iter_in) {      // process 32 comparisons in each iter, stride = cur_len / 2
                int curId = iter_out * cur_len + iter_in * 32 + laneId;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId]) {
                    swap(arr[curId], arr[otherId]);
                    swap(val1[curId], val1[otherId]);
                    swap(val2[curId], val2[otherId]);
                }
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)

    int total_iter = trashHigher ? N/64/2 : N/64;   // if trashHigher, we don't need to loop over the latter half   

    for (int iter = 0; iter < total_iter; ++iter)
        bitonicsort_shared_warp_le32<T, U, V, 32, true>(
            arr + iter * 64, val1 + iter * 64, val2 + iter * 64);     // needcheck: true or false

}


// merge the two parts of arr, the first part has a size of N, the second part has a size of 64,
// the two parts must be monotonic, and N must be larger than 64
// the function will not sort the second part of arr
template <typename T, typename U>
__device__ void bitonic_rebuild_N_64(T* __restrict__ arr, U* __restrict__ val, int N) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[N-64] with arr[N+63], arr[N-63] with arr[N+62], ..., arr[N-1] with arr[N]
    int curId = N - 64 + laneId;
    int otherId = N + 63 - laneId;        // no need to use xor
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        if (arr[curId + iter * 32] > arr[otherId - iter * 32]) {
            arr[curId + iter * 32] = arr[otherId - iter * 32];      // unneccesary to swap
            val[curId + iter * 32] = val[otherId - iter * 32];
        }
    }
    __syncwarp(FULL_MASK);

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)
    #pragma unroll
    for (int cur_len = N; cur_len > 64; cur_len /= 2) {                 // one layer in each iter
        int total_iter_out = N / cur_len;   // we trash the second part of arr
        for (int iter_out = 0; iter_out < total_iter_out; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in < cur_len / 2 / 32; ++iter_in) {      // process 32 comparisons in each iter, stride = cur_len / 2
                int curId = iter_out * cur_len + iter_in * 32 + laneId;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId]) {
                    swap(arr[curId], arr[otherId]);
                    swap(val[curId], val[otherId]);
                }
                __syncwarp(FULL_MASK);
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)

    int total_iter = N / 64;   // we trash the second part of the arr
    for (int iter = 0; iter < total_iter; ++iter) {
        bitonicsort_shared_warp_le32_reg<T, U, 32, true>(arr + iter * 64, val + iter * 64);
    }
}


// The elements are copied to registers and copied back to the arrays after computation
// merge the two parts of arr, the first part has a size of N, the second part has a size of 64,
// the two parts must be monotonic, and N must be larger than 64
// the function will not sort the second part of arr
template <typename T, typename U, int N>
__device__ void bitonic_rebuild_N_64_reg(T* __restrict__ arr, U* __restrict__ val) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[N-64] with arr[N+63], arr[N-63] with arr[N+62], ..., arr[N-1] with arr[N]
    int curId = N - 64 + laneId;
    int otherId = N + 63 - laneId;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        if (arr[curId + iter * 32] > arr[otherId - iter * 32]) {
            arr[curId + iter * 32] = arr[otherId - iter * 32];      // unneccesary to swap
            val[curId + iter * 32] = val[otherId - iter * 32];
        }
    }
    __syncwarp(FULL_MASK);

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)

    // the stride of each iter is N / 2, N / 2 / 2, ... the last one is 64
    // so the stride in registers of each iter is  N / 64, ..., 2
    if (N > 64) {
        T arr_reg[N / 32];      // each lane stores N / 32 elements in registers, stride 32, e.g., lane 0 has arr[0, 32, 64, ...]
        U val_reg[N / 32];
        #pragma unroll
        for (int i = 0; i < N / 32; ++i) {
            arr_reg[i] = arr[32 * i + laneId];
            val_reg[i] = val[32 * i + laneId];
        }
        for (int stride = N / 64; stride > 1; stride /= 2) {       // if N = 512, lane 0 has arr[0, 32, 64, 96, 128, ...], compare arr[0] and arr[256]
            // sec 1: arr[0]-[8] ~ arr[7]-[15]
            // sec 1: arr[0]-[4] ~ arr[3]-[7], sec 2: arr[8]-[12] ~ arr[11]-[15]
            // sec 1: arr[0]-[2] ~ arr[1]-[3], sec 2: arr[4]-[6] ~ arr[5]-[7], sec 3: ..., sec 4: ...
            for (int section = 0; section < N/64/stride; ++section) {
                int sec_offset = section * stride * 2;
                #pragma unroll
                for (int inner_iter = 0; inner_iter < stride; ++inner_iter) {
                    int cur_idx = sec_offset + inner_iter;
                    if (arr_reg[cur_idx] > arr_reg[cur_idx + stride]) {
                        swap(arr_reg[cur_idx], arr_reg[cur_idx + stride]);
                        swap(val_reg[cur_idx], val_reg[cur_idx + stride]);
                    }
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < N / 32; ++i) {
            arr[32 * i + laneId] = arr_reg[i];
            val[32 * i + laneId] = val_reg[i];
        }
        __syncwarp(FULL_MASK);
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)
    int total_iter = N / 64;   // we trash the second part of the arr
    for (int iter = 0; iter < total_iter; ++iter) {
        bitonicsort_shared_warp_le32<T, U, 32, true>(arr + iter * 64, val + iter * 64);
    }

}


// merge the two parts of arr, the first part has a size of N, the second part has a size of 64,
// the two parts must be monotonic, and N must be larger than 64
// the function will not sort the second part of arr
template <typename T, typename U, typename V>
__device__ void bitonic_rebuild_N_64(T* __restrict__ arr, U* __restrict__ val1, V* __restrict__ val2, int N) {
    int laneId = threadIdx.x & (32 - 1);

    // first, compare arr[N-64] with arr[N+63], arr[N-63] with arr[N+62], ..., arr[N-1] with arr[N]
    int curId = N - 64 + laneId;
    int otherId = N + 63 - laneId;        // no need to use xor
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        if (arr[curId + iter * 32] > arr[otherId - iter * 32]) {
            arr[curId + iter * 32] = arr[otherId - iter * 32];      // unneccesary to swap
            val1[curId + iter * 32] = val1[otherId - iter * 32];
            val2[curId + iter * 32] = val2[otherId - iter * 32];
        }
    }
    __syncwarp(FULL_MASK);

    // second, do one layer of bitonic sort and reduce the cur_len to 1/2 (loop)
    #pragma unroll
    for (int cur_len = N; cur_len > 64; cur_len /= 2) {                 // one layer in each iter
        int total_iter_out = N / cur_len;   // we trash the second part of arr
        for (int iter_out = 0; iter_out < total_iter_out; ++iter_out) {        // one section of cur_len elements in each iter
            for (int iter_in = 0; iter_in < cur_len / 2 / 32; ++iter_in) {      // process 32 comparisons in each iter, stride = cur_len / 2
                int curId = iter_out * cur_len + iter_in * 32 + laneId;
                int otherId = curId + cur_len / 2;
                if (arr[curId] > arr[otherId]) {
                    swap(arr[curId], arr[otherId]);
                    swap(val1[curId], val1[otherId]);
                    swap(val2[curId], val2[otherId]);
                }
                __syncwarp(FULL_MASK);
            }
        }
    }

    // lastly, call bitonicsort_warp when the granularity reduces to 64 (32 for both left and right)

    int total_iter = N / 64;   // we trash the second part of the arr
    for (int iter = 0; iter < total_iter; ++iter)
        bitonicsort_shared_warp_le32<T, U, V, 32, true>(
            arr + iter * 64, val1 + iter * 64, val2 + iter * 64);

}

#endif /* bitonicUtils_h */