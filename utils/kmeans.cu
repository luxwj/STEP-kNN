/*
The kmeans clustering implementation:
Copyright 2013  Bryan Catanzaro

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

------------------

The bounding sphere implementation is based on the Ritter's algorithm

*/

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <iostream>
#include <cstdlib>
#include <typeinfo>
#include <curand.h>         // calling rand in host
#include <curand_kernel.h>  // calling rand in device

#include <thrust/reduce.h>
#include <thrust/scan.h>

// in previous centroids.h
#include <thrust/sort.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>

// in previous labels.h
#include <cfloat>
#include <cublas_v2.h>

#include "kmeans.h"
#include "../parameters.h"
#include "../utils/kNNUtils.cuh"

// 0.001%
#define EARLY_TERM_THRES DBL_EPSILON
#define MAX_KMEANS_ITER 50

// given as parameters in gen_kclusters
static int kmeans_point_count;
static int kmeans_cluster_count;

int dim_kmeans;
int dst_func_kmeans;
__device__ int dim_kmeans_d;
__device__ int dst_func_kmeans_d;

#define kmeans_reduction_add(a, b) a+b
#define kmeans_reduction_max(a, b) (a<b)?b:a

//data: points in row-major order (kmeans_point_count rows, dim cols)
//dots: result vector (kmeans_point_count rows). dots[tid] = x*x + y*y + ...
// NOTE:
//Memory accesses in this function are uncoalesced!!
//This is because data is in row major order
//However, in k-means, it's called outside the optimization loop
//on the large data array, and inside the optimization loop it's
//called only on a small array, so it doesn't really matter.
//If this becomes a performance limiter, transpose the data somewhere
template<typename T>
__global__ void self_dots(T* data, T* dots, int point_count) {
	T accumulator = 0;
    int global_id = blockDim.x * blockIdx.x + threadIdx.x;

    if (global_id < point_count) {
        for (int d = 0; d < dim_kmeans_d; ++d) {
            T value = data[global_id * dim_kmeans_d + d];
            accumulator += value * value;
        }
        dots[global_id] = accumulator;
    }    
}

/**
 * @brief dots[tid] = x*x + y*y + ...
 * 
 * @param data Each element is a point (x, y, ...)
 * @param dots Each elemment is the sum of dots (x^2 + y^2 + ...)
 */
template<typename T>
void make_self_dots(thrust::device_vector<T>& data,
                    thrust::device_vector<T>& dots,
                    const int data_size) {
    self_dots<<<(data_size + 255) / 256, 256>>>(thrust::raw_pointer_cast(data.data()),
        thrust::raw_pointer_cast(dots.data()), data_size);
}


/**
 * @brief dots(x, y) = data_dots[x] + centroid_dots[y], each block computes a 32x32 region
 * 
 * @param data_dots size = point_count
 * @param centroid_dots size = cluster_count
 * @param dots pairwise_distance, size = point_count * cluster_count
 */
template<typename T>
__global__ void all_dots(T* data_dots, T* centroid_dots, T* dots, int point_count, int cluster_count) {
	__shared__ T local_data_dots[32];
	__shared__ T local_centroid_dots[32];
    // copy 32 elements into local array
    int data_index = blockIdx.x * blockDim.x + threadIdx.x;
    if ((data_index < point_count) && (threadIdx.y == 0))
        local_data_dots[threadIdx.x] = data_dots[data_index];
    // copy 32 elements into local array, use thread 1 to parallelize the copy with thread 0 (above)
    int centroid_index = blockIdx.y * blockDim.y + threadIdx.x;
    if ((centroid_index < cluster_count) && (threadIdx.y == 1))
        local_centroid_dots[threadIdx.x] = centroid_dots[centroid_index];
   	__syncthreads();
    // in a global aspect, dots(x, y) = data_dots[x] + centroid_dots[y]
	centroid_index = threadIdx.y + blockIdx.y * blockDim.y;
    if ((data_index < point_count) && (centroid_index < cluster_count)) {
        dots[data_index * cluster_count + centroid_index] = local_data_dots[threadIdx.x] +
            local_centroid_dots[threadIdx.y];
    }
}

/**
 * @brief c(x, y) = a[x] + b[y], each block computes a 32x32 region
 * c[data_idx * cluster_cnt + centroid_idx] = a[data_idx] + b[centroid_idx]
 * 
 * @param a size = a_size
 * @param b size = b_size
 * @param c pairwise_distance, size = a_size * b_size
 */
template<typename T>
void make_all_dots(thrust::device_vector<T>& a,
                   thrust::device_vector<T>& b,
                   thrust::device_vector<T>& c,
                   const int a_size, const int b_size) {
    dim3 gridDim = dim3((a_size - 1)/32 + 1, (b_size - 1)/32 + 1);
    dim3 blockDim = dim3(32, 32);
    all_dots<<<gridDim, blockDim>>>(thrust::raw_pointer_cast(a.data()),
        thrust::raw_pointer_cast(b.data()),
        thrust::raw_pointer_cast(c.data()), a_size, b_size);
}

/**
 * @brief For cosine distance, pairwise_dst(x, y) = 1 - pairwise_dst(x, y) / data_dots[x] / centroid_dots[y], 
 * For angular distance, pairwise_dst(x, y) = arccos( pairwise_dst(x, y) / data_dots[x] / centroid_dots[y]), 
 * each block computes a 32x32 region
 * 
 * @param dsts pairwise_distance, size = point_count * cluster_count
 * @param data_dots size = point_count
 * @param centroid_dots size = cluster_count
 * @param centrtoids pass the centroids for debugging
 */
template<typename T>
__global__ void kmeans_cos_similarity_after_gemm(T* dsts, T* data_dots, T* centroid_dots, T* centroids, int point_count, int cluster_count) {
	__shared__ T local_data_dots[32];
	__shared__ T local_centroid_dots[32];
    // copy 32 elements into local array
    int data_index = blockIdx.x * blockDim.x + threadIdx.x;
    if ((data_index < point_count) && (threadIdx.y == 0))
        local_data_dots[threadIdx.x] = data_dots[data_index];
    // copy 32 elements into local array, use thread 1 to parallelize the copy with thread 0 (above)
    int centroid_index = blockIdx.y * blockDim.y + threadIdx.x;     // threadIdx.x looks weird but works
    if ((centroid_index < cluster_count) && (threadIdx.y == 1))
        local_centroid_dots[threadIdx.x] = centroid_dots[centroid_index];
   	__syncthreads();
    // in a global aspect, dsts(x, y) = 1 - dsts(x, y) / data_dots[x] / centroid_dots[y]
	centroid_index = threadIdx.y + blockIdx.y * blockDim.y;
    if (dst_func_kmeans_d == ANG_DST && (data_index < point_count) && (centroid_index < cluster_count)) {
        FP_GPU cos_similarity = dsts[data_index * cluster_count + centroid_index] / local_data_dots[threadIdx.x] / local_centroid_dots[threadIdx.y];
        FP_GPU dst = acos(min(cos_similarity, 1.0));        // prevent NaN
        dsts[data_index * cluster_count + centroid_index] = dst;
    }
}

struct cublas_state {
    cublasHandle_t cublas_handle;
    cublas_state() {
        cublasStatus_t stat;
        stat = cublasCreate(&cublas_handle);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            std::cout << "CUBLAS initialization failed" << std::endl;
            exit(1);
        }
    }
    ~cublas_state() {
        cublasStatus_t stat;
        stat = cublasDestroy(cublas_handle);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            std::cout << "CUBLAS destruction failed" << std::endl;
            exit(1);
        }
    }
};


cublas_state state;

// single precision gemm
void gemm(cublasOperation_t transa, cublasOperation_t transb,
          int m, int n, int k, const float *alpha,
          const float *A, int lda, const float *B, int ldb,
          const float *beta, float *C, int ldc) {
    cublasStatus_t status = cublasSgemm(state.cublas_handle, transa, transb,
                                        m, n, k, alpha,
                                        A, lda, B, ldb,
                                        beta, C, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cout << "Invalid Sgemm" << std::endl;
        exit(1);
    }
}

// double precision gemm
void gemm(cublasOperation_t transa, cublasOperation_t transb,
          int m, int n, int k, const double *alpha,
          const double *A, int lda, const double *B, int ldb,
          const double *beta, double *C, int ldc) {
    cublasStatus_t status = cublasDgemm(state.cublas_handle, transa, transb,
                                        m, n, k, alpha,
                                        A, lda, B, ldb,
                                        beta, C, ldc);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cout << "Invalid Dgemm" << std::endl;
        exit(1);
    }
}

struct kmeans_vector_sqrt_functor {
    __host__ __device__ FP_GPU operator()(const FP_GPU& x) const {
        return sqrt(x);
    }
};

// compute square root of a vector
void kmeans_vector_sqrt(thrust::device_vector<FP_GPU>& X) {
    thrust::transform(X.begin(), X.end(), X.begin(), kmeans_vector_sqrt_functor());
}

/**
 * @brief results are stored in pairwise_distance
 * 
 * @param data size = (kmeans_point_count * dim)
 * @param centroids size = (kmeans_cluster_count * dim)
 * @param data_dots size = (kmeans_point_count)
 * @param centroid_dots size = (kmeans_cluster_count)
 * @param pairwise_distances size = (kmeans_point_count * kmeans_cluster_count)
 */
template<typename T>
void calculate_distances(thrust::device_vector<T>& data,
                         thrust::device_vector<T>& centroids,
                         thrust::device_vector<T>& data_dots,
                         thrust::device_vector<T>& centroid_dots,
                         thrust::device_vector<T>& pairwise_distances) {
    if (dst_func_kmeans == L2_DST) {
        make_self_dots(centroids, centroid_dots, kmeans_cluster_count);
        make_all_dots(data_dots, centroid_dots, pairwise_distances, kmeans_point_count, kmeans_cluster_count);
        // C = alpha * A * B + beta * C
        // L2 distance = ||x - y||^2 = ||x||^2 + ||y||^2 - 2xy
        // pairwise_distances initially has ||x||^2 + ||y||^2, so beta = 1.0
        // The gemm calculates x.y for all x and y, so alpha = -2.0
        // Actually we are computing C^T = B^T * A^T
        T alpha = -2.0;
        T beta = 1.0;
        gemm(CUBLAS_OP_T, CUBLAS_OP_N,
            kmeans_cluster_count, kmeans_point_count, dim_kmeans, 
            &alpha,
            thrust::raw_pointer_cast(centroids.data()), dim_kmeans,
            thrust::raw_pointer_cast(data.data()), dim_kmeans,
            &beta,
            thrust::raw_pointer_cast(pairwise_distances.data()),
            kmeans_cluster_count);
    } else if (dst_func_kmeans == ANG_DST) {
        // cos similarity = xy / ||x|| / ||y||
        // gemm computes xy
        // C = alpha * A * B + beta * C
        // actually we are computing C^T = B^T * A^T
        T alpha = 1.0, beta = 0.0;
        gemm(CUBLAS_OP_T, CUBLAS_OP_N,
            kmeans_cluster_count, kmeans_point_count, dim_kmeans, 
            &alpha,
            thrust::raw_pointer_cast(centroids.data()), dim_kmeans,
            thrust::raw_pointer_cast(data.data()), dim_kmeans,
            &beta,
            thrust::raw_pointer_cast(pairwise_distances.data()),
            kmeans_cluster_count);

        make_self_dots(centroids, centroid_dots, kmeans_cluster_count); // data_dots -> data_norm is already computed
        kmeans_vector_sqrt(centroid_dots);  // centroid_dots -> centroid_norm
        kmeans_cos_similarity_after_gemm<<<dim3((kmeans_point_count + 31 / 32), (kmeans_cluster_count + 31 / 32) ), dim3(32, 32)>>>(
            thrust::raw_pointer_cast(pairwise_distances.data()),
            thrust::raw_pointer_cast(data_dots.data()),
            thrust::raw_pointer_cast(centroid_dots.data()),
            thrust::raw_pointer_cast(centroids.data()),
            kmeans_point_count, kmeans_cluster_count);
    }
}

// Each thread traverse all centroid and determine the nearest centroid to one point.
// The distance to the new centroid is stored in array distances.
template<typename T>
__global__ void make_new_labels(T* pairwise_distances, int* labels, T* distances, int point_count, int cluster_count) {
    T min_distance = FLT_MAX;
    int min_idx = -1;
    int global_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_id < point_count) {
        // first init the previous label
        min_distance = pairwise_distances[global_id * cluster_count + labels[global_id]];
        min_idx = labels[global_id];

        for(int c = 0; c < cluster_count; c++) {
            T distance = pairwise_distances[global_id * cluster_count + c];
            if (distance < min_distance) {
                min_distance = distance;
                min_idx = c;
            }
        }
        labels[global_id] = min_idx;
        if (dst_func_kmeans_d == L2_DST) 
            distances[global_id] = sqrt(min_distance);
        else 
            distances[global_id] = min_distance;
    }
}

// Call a kernel function to recalculate the nearest centroid to each point
// Return the count of points that changed their label (nearest centroid)
template<typename T>
void relabel(thrust::device_vector<T>& pairwise_distances,
            thrust::device_vector<int>& labels,
            thrust::device_vector<T>& distances) {
    dim3 gridDim = dim3((kmeans_point_count - 1) / 256 + 1);
    dim3 blockDim = dim3(256);
    make_new_labels<<<gridDim, blockDim>>>(thrust::raw_pointer_cast(pairwise_distances.data()),
        thrust::raw_pointer_cast(labels.data()),
        thrust::raw_pointer_cast(distances.data()), kmeans_point_count, kmeans_cluster_count);
}

/**
 * @brief Add the value in accumulator to target
 * 
 * @param label the index of the centroid
 * @param accumulator the value to be added to the target
 * @param centroids the coord array of centroids
 * @param count record how many points are classified to this centroid
 * @param counts_cen the count array of each centroid
 */
template<typename T>
__device__ __forceinline__
void update_centroid(int label, T* accumulator, T* centroids,
                     int count, int* counts_cen) {
    T* target = centroids + label * dim_kmeans_d;
    for (int d = 0; d < dim_kmeans_d; ++d)
        atomicAdd(target + d, accumulator[d]);
    atomicAdd(counts_cen + label, count);
}

/**
 * @brief This function only adds up the point coords but not divide the count
 * gridDim = (64, 1, 1), blockDim = (128, 1, 1)
 * 
 * @param data point coord
 * @param ordered_labels labels in ascending order 
 * @param ordered_indices data array did not change the order, use this idx array to access data array
 * @param centroids output, the new centroids
 * @param counts_cen output, the point count in each cluster
 */
template<typename T>
__global__ void calculate_centroids(T* data, int* ordered_labels,
    int* ordered_indices, T* centroids, int* counts_cen, int point_count) {
    int total_threads = blockDim.x * gridDim.x;
    int points_per_thread = (point_count + total_threads - 1) / total_threads;
    int global_tid = blockDim.x * blockIdx.x + threadIdx.x;

    int start_idx = global_tid * points_per_thread;
    int end_idx = (global_tid + 1) * points_per_thread;
    end_idx = (end_idx > point_count) ? point_count : end_idx;

    FP_GPU accumulator[MAX_DIM];
    for (int d = 0; d < dim_kmeans_d; ++d)
        accumulator[d] = 0;
    int cur_cnt = 0, prior_label;
    if (start_idx < point_count) {
        prior_label = ordered_labels[start_idx];
        for(int cur_idx = start_idx; cur_idx < end_idx; ++cur_idx) {
            int label = ordered_labels[cur_idx];
            // a few points in prior have defferent label as the current point, 
            // process the accumulator and the count, then reset it
            if (label != prior_label) {
                update_centroid(prior_label, accumulator, centroids, cur_cnt, counts_cen);
                for (int d = 0; d < dim_kmeans_d; ++d)
                    accumulator[d] = 0;
                cur_cnt = 0;
            }
            if (dst_func_kmeans_d == ANG_DST) {
                // normalize the coordinates
                FP_GPU point_norm = norm_AOS_seq(data, ordered_indices[cur_idx], dim_kmeans_d);  // independent
                for (int d = 0; d < dim_kmeans_d; ++d)
                    accumulator[d] += data[ordered_indices[cur_idx] * dim_kmeans_d + d] / point_norm;
            } else if (dst_func_kmeans_d == L2_DST) {
                for (int d = 0; d < dim_kmeans_d; ++d)
                    accumulator[d] += data[ordered_indices[cur_idx] * dim_kmeans_d + d];
            }
            prior_label = label;
            ++cur_cnt;
        }
        update_centroid(prior_label, accumulator, centroids, cur_cnt, counts_cen);
    }
}

// each coordinate of a centroid is divided by its point count
// if a cluster has 3 points, the coord will become (x/3, y/3)
template<typename T>
__global__ void scale_centroids(int* counts, T* centroids, int cluster_count) {
    int global_id_x = threadIdx.x + blockIdx.x * blockDim.x;
    int global_id_y = threadIdx.y + blockIdx.y * blockDim.y;
    if ((global_id_x < dim_kmeans_d) && (global_id_y < cluster_count)) {
        int count = counts[global_id_y];
        //To avoid introducing divide by zero errors
        //If a centroid has no weight, we'll do no normalization
        //This will keep its coordinates defined.
        if (count < 1) {
            count = 1;
        }
        FP_GPU scale = 1.0/FP_GPU(count);
        centroids[global_id_x + dim_kmeans_d * global_id_y] *= scale;
    }
}


/**
 * @brief Compute each point's dist to point 0
 * 
 * @param data size = point_count * dim
 * @param centroids size = cluster_count * dim
 * @param prob size = point_count * dim
 * @param dist size = point_count * dim
 * @param point_count 
 * @param cluster_count 
 * @param my_curandstate 
 * @return __global__ 
 */
template<typename T>
__global__ void kmeans_pp_step1_kernel(T* data, T* centroids, FP_GPU* dist, 
    int point_count, int cluster_count, curandState *my_curandstate) {
    int tid = threadIdx.x;
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid < point_count)
        curand_init(0, global_tid, 0, &my_curandstate[global_tid]);
    __shared__ T s_first_point[MAX_DIM];
    // point 0 as the first centroid
    if (tid < dim_kmeans_d)
        s_first_point[tid] = data[0 * dim_kmeans_d + tid];
    __syncthreads();
    __shared__ FP_GPU s_first_point_norm;
    if (dst_func_kmeans_d == ANG_DST) {
        if (tid < 32) {
            FP_GPU first_point_norm = norm_AOS_warp(s_first_point, 0, dim_kmeans_d, tid, FULL_MASK);
            if (tid == 0)
                s_first_point_norm = first_point_norm;
        }
        __syncthreads();
    }

    if (global_tid < cluster_count && global_tid != 0) // init cent
        for (int d = 0; d < dim_kmeans_d; ++d)
            centroids[global_tid * dim_kmeans_d + d] = data[global_tid * dim_kmeans_d + d];       // assign data[i] to centroid[i], debug

    if (global_tid < dim_kmeans_d) // assign data[0] to centroid[0]
        centroids[0 * dim_kmeans_d + global_tid] = data[0 * dim_kmeans_d + global_tid];

    // compute the dist from each point to the first centroid
    FP_GPU cur_dst = 0;
    if (global_tid < point_count) {
        if (dst_func_kmeans_d == L2_DST) {
            for (int d = 0; d < dim_kmeans_d; ++d)
                cur_dst += SQR(data[global_tid * dim_kmeans_d + d] - s_first_point[d]);
            cur_dst = sqrt(cur_dst);
        } else if (dst_func_kmeans_d == ANG_DST) {
            FP_GPU cur_norm = norm_AOS_seq(data, global_tid, dim_kmeans_d);  // independent
            cur_dst = ang_dst_AOS_AOS_seq(data, cur_norm, global_tid, s_first_point, s_first_point_norm, 0, dim_kmeans_d);
        }
        dist[global_tid] = cur_dst;
    }
}

/**
 * @brief compute the a new centroid
 * 
 * @param data 
 * @param centroids 
 * @param prob 
 * @param dist 
 * @param point_count 
 * @param rand_num Access by: FP_GPU x = *rand_num;
 * @param cl current cluster index
 */
template<typename T>
__global__ void kmeans_pp_step3_kernel(T* data, T* centroids, FP_GPU* prob,
    int point_count, const float *rand_num, int cl) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    FP_GPU pre_prob = 0.0;
    if (global_tid < point_count) {
        if (global_tid != 0)
            pre_prob = prob[global_tid - 1];
        if (pre_prob <= *rand_num && *rand_num < prob[global_tid]) {
            for (int d = 0; d < dim_kmeans_d; ++d)
                centroids[cl * dim_kmeans_d + d] = data[global_tid * dim_kmeans_d + d];
        }
        // if did init the centroid successfully, the coords remain the random values
    }
}

// compute the dist from each point to the nearest centroid
template<typename T>
__global__ void kmeans_pp_step4_kernel(T* data, T* centroids, FP_GPU* dist, 
    int point_count, int cl) {
    // compute the dist from each point to the nearest centroid
    int tid = threadIdx.x;
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ T s_cent[MAX_DIM];
    __shared__ T s_cent_norm;
    if (tid < dim_kmeans_d)
        s_cent[tid] = centroids[cl * dim_kmeans_d + tid];
    __syncthreads();
    if (dst_func_kmeans_d == ANG_DST) {
        if (tid < 32) {
            FP_GPU cent_norm = norm_AOS_warp(s_cent, 0, dim_kmeans_d, tid, FULL_MASK);
            if (tid == 0)
                s_cent_norm = cent_norm;
        }
        __syncthreads();
    }

    if (global_tid < point_count) {
        FP_GPU cur_dist = 0;
        if (dst_func_kmeans_d == L2_DST) {
            for (int d = 0; d < dim_kmeans_d; ++d)
                cur_dist += SQR(data[global_tid * dim_kmeans_d + d] - s_cent[d]);
            cur_dist = sqrt(cur_dist);
        } else if (dst_func_kmeans_d == ANG_DST) {
            FP_GPU point_norm = norm_AOS_seq(data, global_tid, dim_kmeans_d);    // independent
            cur_dist = ang_dst_AOS_AOS_seq(data, point_norm, global_tid, s_cent, s_cent_norm, 0, dim_kmeans_d);
        }
        if (cur_dist < dist[global_tid])
            dist[global_tid] = cur_dist;
    }
}

// Single precision z = ax + y, where x, y, & z are vectors and a is a scalar
struct kmeanspp_saxpy_functor {
    const FP_GPU a;
    kmeanspp_saxpy_functor(FP_GPU _a): a(_a) {}
    __host__ __device__ FP_GPU operator()(const FP_GPU& x, const FP_GPU& y) const {
        return a * x + y;
    }
};

// Single precision z = ax + y, where x, y, & z are vectors and a is a scalar
// Y = a * X + Y
void kmeanspp_saxpy(FP_GPU a, thrust::device_vector<FP_GPU>& X, thrust::device_vector<FP_GPU>& Y) {
    thrust::transform(X.begin(), X.end(), Y.begin(), Y.begin(), kmeanspp_saxpy_functor(a));
}

/**
 * @brief Use kmeans++ to init the centroids
 * 
 * @param data Point coordinates, size = point_count * DIM 
 * @param centroids Stores the result coordinates
 */
template<typename T>
void kmeans_pp(thrust::device_vector<T>& data, 
        thrust::device_vector<T>& centroids) {
    curandState *d_state;
    cudaMalloc(&d_state, sizeof(curandState) * kmeans_point_count); // could be smaller
    thrust::device_vector<FP_GPU> prob(kmeans_point_count);
    thrust::device_vector<FP_GPU> dist(kmeans_point_count);

    dim3 block_dim = dim3(512, 1, 1);
    dim3 grid_dim = dim3((kmeans_point_count + 511) / 512, 1, 1);
    // step 0, host rand init
    float *rand_num;
    cudaMalloc((void **)&rand_num, sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, 123);

    // step 1, compute each point's dist to point 0
    // Often reaches (but not overflow) the threshold of single precision
    kmeans_pp_step1_kernel<<<grid_dim, block_dim>>>(thrust::raw_pointer_cast(data.data()),
        thrust::raw_pointer_cast(centroids.data()), thrust::raw_pointer_cast(dist.data()), 
        kmeans_point_count, kmeans_cluster_count, d_state);

    FP_GPU dist_sum_h;
    for (int cl = 1; cl < kmeans_cluster_count; ++cl) {
        // step 2, perform reduction on dist and assign the probabilities
        dist_sum_h = thrust::reduce(dist.begin(), dist.end(), 0.0, thrust::plus<FP_GPU>());

        thrust::fill(prob.begin(), prob.end(), 0);
        kmeanspp_saxpy((FP_GPU)1 / dist_sum_h, dist, prob);
        // scan the prob array, in-place
        thrust::inclusive_scan(prob.begin(), prob.end(), prob.begin());
        // step 3, compute the a new centroid
        curandGenerateUniform(gen, rand_num, 1);    // generate a FP_GPU num from 0.0 to 1.0
        
        kmeans_pp_step3_kernel<<<grid_dim, block_dim>>>(thrust::raw_pointer_cast(data.data()),
            thrust::raw_pointer_cast(centroids.data()), thrust::raw_pointer_cast(prob.data()), 
            kmeans_point_count, rand_num, cl);

        // step 4, compute the dist from each point to the nearest centroid
        kmeans_pp_step4_kernel<<<grid_dim, block_dim>>>(thrust::raw_pointer_cast(data.data()),
            thrust::raw_pointer_cast(centroids.data()),
            thrust::raw_pointer_cast(dist.data()), kmeans_point_count, cl);
    }
    cudaFree(d_state);
}

/**
 * @brief 
 * 
 * @param data 
 * @param labels 
 * @param centroids Stores the result coordinates
 * @param counts Stores the point count in each cluster
 */
template<typename T>
void find_centroids(thrust::device_vector<T>& data,
                    // Labels are taken by value because they get destroyed in sort_by_key
                    // So we need to make a copy of them
                    thrust::device_vector<int> labels,
                    thrust::device_vector<T>& centroids,
                    thrust::device_vector<int>& point_counts) {
    thrust::device_vector<int> indices(kmeans_point_count);
    // set all elements in point_counts to zero
    thrust::fill(point_counts.begin(), point_counts.end(), 0);

    // sequence: initialize indices to 0, 1, 2, ... kmeans_point_count - 1
    // copy: has the same result?
    thrust::sequence(indices.begin(), indices.end());
    // thrust::copy(thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(kmeans_point_count), indices.begin());

    //Bring all labels with the same value together
    thrust::sort_by_key(labels.begin(), labels.end(), indices.begin());

    //Initialize centroids to all zeros
    thrust::fill(centroids.begin(), centroids.end(), 0);
    
    //Calculate centroids
    calculate_centroids<<<dim3(64), dim3(128)>>>
        (thrust::raw_pointer_cast(data.data()),
         thrust::raw_pointer_cast(labels.data()),
         thrust::raw_pointer_cast(indices.data()),
         thrust::raw_pointer_cast(centroids.data()),
         thrust::raw_pointer_cast(point_counts.data()), kmeans_point_count);
    
    //Scale centroids, because the calculate_centroid kernel just add the coord up.
    scale_centroids<<<dim3(1024, (kmeans_cluster_count + 31) / 32), dim3(32, 32)>>>
        (thrust::raw_pointer_cast(point_counts.data()),
         thrust::raw_pointer_cast(centroids.data()), kmeans_cluster_count);

}

template<typename T>
__global__ void gen_new_centroids_kernel(T* centroids, int *point_counts, int kmeans_cluster_count, curandState *my_curandstate) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid < kmeans_cluster_count) {
        curand_init(0, global_tid, 0, &my_curandstate[global_tid]);
        if (point_counts[global_tid] == 0) {
            point_counts[global_tid] = 0;   // generate a new centroid
            for (int d = 0; d < dim_kmeans_d; ++d) {
                centroids[global_tid * dim_kmeans_d + d] = curand_uniform(my_curandstate) * (T)SENTINEL_VAL;
            }
            // printf("Generate a new centroid\n");
        }
    }

}

// kmeans clusters data into k groups
/**
  \param iterations How many iterations to run
  \param data Data points, in row-major order. This vector must have
  size n * d, and since it's in row-major order, data point x occupies
  positions [x * d, (x + 1) * d) in the vector. The vector is passed
  by reference since it is shared with the caller and not copied.
  \param labels Cluster labels. This vector has size n.
  The vector is passed by reference since it is shared with the caller
  and not copied.
  \param centroids Centroid locations, in row-major order. This
  vector must have size k * d, and since it's in row-major order,
  centroid x occupies positions [x * d, (x + 1) * d) in the
  vector. The vector is passed by reference since it is shared
  with the caller and not copied.
  \param distances Distances from points to centroids. This vector has
  size n. It is passed by reference since it is shared with the caller
  and not copied.
  \param init_from_labels If true, the labels need to be initialized
  before calling kmeans. If false, the centroids need to be
  determined before calling kmeans. Defaults to true, which means
  the labels must be initialized.
  \param threshold This controls early termination of the kmeans
  iterations. When the sum of distances from points to centroids 
  between two iterations changes by less than the threshold, 
  the iterations are terminated.
  \return The GPU computation time
*/
template<typename T>
float kmeans(int iterations,
           thrust::device_vector<T>& data,
           thrust::device_vector<int>& labels,
           thrust::device_vector<T>& centroids,
           thrust::device_vector<T>& distances,
           bool init_from_labels=true,
           FP_GPU threshold=EARLY_TERM_THRES) {
    thrust::device_vector<T> data_dots(kmeans_point_count);
    // in the original version, the size of centroid_dots is kmeans_point_count (n)
    thrust::device_vector<T> centroid_dots(kmeans_cluster_count);
    thrust::device_vector<int> point_counts(kmeans_cluster_count);      // the number of points in each cluster
    thrust::device_vector<T> pairwise_distances(kmeans_point_count * kmeans_cluster_count);
    
    float dur_compute = 0;  // cuda timer
    cudaEvent_t kmeans_compute_start, kmeans_compute_stop;
    cudaEventCreate(&kmeans_compute_start);
    cudaEventCreate(&kmeans_compute_stop);
    cudaEventRecord(kmeans_compute_start, 0);

    make_self_dots(data, data_dots, kmeans_point_count);
    if (dst_func_kmeans == ANG_DST)
        kmeans_vector_sqrt(data_dots);  // data_dots -> data_norm

    if (init_from_labels) {
        find_centroids(data, labels, centroids, point_counts);
    } else {
        kmeans_pp(data, centroids);   // init the centroids
    }
    T prior_distance_sum = 0;
    int i = 0;


    curandState *d_state;       // generate new centroids
    cudaMalloc(&d_state, sizeof(curandState) * kmeans_cluster_count);

    for(; i < iterations; i++) {
        calculate_distances(data, centroids, data_dots, centroid_dots, pairwise_distances);
        relabel(pairwise_distances, labels, distances);
        find_centroids(data, labels, centroids, point_counts);
        // in case some clusters are empty
        gen_new_centroids_kernel<<<dim3((kmeans_cluster_count + 127) / 128), dim3(128)>>>(
            thrust::raw_pointer_cast(centroids.data()), thrust::raw_pointer_cast(point_counts.data()), kmeans_cluster_count, d_state);     


        T distance_sum = thrust::reduce(distances.begin(), distances.end());

        // early terminating condition
        if (i > 0) {
            T delta;
            if (prior_distance_sum == 0)
                delta = 0;
            else
                delta = abs((distance_sum - prior_distance_sum) / prior_distance_sum);

            if (delta < threshold) {
                cudaEventRecord(kmeans_compute_stop, 0); cudaEventSynchronize(kmeans_compute_stop);
                cudaEventElapsedTime(&dur_compute, kmeans_compute_start, kmeans_compute_stop);
                printf("kmeans computation time = %.*fms, iter = %d\n", 4, dur_compute, i);
                cudaEventDestroy(kmeans_compute_start);
                cudaEventDestroy(kmeans_compute_stop);

                // // debug, print the point count in each cluster
                // for (int cl = 0; cl < kmeans_cluster_count; ++cl)
                //     printf("Number of points in cluster %d: %d\n", cl, (int)point_counts[cl]);
                cudaFree(d_state);
                return dur_compute;
            }
        }
        prior_distance_sum = distance_sum;
    }

    cudaEventRecord(kmeans_compute_stop, 0); cudaEventSynchronize(kmeans_compute_stop);
    cudaEventElapsedTime(&dur_compute, kmeans_compute_start, kmeans_compute_stop);
    printf("kmeans computation time = %.*fms, iter = %d\n", 4, dur_compute, i);
    cudaEventDestroy(kmeans_compute_start);
    cudaEventDestroy(kmeans_compute_stop);

    // // debug, print the point count in each cluster
    // for (int cl = 0; cl < kmeans_cluster_count; ++cl)
    //     printf("Number of points in cluster %d: %d\n", cl, (int)point_counts[cl]);

    cudaFree(d_state);
    return dur_compute;
}

void random_labels(thrust::device_vector<int>& labels, int n, int k) {
    thrust::host_vector<int> host_labels(n);
    for(int i = 0; i < n; i++) {
        host_labels[i] = rand() % k;
    }
    labels = host_labels;
}

/**
 * @brief generate k clusters using kmeans method
 * The centroids of each clusters are initialized with kmeans++ method
 * 
 * @param data_raw input data, its size is [kmeans_point_count * dim]
 * @param labels_raw output data, assign a label to each data point
 * @return The GPU computation time
 */
float gen_kclusters(FP_GPU *data_raw, int* labels_raw, int kmeans_point_count_in, int kmeans_cluster_count_in, int dim_in, int dst_func_in) {
    dim_kmeans = dim_in;
    dst_func_kmeans = dst_func_in;

    cudaMemcpyToSymbol(dst_func_kmeans_d, &dst_func_kmeans, sizeof(int));
    cudaMemcpyToSymbol(dim_kmeans_d, &dim_kmeans, sizeof(int));

    if (kmeans_point_count_in == 0) {
        printf("Point count is 0, return directly\n");
        return 0.0f;
    } else 
        printf("kmeans point count is %d, kmeans cluster count is %d\n", kmeans_point_count_in, kmeans_cluster_count_in);
    kmeans_point_count = kmeans_point_count_in;
    kmeans_cluster_count = kmeans_cluster_count_in;

    thrust::device_vector<FP_GPU> centroids(kmeans_cluster_count * dim_kmeans);
	thrust::device_vector<FP_GPU> data(data_raw, data_raw + kmeans_point_count * dim_kmeans);
    thrust::device_vector<int> labels(kmeans_point_count);
    thrust::device_vector<FP_GPU> distances(kmeans_point_count);
    float dur_compute = kmeans(MAX_KMEANS_ITER, data, labels, centroids, distances, false);
    for(int i = 0; i < kmeans_point_count; ++i)
        labels_raw[i] = labels[i];

    return dur_compute;
}

/* --------------- bounding sphere begins from here --------------- */

// indices[BOUNDING_SPHERE_BLOCKSIZE], BOUNDING_SPHERE_BLOCKSIZE = 128
// this func changes the values in dist
__device__ void bs_dist_max_reduction_block(FP_GPU *dist, int *indices, int count) {
    const int tid = threadIdx.x;
    indices[tid] = tid;
    // process the values with an index larger than blockDim.x
    for (int idx = tid + blockDim.x; idx < count; idx += blockDim.x) {
        if (dist[tid] < dist[idx]) {
            dist[tid] = dist[idx];
            indices[tid] = idx;
        }
    }
    __syncthreads();
    for (int offset = BOUNDING_SPHERE_BLOCKSIZE / 2; offset > 0; offset >>= 1) {
        if (tid < offset && tid + offset < count) {   // tid + offset < (size of indices)
            if (dist[tid] < dist[tid + offset]) {
                dist[tid] = dist[tid + offset];
                indices[tid] = indices[tid + offset];
            }
        }
        __syncthreads();   
    }
}


// GPU kernel of generating a bounding sphere from points. Using the Ritter's algorithm.
__global__ void bounding_sphere_kernel(FP_GPU *data, int point_count, FP_GPU *dist,
        FP_GPU *centroid_d, FP_GPU *rad_d) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int t_offset = gridDim.x * blockDim.x;

    if (point_count == 1) {
        if (tid < dim_kmeans_d)
            centroid_d[tid] = data[0 * dim_kmeans_d + tid];
        if (tid == 0)
            rad_d[0] = 0.0;
        return;
    }

    // step 1: pick a random point (point 0) and compute the distances between it and all other points
    int p_idx = tid;
    __shared__ FP_GPU s_target[MAX_DIM];
    if (tid < dim_kmeans_d)
        s_target[tid] = data[0 * dim_kmeans_d + tid];
    __syncthreads();
    while (p_idx < point_count) {
        FP_GPU cur_dist = 0;
        if (dst_func_kmeans_d == L2_DST) {
            for (int d = 0; d < dim_kmeans_d; ++d) 
                cur_dist += SQR(s_target[d] - data[p_idx * dim_kmeans_d + d]);
        } else if (dst_func_kmeans_d == ANG_DST) {
            FP_GPU target_norm = norm_AOS_seq(s_target, 0, dim_kmeans_d), point_norm = norm_AOS_seq(data, p_idx, dim_kmeans_d);
            cur_dist = ang_dst_AOS_AOS_seq(data, point_norm, p_idx, s_target, target_norm, 0, dim_kmeans_d);
        }
        dist[p_idx] = cur_dist;
        p_idx += t_offset;
    }

    // step 2: reduction and find max distance
    __shared__ int pa_idx, pb_idx;     // indices of the two points that determine the initial sphere
    __shared__ int indices[BOUNDING_SPHERE_BLOCKSIZE];
    bs_dist_max_reduction_block(dist, indices, point_count);
    if (tid == 0)
        pa_idx = indices[0];
    __syncthreads();

    // step 3: compute the distances between pa and all other points
    p_idx = tid;
    if (tid < dim_kmeans_d)
        s_target[tid] = data[pa_idx * dim_kmeans_d + tid];
    __syncthreads();
    while (p_idx < point_count) {
        FP_GPU cur_dist = 0;
        if (dst_func_kmeans_d == L2_DST) {
            for (int d = 0; d < dim_kmeans_d; ++d) 
                cur_dist += SQR(s_target[d] - data[p_idx * dim_kmeans_d + d]);
        } else if (dst_func_kmeans_d == ANG_DST) {
            FP_GPU target_norm = norm_AOS_seq(s_target, 0, dim_kmeans_d), point_norm = norm_AOS_seq(data, p_idx, dim_kmeans_d);
            cur_dist = ang_dst_AOS_AOS_seq(data, point_norm, p_idx, s_target, target_norm, 0, dim_kmeans_d);
        }
        dist[p_idx] = cur_dist;
        p_idx += t_offset;
    }
    __syncthreads();

    // step 4: reduction and find max distance to pa
    bs_dist_max_reduction_block(dist, indices, point_count);
    if (tid == 0)
        pb_idx = indices[0];
    __syncthreads();
 
    // step 5, compute the centroid and radius, notice: calculate the accurate dist in this step: sqrtf(dist)
    __shared__ FP_GPU s_centroid[MAX_DIM];
    __shared__ FP_GPU s_rad;
    __shared__ int s_updated;

    if (dst_func_kmeans_d == L2_DST) {
        if (tid < dim_kmeans_d)
            s_centroid[tid] = (data[pa_idx * dim_kmeans_d + tid] + data[pb_idx * dim_kmeans_d + tid]) / 2.0;
    } else if (dst_func_kmeans_d == ANG_DST) {
        FP_GPU pa_norm = norm_AOS_seq(data, pa_idx, dim_kmeans_d), pb_norm = norm_AOS_seq(data, pb_idx, dim_kmeans_d);
        if (tid < dim_kmeans_d)
            s_centroid[tid] = (data[pa_idx * dim_kmeans_d + tid] / pa_norm + data[pb_idx * dim_kmeans_d + tid] / pb_norm) / 2.0;
    }
    if (tid == 0) {
        if (dst_func_kmeans_d == L2_DST) 
            s_rad = sqrt(dist[0]) / 2;
        else if (dst_func_kmeans_d == ANG_DST)
            s_rad = dist[0] / 2;
        s_updated = 1;
    }
    __syncthreads();
    while (s_updated == 1) {
        __syncthreads();
        if (tid == 0)
            s_updated = 0;
        __syncthreads();
        // calculate the distances from centroid to all points
        int p_idx = tid;
        while (p_idx < point_count) {
            FP_GPU cur_dist = 0;
            if (dst_func_kmeans_d == L2_DST) {
                for (int d = 0; d < dim_kmeans_d; ++d) 
                    cur_dist += SQR(s_centroid[d] - data[p_idx * dim_kmeans_d + d]);
                cur_dist = sqrt(cur_dist);
            } else if (dst_func_kmeans_d == ANG_DST) {
                FP_GPU cent_norm = norm_AOS_seq(s_centroid, 0, dim_kmeans_d), point_norm = norm_AOS_seq(data, p_idx, dim_kmeans_d);
                cur_dist = ang_dst_AOS_AOS_seq(data, point_norm, p_idx, s_centroid, cent_norm, 0, dim_kmeans_d);
            }
            dist[p_idx] = cur_dist;
            p_idx += t_offset;
        }
        __syncthreads();

        bs_dist_max_reduction_block(dist, indices, point_count);
        __syncthreads();

        if (s_rad + FLT_EPSILON < dist[0]) {
            __syncthreads();
            if (dst_func_kmeans_d == L2_DST) {
                if (tid < dim_kmeans_d) {
                    // unit vector from centroid to the point = (data[incices[0] * dim_kmeans_d + d] - s_centroid[d]) / dist[0] 
                    s_centroid[tid] += (data[indices[0] * dim_kmeans_d + tid] - s_centroid[tid]) / dist[0] * ((dist[0] - s_rad) / 2);
                }
                __syncthreads();
                if (tid == 0) {
                    s_updated = 1;
                    s_rad = s_rad + (dist[0] - s_rad) / 2.0 + __FLT_EPSILON__;
                }
            } else if (dst_func_kmeans_d == ANG_DST) {
                if (tid == 0) {
                    s_updated = 1;
                    s_rad = dist[0];  // only updates the radius but not the centroid
                }
            }
            __syncthreads();
        }
    }
    if (tid < dim_kmeans_d)
        centroid_d[tid] = s_centroid[tid];
    if (tid == 0)
        rad_d[0] = s_rad;
}

/**
 * @brief compute the bounding sphere of the input points
 * 
 * @param data_raw input data, a point array with size of [point_count * dim], x1y1x2y2
 * @param centroid output data, centroid coordinates with size of dim
 * @param rad output data, a FP_GPU variable represents the radius of the sphere
 * @return kernel computation time
 */
float bounding_sphere(FP_GPU *data_raw, int point_count, FP_GPU *centroid, FP_GPU *rad) {
    if (point_count == 0) {
        printf("Point count is 0, return directly\n");
        return 0.0;
    }
	FP_GPU *centroid_d, *rad_d;
    cudaMalloc((void **) &centroid_d, size_t(dim_kmeans * sizeof(FP_GPU)));
    cudaMalloc((void **) &rad_d, sizeof(FP_GPU));
    FP_GPU *data_d, *distances_d;
    cudaMalloc((void **) &data_d, point_count * dim_kmeans * sizeof(FP_GPU));
    cudaMemcpy(data_d, data_raw, point_count * dim_kmeans * sizeof(FP_GPU), cudaMemcpyHostToDevice);
    cudaMalloc((void **) &distances_d, point_count * sizeof(FP_GPU));
    
    float dur_compute = 0;  // cuda timer
    cudaEvent_t bs_compute_start, bs_compute_stop;
    cudaEventCreate(&bs_compute_start);
    cudaEventCreate(&bs_compute_stop);
    
    dim3 griddim = dim3(1, 1, 1);
    dim3 blockdim = dim3(BOUNDING_SPHERE_BLOCKSIZE, 1, 1);

    cudaEventRecord(bs_compute_start, 0);
    bounding_sphere_kernel<<<griddim, blockdim>>>(data_d, point_count, distances_d, centroid_d, rad_d);
    cudaEventRecord(bs_compute_stop, 0); cudaEventSynchronize(bs_compute_stop);
    cudaEventElapsedTime(&dur_compute, bs_compute_start, bs_compute_stop);
    
    cudaMemcpy(centroid, centroid_d, dim_kmeans * sizeof(FP_GPU), cudaMemcpyDeviceToHost);
    cudaMemcpy(rad, rad_d, sizeof(FP_GPU), cudaMemcpyDeviceToHost);
    cudaFree(centroid_d);
    cudaFree(rad_d);
    cudaFree(data_d);
    cudaFree(distances_d);
    cudaEventDestroy(bs_compute_start);
    cudaEventDestroy(bs_compute_stop);
    return dur_compute;
}
