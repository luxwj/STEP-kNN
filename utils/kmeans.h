
#ifndef KMEANS_H
#define KMEANS_H

#include "../parameters.h"

/**
 * @brief generate k clusters using kmeans method
 * The centroids of each clusters are initialized with kmeans++ method
 * 
 * @param data_raw input data with size of [REF_NUMBER * DIM]
 * @param labels_raw output data, assign a label to each data point
 * @return The GPU computation time
 */
float gen_kclusters(FP_GPU *data_raw, int* labels_raw, int kmeans_point_count, int kmeans_cluster_count, int dim, int dst_func);

/**
 * @brief compute the bounding sphere of the input points
 * 
 * @param data_raw input data, a point array with size of [REF_NUMBER * DIM]
 * @param centroid output data, centroid coordinates with size of DIM
 * @param rad output data, a FP_GPU variable represents the radius of the sphere
 * @return kernel computation time
 */
float bounding_sphere(FP_GPU *data_raw, int point_count, FP_GPU *centroid, FP_GPU *rad);

#endif