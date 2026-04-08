/*
File Name: STEP.h
*/

#ifndef STEP_H
#define STEP_H

#include <string>
#include "../parameters.h"

namespace stepLowDim {
// Initialize CUDA and allocate memory
extern "C" void stepInitialization(bool _all_crd, int _dst_func, int _K, int _dim, int _query_number, int step_point_arr_size, std::string _out_file);

// Deallocate memory in GPU
extern "C" void stepDeinitialization();

// Compute KNN
extern "C" float stepKNN(DTYPE *query_points_h, FP_GPU *step_centroid_h, FP_GPU *step_rad_h, int *step_ptr_h,
    DTYPE *ref_points_h, DTYPE *step_found_h);
}


namespace stepHighDim {
// Initialize CUDA and allocate memory
extern "C" void stepInitialization_HighDim(bool _all_crd, int _dst_func, int _K, int _dim, int _query_number, int step_point_arr_size, std::string _out_file);

// Deallocate memory in GPU
extern "C" void stepDeinitialization_HighDim();

// First compute distances with Sgemm, then perform STEP and skip the distance calculation
// Not using k-means, averagely and randomly split the references (step_ptr_d is unnecessary)
// step_centroid_h and step_rad_h should be nullptr
extern "C" float stepKNN_HighDim(DTYPE *query_points_h, FP_GPU *step_centroid_h, FP_GPU *step_rad_h,
    DTYPE *ref_points_h, DTYPE *step_found_h);
}

#endif // STEP_H