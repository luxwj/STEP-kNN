// This script is modified based on the Gaertner's algorithm
//    Copright (C) 1999-2021, Bernd Gaertner
//    November 12, 2021

#include <cassert>
#include <algorithm>
#include <list>
#include <ctime>
#include <limits>
#include "matBasic_real.hpp"    // computing matrix inversion
#include "../parameters.h"

namespace Miniball {

  // When using angular distance, sqr_r stores the degree instead of square of radius


  // Class Declaration
  // =================

  class Miniball {
  private:

    // types
    // The iterator to go through the support points
    typedef typename std::list<FP_GPU*>::iterator                   Sit;

    // data members...
    const int d;        // dimension
    const int f_thres;  // forced points threshold, d+1 for L2 ditance, d for angular distance
    FP_GPU *ap;         // all input points, [xyz xyz xyz ...], normalized when using angular distance
    const int pnt_cnt;  // number of input points
    const int dst_func; // distance function
    double time;                    

    //...for the algorithms
    std::list<FP_GPU*> L;     // support points          
    Sit support_end;                        
    int fsize;   // number of forced points                                   
    int ssize;   // number of support points                               

    // ...for the ball updates
    FP_GPU* current_c;                         
    FP_GPU  current_sqr_r;                      
    FP_GPU** c;     // size = f_thres * d, updated itertively, c[iter+1] = foo(c[iter])
    FP_GPU* sqr_r;  // size = f_thres, updated itertively, sqr_r[iter+1] = foo(sqr_r[iter])
 
    // helper arrays
    FP_GPU* z;    // size = f_thres, updated itertively, z[iter+1] = foo(z[iter])
    FP_GPU* q0;   // size = d, storing a point. Used for computing vector v, Qi = qi - q0
    FP_GPU** v;   // size = f_thres * d, v[i] = Qi^T * Qi
    FP_GPU** a;   // size = f_thres * d, this matrix is M_B in the paper?

  public:
    // The iterator type to go through the support points
    typedef typename std::list<FP_GPU*>::const_iterator SupportPointIterator;
  
    // Computes the smallest enclosing ball of the points
    Miniball (int _d, FP_GPU* all_points, int point_count, int _dst_func);

    // POST: returns a pointer to the first element of an array that holds
    //       the d coordinates of the center of the computed ball  
    const FP_GPU* center () const;

    // POST: returns the squared radius of the computed ball  
    FP_GPU squared_radius () const;
 
    // POST: returns the number of support points of the computed ball;
    //       the support points form a minimal set with the same smallest
    //       enclosing ball as the input set; in particular, the support
    //       points are on the boundary of the computed ball, and their
    //       number is at most f_thres
    int nr_support_points () const;
 
    // POST: returns an iterator to the first support point 
    SupportPointIterator support_points_begin () const;

    // POST: returns a past-the-end iterator for the range of support points  
    SupportPointIterator support_points_end () const;

    // POST: returns the time in seconds taken by the constructor call for 
    //       computing the smallest enclosing ball  
    double get_time() const;

    // POST: deletes dynamically allocated arrays
    ~Miniball();

  private:  
    void mtf_mb (Sit n);
    void mtf_move_to_front (Sit j);
    void pivot_mb ();
    void pivot_move_to_front (FP_GPU* j);
    FP_GPU excess (FP_GPU* pit) const;
    void pop ();
    bool push (FP_GPU* pit);
    void create_arrays();
    FP_GPU norm(const FP_GPU *vec) const;
    FP_GPU ang_dst(const FP_GPU *vec1, FP_GPU vec1_norm, const FP_GPU *vec2, FP_GPU vec2_norm) const;
    void norm_ap();
    void delete_arrays();
  };

  // Class Definition
  // ================
  Miniball::Miniball (int _d, FP_GPU* all_points, int point_count, int _dst_func) 
    : d (_d), 
      dst_func (_dst_func),
      f_thres (_d + (dst_func == L2_DST)),
      ap (all_points),
      pnt_cnt (point_count),
      time (clock()),
      L(), 
      support_end (L.begin()), 
      fsize(0), 
      ssize(0), 
      current_c (NULL), 
      current_sqr_r (FP_GPU(-1)),
      c (NULL),
      sqr_r (NULL),
      q0 (NULL),
      z (NULL),
      v (NULL),
      a (NULL) {
    create_arrays();

    if (dst_func == ANG_DST)
      norm_ap();

    // set initial center
    for (int j=0; j<d; ++j) c[0][j] = 0;
    current_c = c[0];

    // compute miniball
    pivot_mb();

    // update time
    time = (clock() - time) / CLOCKS_PER_SEC;
  }
  
  Miniball::~Miniball() {
    delete_arrays();
  }

  // normalize all input points, only called when using angular distance
  void Miniball::norm_ap() {
    for (int i = 0; i < pnt_cnt; ++i) {
      FP_GPU cur_pnt_norm = norm(ap + i * d);
      for (int j = 0; j < d; ++j)
        ap[i * d + j] /= cur_pnt_norm;
    }
  }

  FP_GPU Miniball::norm(const FP_GPU *vec) const {
    FP_GPU res = 0;
    for (int k = 0; k < d; ++k)
        res += vec[k] * vec[k];
    return sqrt(res);
  }

  FP_GPU Miniball::ang_dst(const FP_GPU *vec1, FP_GPU vec1_norm, const FP_GPU *vec2, FP_GPU vec2_norm) const {
    FP_GPU ans = 1.0, val = 0.0;
    for (int k = 0; k < d; ++k)
        val += vec1[k] * vec2[k];
    val = val / vec1_norm / vec2_norm;
    ans = val < ans ? val : ans;
    return acos(ans);
  }

  void Miniball::create_arrays() {
    c = new FP_GPU*[f_thres]; 
    v = new FP_GPU*[f_thres]; 
    a = new FP_GPU*[f_thres];
    for (int i=0; i<f_thres; ++i) {
      c[i] = new FP_GPU[d];
      v[i] = new FP_GPU[d];
      a[i] = new FP_GPU[d];
    }
    sqr_r = new FP_GPU[f_thres];
    q0 = new FP_GPU[f_thres];
    z = new FP_GPU[f_thres];
  } 

  void Miniball::delete_arrays() {
    delete[] z;
    delete[] q0;
    delete[] sqr_r;
    for (int i=0; i<f_thres; ++i) {
      delete[] a[i];
      delete[] v[i];
      delete[] c[i];
    }
    delete[] a;
    delete[] v;
    delete[] c;
  }

  const FP_GPU* Miniball::center () const {
    return current_c;
  }
 
  FP_GPU Miniball::squared_radius () const {
    return current_sqr_r;
  }

  int Miniball::nr_support_points () const {
    assert (ssize < d+2);
    return ssize;
  } 

  typename Miniball::SupportPointIterator Miniball::support_points_begin () const {
    return L.begin();
  }

  typename Miniball::SupportPointIterator Miniball::support_points_end () const {
    return support_end;
  }

  double Miniball::get_time() const {
    return time;
  }

  void Miniball::mtf_mb (Sit n) {
    // Algorithm 1: mtf_mb (L_{n-1}, B), where L_{n-1} = [L.begin, n)  
    // B: the set of forced points, defining the current ball
    // S: the superset of support points computed by the algorithm
    // --------------------------------------------------------------
    // from B. Gaertner, Fast and Robust Smallest Enclosing Balls, ESA 1999,
    // http://www.inf.ethz.ch/personal/gaertner/texts/own_work/esa99_final.pdf  
  
    //   PRE: B = S  
    assert (fsize == ssize);
   
    support_end = L.begin();
    if ((fsize) == f_thres) return;  
  
    // incremental construction
    for (Sit i = L.begin(); i != n;) {
        // INV: (support_end - L.begin() == |S|-|B|)
        assert (std::distance (L.begin(), support_end) == ssize - fsize);
            
        Sit j = i++; 
        if (excess(*j) > 0)         // if the p^i excesses the current ball, add it to B
          if (push(*j)) {          // B := B + p_i
            mtf_mb (j);            // mtf_mb (L_{i-1}, B + p_i)
            pop();                 // B := B - p_i
            mtf_move_to_front(j);  
          }
      }
    // POST: the range [L.begin(), support_end) stores the set S\B
  }

  void Miniball::mtf_move_to_front (Sit j) {
    if (support_end == j)
      support_end++;
    L.splice (L.begin(), L, j);
  }

  void Miniball::pivot_mb () {
    // Algorithm 2: pivot_mb (L_{n-1}), where L_{n-1} = [L.begin, n)  
    // --------------------------------------------------------------
    // from B. Gaertner, Fast and Robust Smallest Enclosing Balls, ESA 1999,
    // http://www.inf.ethz.ch/personal/gaertner/texts/own_work/esa99_final.pdf  
    const FP_GPU*   cent;
    FP_GPU *        pivot;    // point
    FP_GPU          e, max_e, sqr_r;
    unsigned int loops_without_progress = 0;
    FP_GPU best_sqr_r = current_sqr_r;
    do {
      sqr_r = current_sqr_r;

      pivot = ap;   // the first point
      max_e = 0;
      for (int p_idx = 0; p_idx < pnt_cnt; ++p_idx) {
        FP_GPU *cur_pnt = ap + p_idx * d;
        e = -sqr_r;
        cent = current_c;
        if (dst_func == L2_DST) {
          for (int j=0; j<d; ++j) {
            FP_GPU val = cur_pnt[j] - cent[j];
            e += val * val;
          }
        } else if (dst_func == ANG_DST) {
          FP_GPU cur_pnt_norm = 1, cent_norm = norm(cent);
          e += ang_dst(cur_pnt, cur_pnt_norm, cent, cent_norm);
        }

        if (e > max_e) {
          max_e = e;
          pivot = ap + p_idx * d;
        }
      }

      // printf("max_e = %g\n", max_e);    // debug
      // printf("pivot = (%g, %g)\n", *pivot, *(pivot + 1));
      if (sqr_r < 0 || max_e > 0) {
        // check if the pivot is already contained in the support set
        if (std::find(L.begin(), support_end, pivot) == support_end) {
          assert (fsize == 0);
          if (push (pivot)) {
            mtf_mb(support_end);
            pop();
            pivot_move_to_front(pivot);
          }
        }
      }
      // printf("best_sqr_r = %g, current_sqr_r = %g\n", best_sqr_r, current_sqr_r);    // debug
      if (best_sqr_r < current_sqr_r) {
	      best_sqr_r = current_sqr_r;
        loops_without_progress = 0;
      } else
        ++loops_without_progress;
    } while (loops_without_progress < 2);

    // debug, print all distances
    // for (int pnt_idx = 0; pnt_idx < pnt_cnt; ++pnt_idx) {
    //     const FP_GPU *final_cent = center();
    //     const FP_GPU final_rad = squared_radius();
    //     FP_GPU cur_pnt_norm = 1, cent_norm = norm(final_cent);
    //     FP_GPU *cur_pnt = ap + pnt_idx * d;
    //     FP_GPU dst = ang_dst(cur_pnt, cur_pnt_norm, final_cent, cent_norm);
    //     if (dst > final_rad * 0.98) {
    //       printf("warning: dst larger than rad\n");
    //       printf("cent = (%g, %g), pnt = (%g, %g)\n", final_cent[0], final_cent[1], cur_pnt[0], cur_pnt[1]);
    //       printf("pnt_idx = %d, dst = %g, rad = %g\n", pnt_idx, dst, final_rad);
    //     }
    // }
  }

  // if L.size() > f_thres, remove L.back()
  void Miniball::pivot_move_to_front (FP_GPU* j) 
  {
    L.push_front(j);
    if (std::distance(L.begin(), support_end) == f_thres+1)
      support_end--;
  }

  // result = DST(cur_pnt, cent) - sqr_r
  inline FP_GPU Miniball::excess (FP_GPU *cur_pnt) const {
    FP_GPU e = -current_sqr_r;
    const FP_GPU* cent = current_c;
    if (dst_func == L2_DST) {
      for (int j=0; j<d; ++j)
        e += (*cur_pnt - *cent) * (*cur_pnt++ - *cent++);
    } else if (dst_func == ANG_DST) {
      FP_GPU cur_pnt_norm = 1, cent_norm = norm(cent);
      e += ang_dst(cur_pnt, cur_pnt_norm, cent, cent_norm);
    }
    return e;
  }

  void Miniball::pop () {
    --fsize;
  }

  bool Miniball::push (FP_GPU *p) {
    int i, j;
    FP_GPU eps = std::numeric_limits<FP_GPU>::epsilon();
    FP_GPU *orig_p = p;   // p is modified when computing
   
    if (fsize==0) {
      for (i=0; i<d; ++i)
	      q0[i] = *p++;
      for (i=0; i<d; ++i)   // when only one point, cent = point, rad = 0
	      c[0][i] = q0[i];
      sqr_r[0] = 0;
    } else {

      if (dst_func == L2_DST) {
        // set v_fsize to Q_fsize, fsize = the index of the end, Q[fsize] = q[fsize] - q[0]
        for (i=0; i<d; ++i)
          v[fsize][i] = *p++ - q0[i];
        
        // compute the a_{fsize,i}, i < fsize
        // question: Here we add a new row to M_B = 2 * Q_B * A^{-1}_B * Q^T_B
        // 2 * Qi * Q[fsize] / z = a new element?
        for (i=1; i<fsize; ++i) {
          a[fsize][i] = 0;
          for (j=0; j<d; ++j)
            a[fsize][i] += v[i][j] * v[fsize][j];   // now v[i] is Q[i]
          a[fsize][i]*=(2/z[i]);
        }
        
        // update v_fsize to Q_fsize-\bar{Q}_fsize
        // \bar{Q} is the projection of Q onto the subspace spanned by the Qi
        // question: \bar{Q_m}_fsize = M_B * Q_m
        for (i=1; i<fsize; ++i) {
          for (j=0; j<d; ++j)
            v[fsize][j] -= a[fsize][i]*v[i][j];
        }
        
        // compute z_fsize, z = 2 * (Q_fsize-\bar{Q}_fsize)^T * (Q_fsize-\bar{Q}_fsize)
        z[fsize]=0;
        for (j=0; j<d; ++j)
          z[fsize] += v[fsize][j] * v[fsize][j];
        z[fsize]*=2;
        
        // reject push if z_fsize too small
        if (z[fsize] < eps * current_sqr_r) {
          return false;
        }
        
        // update c, sqr_r
        p = orig_p;

        // e = (Q - C)^T * (Q - C) - r^2,
        // Q - C = q[fsize] - q[0] - (cent - q[0])
        FP_GPU e = -sqr_r[fsize-1];
        for (i=0; i<d; ++i)   
          e += (*p - c[fsize-1][i]) * (*p++ - c[fsize-1][i]);

        FP_GPU f = e/z[fsize];
        for (i=0; i<d; ++i)
          c[fsize][i] = c[fsize-1][i]+f*v[fsize][i];
        sqr_r[fsize] = sqr_r[fsize-1] + e*f/2; 
      } else if (dst_func == ANG_DST) {
        // read the first fsize points in L
        std::vector<std::vector<FP_GPU>> forced_points(fsize);
        Sit iter;
        for (iter = L.begin(), i = 0; i < fsize; ++iter, ++i) {
          FP_GPU *cur_pnt = *iter;
          for (int k = 0; k < d; ++k)
            forced_points[i].push_back(cur_pnt[k]);
        }

        // A[i][j] = Q_{i+1}^T * Q_{j+1}
        // Qi = qi - q0
        std::vector<std::vector<FP_GPU>> A(fsize);  // matrix A
        for (int row = 0; row < fsize; ++row) {
          for (int col = 0; col < fsize; ++col) {
            FP_GPU val = 0, q_row, q_col;
            for (int k = 0; k < d; ++k) {
              q_row = forced_points[row][k] - q0[k];
              q_col = forced_points[col][k] - q0[k];
              val += q_row * q_col;
            }
            A[row].push_back(val);
          }
        }
        std::vector<std::vector<FP_GPU>> inv_A = inv(A);    // use matBasic_real library
        // Ax = b, x = inv_A * b
        // b[i] = -Qi * q0 = (q0 - qi) * q0
        std::vector<FP_GPU> b(fsize);
        for (int row = 0; row < fsize; ++row) {
          FP_GPU val = 0, q_row;
          for (int k = 0; k < d; ++k) {
            q_row = (q0[k] - forced_points[row][k]) * q0[k];
            val += q_row;
          }
          b[row] = val;
        }
        std::vector<FP_GPU> lambda(fsize);
        FP_GPU lambda0 = 1; // lambda0 = 1 - sum(lambda)
        // lambda = x = inv_A * b
        for (int row = 0; row < fsize; ++row) {
          FP_GPU val = 0;
          for (int col = 0; col < fsize; ++col)
            val += inv_A[row][col] * b[col];
          lambda[row] = val;
          lambda0 -= val;
        }

        // reject push if lambda < 0 or > 1
        for (int idx = 0; idx < fsize; ++idx) {
          if (lambda[idx] < 0 || lambda[idx] > 1)
            return false;
        }

        // cent = sum(lambda[i] * q[i])
        for (int k = 0; k < d; ++k) {
          c[fsize][k] = 0;
          for (int idx = 0; idx < fsize; ++idx) {
            c[fsize][k] += lambda[idx] * forced_points[idx][k];
          }
          c[fsize][k] += lambda0 * q0[k];
        }
        // cos(rad) = q0 * c / (||q0|| * ||c||) 
        FP_GPU c_norm = norm(c[fsize]);
        for (int k = 0; k < d; ++k)
          c[fsize][k] /= c_norm;
        sqr_r[fsize] = 0;
        for (int k = 0; k < d; ++k)
          sqr_r[fsize] += q0[k] * c[fsize][k];
        sqr_r[fsize] = acos(sqr_r[fsize]);
      }

    }
    current_c = c[fsize];
    current_sqr_r = sqr_r[fsize];
    ssize = ++fsize;
    return true;
  }
} // end Namespace Miniball