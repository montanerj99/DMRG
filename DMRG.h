#ifndef DMRG_H
#define DMRG_H


#include <cstdlib>
#include <cstdio>
#include <string>
#include <cmath>
#include <iostream>
#include <fstream>
#include <complex>
#include <array>
#include <vector>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>


//Implements many standard and useful MPS methods, including canonization and DMRG
//Deals with MPSs with constant maximum bond dimension and size

using namespace std;
using Eigen::Tensor;
using Eigen::MatrixXcd;
using Eigen::VectorXcd;

//Global variables
constexpr int D = 6;
constexpr int spin_deg = 2;
constexpr int mps_size = 10;

//function declarations
complex<double> evaluate(const Tensor<complex<double>,4>& mps, const int *config, int center);
VectorXcd get_state_vector(const Tensor<complex<double>,4>& mps, int center);
int min(int a, int b);
int sgn(float a);
complex<double> C(double mag, double theta);
bool isHerm(const MatrixXcd& A);
Tensor<complex<double>,5> make_TFIM_H(double J, double h);
std::array<int,2> get_dims(int site, int center);
Tensor<complex<double>,4> mps_mixed_canon(const Tensor<complex<double>,4>& mps, int site);
Tensor<complex<double>,4> normalize(const Tensor<complex<double>,4>& mps, int center);
complex<double> overlap(const Tensor<complex<double>,4>& mps2, const Tensor<complex<double>,4>& mps, int center);
Tensor<complex<double>,4> move_center(const Tensor<complex<double>,4>& mps, int center, bool move_right);
MatrixXcd couple_index(const Tensor<complex<double>,3>& site, bool move_right, int center, int loc);
complex<double> inner_product(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,5>& mpo, int center);
Tensor<complex<double>,4> opt_site(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center);
Tensor<complex<double>,3> compute_L(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center);
Tensor<complex<double>,3> compute_R(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center);
Tensor<complex<double>,4> iter_ground_state_search(const Tensor<complex<double>,5>& mpo, int* center, double tol = 1e-10, int max_half_sweeps = 40);
int naive_sample(const Tensor<complex<double>,4>& mps, int n, double J, int center);
int MPS_samp_plus_p(const Tensor<complex<double>,4>& omps, int N, float J, int center, bool print_p);
int *get_MPS_samp(const Tensor<complex<double>,4>& mps, int center);
Tensor<complex<double>,1> get_cond_p(const Tensor<complex<double>,4>& mps, int center, const int *config, int len);
int inc_bin_counter(int *x, int size);
int bin_to_int(const int *x, int size);
double two_pt_corr(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,2>& locH, int p1, int p2, int c);
int write_distr(const Tensor<complex<double>,4>& mps, double J, int center);
int write_wf(const Tensor<complex<double>,4>& mps, double J, int center);
Tensor<complex<double>,4> app_loc_O_all(const Tensor<complex<double>,4>& mps, int c, const Tensor<complex<double>,2>& O);
int check_canon(const Tensor<complex<double>,4>& mps, int center);
int RBM_ovlp(const Tensor<complex<double>,4>& mps, int c, float J, int n, int run, int N);


#endif









// header file used to compile DMRG.cpp, what's left is to compile DMRG.h




// #ifndef DMRG_H
// #define DMRG_H


// #include <cstdlib>
// #include <cstdio>
// #include <cstring>
// #include <string>
// #include <sstream>
// #include <cmath>
// #include <iostream>
// #include <Eigen/Dense>
// #include <unsupported/Eigen/CXX11/Tensor>
// #include <iostream>
// #include <fstream>
// #include <complex>

// using namespace std;
// using Eigen::Tensor;
// using Eigen::MatrixXcd;
// using Eigen::VectorXcd;

// //Global variables   
// const int D = {4};
// const int spin_deg = {2};
// const int mps_size = {6};

// //function declarations
// complex<double> evaluate(const Tensor<complex<double>,4>& mps, int *config, int center);
// VectorXcd get_state_vector(const Tensor<complex<double>,4>& mps, int center);
// int min(int a, int b);
// int sgn(float a);
// complex<double> C(double mag, double theta);
// bool isHerm(MatrixXcd A);
// Tensor<complex<double>,5> make_TFIM_H(double J, double h);
// int *get_dims(int site, int center);
// Tensor<complex<double>,4> mps_mixed_canon(const Tensor<complex<double>,4>& mps, int site);
// Tensor<complex<double>,4> t_adjoint(const Tensor<complex<double>,4>& mps, int center);
// MatrixXcd get_adj_bond_matr(const Tensor<complex<double>,4>& adj, int site, int phys_index, int *dims);
// Tensor<complex<double>,2> get_adj_bond_matr_t(const Tensor<complex<double>,4>& adj, int site, int phys_index, int *dims);
// MatrixXcd get_bond_matr(const Tensor<complex<double>,4>& mps, int site, int phys_index, int *dims);
// Tensor<complex<double>,2> get_bond_matr_t(const Tensor<complex<double>,4>& mps, int site, int phys_index, int *dims);
// Tensor<complex<double>,4> normalize(const Tensor<complex<double>,4>& mps, int center);
// complex<double> overlap(const Tensor<complex<double>,4>& mps2, const Tensor<complex<double>,4>& mps, int center);
// Tensor<complex<double>,4> move_center(const Tensor<complex<double>,4>& mps, int center, bool move_right);
// MatrixXcd couple_index(const Tensor<complex<double>,3>& site, bool move_right, int center, int loc);
// complex<double> inner_product(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,5> mpo, int center);
// Tensor<complex<double>,4> opt_site(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4> mps, int center);
// Tensor<complex<double>,3> compute_L(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,4>& adj, int center);
// Tensor<complex<double>,3> compute_R(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,4>& adj, int center);
// Tensor<complex<double>,4> iter_ground_state_search(const Tensor<complex<double>,5>& mpo, int* center);
// int naive_sample(const Tensor<complex<double>,4>& mps, int n, double J, int center);
// //int MH_samp(const Tensor<complex<double>,4>& mps, int n, double J, int center, int run);
// //int MPS_samp(const Tensor<complex<double>,4>& omps, int N, double J, int center);
// int MPS_samp_plus_p(const Tensor<complex<double>,4>& omps, int N, float J, int center, bool print_p);
// int *get_MPS_samp(const Tensor<complex<double>,4>& mps, int center);
// Tensor<complex<double>,1> get_cond_p(const Tensor<complex<double>,4>& mps, int center, int *config, int len);
// //double test_norm(const Tensor<complex<double>,4>& mps, int center);
// int inc_bin_counter(int *x, int size);
// int bin_to_int(int *x, int size);
// double two_pt_corr(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,2>& locH, int p1, int p2, int c);
// int write_distr(Tensor<complex<double>,4> mps, double J, int center);
// int write_wf(Tensor<complex<double>,4> mps, double J, int center);
// //Tensor<complex<double>,4> createMPS(const Tensor<complex<double>,mps_size>& coef);
// Tensor<complex<double>,4> app_loc_O_all(const Tensor<complex<double>,4>& mps, int c, const Tensor<complex<double>,2>& O);
// int check_canon(Tensor<complex<double>,4> mps, int center);
// int RBM_ovlp(const Tensor<complex<double>,4>& mps, int c, float J, int n, int run, int N);


// #endif