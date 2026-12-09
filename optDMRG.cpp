#include "DMRG.h"

/*
  Performance-oriented implementation of the functions declared in DMRG.h.
  Drop-in replacement for DMRG.cpp (compile one or the other, not both).

  Main differences from DMRG.cpp:
    - get_dims returns std::array by value (no heap allocation / leaks)
    - bond matrices are read through zero-copy strided Eigen::Maps
    - left/right environments are cached during the DMRG sweep and updated
      one site at a time (O(N) per sweep instead of O(N^2))
    - the local eigenproblem is solved with a matrix-free Lanczos solver
      instead of building and fully diagonalizing the dense effective H
    - centers are moved in place on a per-site representation, with BDCSVD
    - no t_adjoint copies inside overlap / sampling / inner products
    - Hermiticity checks only run when compiled with -DDMRG_DEBUG
*/

using cd = complex<double>;
using T2 = Tensor<cd,2>;
using T3 = Tensor<cd,3>;
using T4 = Tensor<cd,4>;
using T5 = Tensor<cd,5>;
using IP = Eigen::IndexPair<int>;
using Sites = std::vector<T3>;
using BondMap = Eigen::Map<const MatrixXcd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;


// ===================================================================================
// INTERNAL HELPERS (file-local)
// ===================================================================================
namespace {

  // min(spin_deg^n, D) without overflow
  int capped_pow(int n){
    long long p = 1;
    for(int i=0; i<n && p<D; i++){ p *= spin_deg; }
    return (int)std::min<long long>(p, D);
  }

  // zero-copy view of the bond matrix A^{phys}(rows x cols) of a site inside the padded rank-4 tensor
  BondMap bond_map(const T4& mps, int site, int phys, int rows, int cols){
    const Eigen::Index n0 = mps.dimension(0), n1 = mps.dimension(1), n2 = mps.dimension(2);
    const cd* base = mps.data() + site + n0*n1*n2*phys;
    return BondMap(base, rows, cols, Eigen::Stride<Eigen::Dynamic,Eigen::Dynamic>(n0*n1, n0));
  }

  // copies site tensor (rows, cols, phys) out of the padded mps
  T3 get_site(const T4& mps, int site, int center){
    std::array<int,2> d = get_dims(site, center);
    Eigen::array<Eigen::Index,3> off = {0,0,0};
    Eigen::array<Eigen::Index,3> ext = {d[0], d[1], spin_deg};
    T3 s = mps.chip(site,0).slice(off, ext);
    return s;
  }

  // unpack padded mps into a list of site tensors with their true dimensions
  Sites unpack(const T4& mps, int center){
    Sites s(mps_size);
    for(int i=0; i<mps_size; i++){ s[i] = get_site(mps, i, center); }
    return s;
  }

  // pack site tensors back into zero-padded (mps_size, D, D, spin_deg) tensor
  T4 pack(const Sites& s){
    T4 ret(mps_size, D, D, spin_deg);
    ret.setZero();
    for(int i=0; i<mps_size; i++){
      Eigen::array<Eigen::Index,3> off = {0,0,0};
      Eigen::array<Eigen::Index,3> ext = {s[i].dimension(0), s[i].dimension(1), spin_deg};
      ret.chip(i,0).slice(off, ext) = s[i];
    }
    return ret;
  }

  MatrixXcd as_matrix(const T3& t, Eigen::Index rows, Eigen::Index cols){
    return Eigen::Map<const MatrixXcd>(t.data(), rows, cols);
  }

  T3 as_tensor(const MatrixXcd& m, Eigen::Index d0, Eigen::Index d1, Eigen::Index d2){
    T3 t(d0, d1, d2);
    Eigen::Map<MatrixXcd>(t.data(), m.rows(), m.cols()) = m;
    return t;
  }

  /*
    Moves canonization center from site c to c+1, in place on the site list
    site c becomes left-canonical (U), S*V is absorbed into site c+1
  */
  void shift_right(Sites& s, int c){
    const Eigen::Index dl = s[c].dimension(0), dr = s[c].dimension(1);
    Eigen::array<int,3> perm = {0,2,1};
    T3 a = s[c].shuffle(perm);                                   //(dl, phys, dr)
    MatrixXcd M = as_matrix(a, dl*spin_deg, dr);                 //rows: left + dl*phys
    Eigen::BDCSVD<MatrixXcd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::Index r = svd.singularValues().size();
    MatrixXcd SV = svd.singularValues().cast<cd>().asDiagonal() * svd.matrixV().adjoint();   //(r, dr)

    T3 u = as_tensor(svd.matrixU(), dl, spin_deg, r);
    s[c] = u.shuffle(perm);                                      //(dl, r, phys)

    const Eigen::Index nr = s[c+1].dimension(1);
    MatrixXcd next = as_matrix(s[c+1], dr, nr*spin_deg);
    s[c+1] = as_tensor(SV*next, r, nr, spin_deg);
  }

  /*
    Moves canonization center from site c to c-1, in place on the site list
    site c becomes right-canonical (V^dag), U*S is absorbed into site c-1
  */
  void shift_left(Sites& s, int c){
    const Eigen::Index dl = s[c].dimension(0), dr = s[c].dimension(1);
    MatrixXcd M = as_matrix(s[c], dl, dr*spin_deg);              //cols: right + dr*phys
    Eigen::BDCSVD<MatrixXcd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::Index r = svd.singularValues().size();
    MatrixXcd US = svd.matrixU() * svd.singularValues().cast<cd>().asDiagonal();             //(dl, r)

    s[c] = as_tensor(svd.matrixV().adjoint(), r, dr, spin_deg);

    Eigen::array<int,3> perm = {0,2,1};
    const Eigen::Index pl = s[c-1].dimension(0);
    T3 p = s[c-1].shuffle(perm);                                 //(pl, phys, dl)
    MatrixXcd P = as_matrix(p, pl*spin_deg, dl) * US;            //(pl*phys, r)
    T3 np = as_tensor(P, pl, spin_deg, r);
    s[c-1] = np.shuffle(perm);                                   //(pl, r, phys)
  }

  // moves center of site list from c to target
  void shift_to(Sites& s, int c, int target){
    while(c < target){ shift_right(s, c); c++; }
    while(c > target){ shift_left(s, c); c--; }
  }

  // MPO tensor at a site, (Dw_left, Dw_right, s, s'), edge sites use row/col 0 only
  T4 get_W(const T5& mpo, int site){
    const Eigen::Index Dw = mpo.dimension(1);
    Eigen::array<Eigen::Index,4> off = {0,0,0,0};
    Eigen::array<Eigen::Index,4> ext = {site == 0 ? 1 : Dw, site == mps_size-1 ? 1 : Dw, spin_deg, spin_deg};
    T4 W = mpo.chip(site,0).slice(off, ext);
    return W;
  }

  T3 trivial_env(){
    T3 e(1,1,1);
    e(0,0,0) = cd(1,0);
    return e;
  }

  /*
    Adds site A to a left environment L (bra, b, ket) -> new L (bra', b', ket')
  */
  T3 extend_L(const T3& L, const T3& A, const T4& W){
    Eigen::array<IP,1> c1 = {IP(2,0)};
    Eigen::array<IP,2> c2 = {IP(1,0), IP(3,3)};
    Eigen::array<IP,2> c3 = {IP(0,0), IP(2,3)};
    Eigen::array<int,3> perm = {0,2,1};
    T4 t1 = L.contract(A, c1);                       //(bra, b, ket', s')
    T4 t2 = t1.contract(W, c2);                      //(bra, ket', b', s)
    T3 Ac = A.conjugate();
    T3 t3 = Ac.contract(t2, c3);                     //(bra', ket', b')
    T3 ret = t3.shuffle(perm);                       //(bra', b', ket')
    return ret;
  }

  /*
    Adds site A to a right environment R (bra, b, ket) -> new R (bra', b', ket')
  */
  T3 extend_R(const T3& R, const T3& A, const T4& W){
    Eigen::array<IP,1> c1 = {IP(1,2)};
    Eigen::array<IP,2> c2 = {IP(3,1), IP(1,3)};
    Eigen::array<IP,2> c3 = {IP(1,1), IP(2,3)};
    Eigen::array<int,3> perm = {0,2,1};
    T4 t1 = A.contract(R, c1);                       //(ket', s', bra, b)
    T4 t2 = t1.contract(W, c2);                      //(ket', bra, b', s)
    T3 Ac = A.conjugate();
    T3 t3 = Ac.contract(t2, c3);                     //(bra', ket', b')
    T3 ret = t3.shuffle(perm);                       //(bra', b', ket')
    return ret;
  }

  /*
    Matrix-free application of the effective single-site Hamiltonian
    y(a,c,s) = sum L(a,b,a') W(b,b',s,s') x(a',c',s') R(c,b',c')
  */
  void apply_Heff(const T3& L, const T4& W, const T3& R, const cd* in, cd* out,
                  Eigen::Index d0, Eigen::Index d1){
    Eigen::TensorMap<const T3> x(in, d0, d1, spin_deg);
    Eigen::array<IP,1> c1 = {IP(2,0)};
    Eigen::array<IP,2> c2 = {IP(1,0), IP(3,3)};
    Eigen::array<IP,2> c3 = {IP(1,2), IP(2,1)};
    Eigen::array<int,3> perm = {0,2,1};
    T4 t1 = L.contract(x, c1);                       //(a, b, c', s')
    T4 t2 = t1.contract(W, c2);                      //(a, c', b', s)
    T3 t3 = t2.contract(R, c3);                      //(a, s, c)
    Eigen::TensorMap<T3> y(out, d0, d1, spin_deg);
    y = t3.shuffle(perm);                            //(a, c, s)
  }

  /*
    Lanczos with full reorthogonalization and restarts, for the lowest eigenpair of a Hermitian operator.
    x: starting vector on input, normalized ground state on output. Returns the eigenvalue.
  */
  template<class Op>
  double lanczos_ground(const Op& H, VectorXcd& x, double tol = 1e-12, int max_krylov = 40, int max_restarts = 50){

    const Eigen::Index n = x.size();
    if(x.norm() < 1e-14){ x.setRandom(); }
    x.normalize();

    double E = 0;
    VectorXcd w(n);
    for(int restart=0; restart<max_restarts; restart++){

      const Eigen::Index m = std::min<Eigen::Index>(n, max_krylov);
      MatrixXcd V(n, m);
      std::vector<double> alpha, beta;
      V.col(0) = x;
      Eigen::Index k = 0;

      while(true){
        H(V.col(k), w);
        alpha.push_back(real(V.col(k).dot(w)));
        //full reorthogonalization (twice is enough)
        for(int pass=0; pass<2; pass++){
          w -= V.leftCols(k+1) * (V.leftCols(k+1).adjoint() * w);
        }
        k++;
        double b = w.norm();
        if(k == m || b < 1e-13){ break; }
        beta.push_back(b);
        V.col(k) = w / b;
      }

      //diagonalize the tridiagonal Krylov matrix
      Eigen::MatrixXd T = Eigen::MatrixXd::Zero(k, k);
      for(Eigen::Index i=0; i<k; i++){
        T(i,i) = alpha[i];
        if(i+1 < k){ T(i,i+1) = beta[i]; T(i+1,i) = beta[i]; }
      }
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(T);
      E = es.eigenvalues()(0);
      x = V.leftCols(k) * es.eigenvectors().col(0).cast<cd>();
      x.normalize();

      //residual check
      H(x, w);
      double res = (w - E*x).norm();
      if(res < tol*std::max(1.0, std::abs(E)) || k == n){ break; }
    }
    return E;
  }

  /*
    Optimizes site tensor A given its environments, returns the local energy
  */
  double optimize_site(const T3& L, const T4& W, const T3& R, T3& A){
    const Eigen::Index d0 = A.dimension(0), d1 = A.dimension(1);
    VectorXcd x = Eigen::Map<const VectorXcd>(A.data(), A.size());
    auto H = [&](const auto& in, VectorXcd& out){
      VectorXcd tmp = in;                                 //contiguous copy of the input column
      out.resize(tmp.size());
      apply_Heff(L, W, R, tmp.data(), out.data(), d0, d1);
    };
    double E = lanczos_ground(H, x);
    Eigen::Map<VectorXcd>(A.data(), A.size()) = x;
    return E;
  }

  // <A|Heff|A> for a given site tensor
  cd expect_site(const T3& L, const T4& W, const T3& R, const T3& A){
    VectorXcd y(A.size());
    apply_Heff(L, W, R, A.data(), y.data(), A.dimension(0), A.dimension(1));
    return Eigen::Map<const VectorXcd>(A.data(), A.size()).dot(y);
  }

  int sample_index(const double* p, double tot){
    double r = tot*((double)rand())/((double)RAND_MAX + 1.0);
    double acc = 0;
    for(int k=0; k<spin_deg-1; k++){
      acc += p[k];
      if(r < acc){ return k; }
    }
    return spin_deg-1;
  }

  string J_label(float J){
    if(J == 0 || J == 1 || J == 2){
      return to_string((int)J);
    }
    return to_string(J).substr(0,3);
  }

  // J for file names: integers as "1", otherwise without trailing zeros, e.g. "0.2", "-1.25"
  string J_name(float J){
    if(J == std::floor(J)){
      return to_string((long long)J);
    }
    string s = to_string(J);                          //fixed, 6 decimals: "0.200000"
    s.erase(s.find_last_not_of('0') + 1);             //"0.2"
    if(s.back() == '.'){ s.pop_back(); }
    return s;
  }
}


// ===================================================================================
// FUNCTION DEFINITIONS
// ===================================================================================

/*
  Evaluate an mps for a given physical configuration
  mps is in canonical form with center passed as input
*/
complex<double> evaluate(const Tensor<complex<double>,4>& mps, const int *config, int center){

  std::array<int,2> dims = get_dims(0, center);
  Eigen::RowVectorXcd prev = bond_map(mps, 0, config[0], dims[0], dims[1]);

  for(int i=1; i<mps_size; i++){
    dims = get_dims(i, center);
    Eigen::RowVectorXcd prod = prev * bond_map(mps, i, config[i], dims[0], dims[1]);
    prev.swap(prod);
  }
  return prev(0);
}

/*
  Returns state vector of mps, index = sum_j config[j]*spin_deg^j
  Built by successive contraction (one pass), not by evaluating every configuration
*/
VectorXcd get_state_vector(const Tensor<complex<double>,4>& mps, int center){

  MatrixXcd M = MatrixXcd::Ones(1,1);                //(partial configs, right bond)

  for(int i=0; i<mps_size; i++){
    std::array<int,2> dims = get_dims(i, center);
    const Eigen::Index rows = M.rows();
    MatrixXcd next(rows*spin_deg, dims[1]);
    for(int k=0; k<spin_deg; k++){
      next.middleRows(k*rows, rows).noalias() = M * bond_map(mps, i, k, dims[0], dims[1]);
    }
    M.swap(next);
  }
  return M.col(0);
}

/*
  Helper function for get_dims to return min of two ints
*/
int min(int a, int b){
  if(a >= b){return b;}
  else{return a;}
}

/*
  Implements sign function returning -1, 0, or 1 given a float
*/
int sgn(float a){
  if(a > 0){return 1;}
  if(a < 0){return -1;}
  else{return 0;}
}

/*
  creates instance of complex<double> given magnitude and arg of of the complex number
*/
complex<double> C(double mag, double theta){
  return std::polar(mag, theta);
}

/*
  Helper function which returns a bool indicating whether matrix A with complex entries is Hermitian
*/
bool isHerm(const MatrixXcd& A){
  return (A - A.adjoint()).norm() <= A.norm()*1e-12;
}

/*
  Creates MPO of the transverse field Ising model Hamiltonian
  H = J\sum_i Z_iZ_{i+1} + h\sum_i X_i
*/
Tensor<complex<double>,5> make_TFIM_H(double J, double h){

    Tensor<complex<double>,5> TFIM(mps_size,3,3,spin_deg,spin_deg);
    TFIM.setZero();
    for(int i=0; i<mps_size; i++){
        if(i == 0){
            TFIM(i,0,0,0,1) = C(h,0);
            TFIM(i,0,0,1,0) = C(h,0);
            TFIM(i,0,1,0,0) = C(J,0);
            TFIM(i,0,1,1,1) = C(-J,0);
            TFIM(i,0,2,0,0) = C(1,0);
            TFIM(i,0,2,1,1) = C(1,0);
        }
        else if(i == mps_size-1){
            TFIM(i,0,0,0,0) = C(1,0);
            TFIM(i,0,0,1,1) = C(1,0);
            TFIM(i,1,0,0,0) = C(1,0);
            TFIM(i,1,0,1,1) = C(-1,0);
            TFIM(i,2,0,0,1) = C(h,0);
            TFIM(i,2,0,1,0) = C(h,0);
        }
        else{
            TFIM(i,0,0,0,0) = C(1,0);
            TFIM(i,0,0,1,1) = C(1,0);
            TFIM(i,1,0,0,0) = C(1,0);
            TFIM(i,1,0,1,1) = C(-1,0);
            TFIM(i,2,0,0,1) = C(h,0);
            TFIM(i,2,0,1,0) = C(h,0);
            TFIM(i,2,1,0,0) = C(J,0);
            TFIM(i,2,1,1,1) = C(-J,0);
            TFIM(i,2,2,0,0) = C(1,0);
            TFIM(i,2,2,1,1) = C(1,0);
        }
    }
    return TFIM;
}

/*
  Returns the dimensions {# rows, # cols} of a bond matrix at given site in a mixed-canonized mps
  use center = -1 if mps is uncanonized
  returns {-1,-1} for an invalid site
*/
std::array<int,2> get_dims(int site, int center){

  if(site >= mps_size || site < 0){
    return {-1,-1};
  }

  //if uncanonized, trivial dimensions
  if(center == -1){
    return {site == 0 ? 1 : D, site == mps_size-1 ? 1 : D};
  }

  //canonized: bond dimension is min(d^(sites to the left), d^(sites to the right), D)
  return {std::min(capped_pow(site), capped_pow(mps_size-site)),
          std::min(capped_pow(site+1), capped_pow(mps_size-site-1))};
}



/*
  Normalizes an input mps canonized at center
  input center = -1 if mps is uncanonized
*/
Tensor<complex<double>,4> normalize(const Tensor<complex<double>,4>& mps, int center){

  complex<double> mag = overlap(mps,mps,center);

  if(abs(imag(mag)) > 1e-10*abs(mag)){
    printf("Non-real overlap of state with itself in normalize()\n");
  }

  T4 ret = mps;
  if(center == -1){
    ret = ret * cd(1.0/pow(abs(mag),1.0/(2*mps_size)), 0);
  }
  else{
    ret.chip(center,0) = ret.chip(center,0) * cd(1.0/sqrt(abs(mag)), 0);
  }
  return ret;
}

/*
  Returns the inner product <mps2|mps> of two mps
  Adjoint is taken on the first argument
  the mps are both in canonical form with the same center
  input center = -1 if mps are uncanonized
*/
complex<double> overlap(const Tensor<complex<double>,4>& mps2, const Tensor<complex<double>,4>& mps, int center){

  MatrixXcd E = MatrixXcd::Ones(1,1);         //(bra bond, ket bond)

  for(int i=0; i<mps_size; i++){
    std::array<int,2> dims = get_dims(i, center);
    MatrixXcd next = MatrixXcd::Zero(dims[1], dims[1]);
    for(int k=0; k<spin_deg; k++){
      BondMap A = bond_map(mps, i, k, dims[0], dims[1]);
      BondMap B = bond_map(mps2, i, k, dims[0], dims[1]);
      next.noalias() += B.adjoint() * (E * A);
    }
    E.swap(next);

#ifdef DMRG_DEBUG
    if(&mps == &mps2 && !isHerm(E)){
      printf("Transfer matrix is not Hermitian!! i = %d\n",i);
    }
#endif
  }
  return E(0,0);
}

/*
  Puts input (uncanonized) mps in mixed canonical form around input site index
*/
Tensor<complex<double>,4> mps_mixed_canon(const Tensor<complex<double>,4>& mps, int center){

  Sites s = unpack(mps, -1);

  //left sweep: rank of each bond capped by the number of states to its left
  for(int i=0; i<mps_size-1; i++){
    shift_right(s, i);
  }
  //right sweep: rank also capped by states to the right, giving canonical dims everywhere
  for(int i=mps_size-1; i>0; i--){
    shift_left(s, i);
  }
  //everything right-canonical about site 0, move center to requested site
  shift_to(s, 0, center);

  return pack(s);
}

/*
  Couples physical index with row/col indices if moving right/left
  location of site and center of mps needed for bond dimensions
*/
MatrixXcd couple_index(const Tensor<complex<double>,3>& site, bool move_right, int center, int loc){

  MatrixXcd ret;
  std::array<int,2> dims = get_dims(loc,center);

  //couple with row index
  if(move_right == true){
    ret.resize(dims[0]*spin_deg,dims[1]);
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          ret(dims[0]*k + i, j) = site(i,j,k);
        }
      }
    }
  }
  //couple with col index
  else{
    ret.resize(dims[0],dims[1]*spin_deg);
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          ret(i,dims[1]*k + j) = site(i,j,k);
        }
      }
    }
  }

  return ret;
}

/*
  returns the expectation value of an mpo in a canonized mps
  <psi|O|psi>
*/
complex<double> inner_product(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,5>& mpo, int center){

  T3 L = compute_L(mpo, mps, center);
  T3 R = compute_R(mpo, mps, center);
  return expect_site(L, get_W(mpo, center), R, get_site(mps, center, center));
}

/*
  Moves the center of a canonized mps left/right
*/
Tensor<complex<double>,4> move_center(const Tensor<complex<double>,4>& mps, int center, bool move_right){

  //validate input
  if( (center < 0) || (center > mps_size-1) || (center == 0 && move_right == false) || (center == mps_size-1 && move_right == true)){
    printf("Invalid input combination to move_center()\n");
    T4 ret(mps_size,D,D,spin_deg);
    ret.setZero();
    return ret;
  }

  Sites s = unpack(mps, center);
  if(move_right){ shift_right(s, center); }
  else{ shift_left(s, center); }
  return pack(s);
}

/*
  Returns mps with optimized center site given an mpo
  mps in canonical form about index center
*/
Tensor<complex<double>,4> opt_site(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center){

  T3 L = compute_L(mpo, mps, center);
  T3 R = compute_R(mpo, mps, center);
  T3 A = get_site(mps, center, center);

  optimize_site(L, get_W(mpo, center), R, A);

  T4 ret = mps;
  Eigen::array<Eigen::Index,3> off = {0,0,0};
  Eigen::array<Eigen::Index,3> ext = {A.dimension(0), A.dimension(1), spin_deg};
  ret.chip(center,0).slice(off, ext) = A;
  return ret;
}

/*
  Left block: contraction of <psi|H|psi> over sites 0..center-1, indices (bra, mpo, ket)
*/
Tensor<complex<double>,3> compute_L(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center){

  T3 L = trivial_env();
  if(center < 0 || center > mps_size-1){
    printf("Invalid center given\n");
    return L;
  }
  for(int i=0; i<center; i++){
    L = extend_L(L, get_site(mps, i, center), get_W(mpo, i));
  }
  return L;
}

/*
  Right block: contraction of <psi|H|psi> over sites center+1..mps_size-1, indices (bra, mpo, ket)
*/
Tensor<complex<double>,3> compute_R(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, int center){

  T3 R = trivial_env();
  if(center < 0 || center > mps_size-1){
    printf("Invalid center given\n");
    return R;
  }
  for(int i=mps_size-1; i>center; i--){
    R = extend_R(R, get_site(mps, i, center), get_W(mpo, i));
  }
  return R;
}

/*
  Takes an mpo and returns the ground state in canonized, normalized MPS (single-site DMRG)
  center argument is set to the center of the returned mps
  stops when the energy changes by less than tol (relative) over a half sweep, or after max_half_sweeps
*/
Tensor<complex<double>,4> iter_ground_state_search(const Tensor<complex<double>,5>& mpo, int* center, double tol, int max_half_sweeps){

  T4 init(mps_size,D,D,spin_deg);
  init.setRandom();

  //make mps right canonized about site 0, normalized
  init = mps_mixed_canon(init,0);
  init = normalize(init,0);
  Sites s = unpack(init, 0);

  //MPO site tensors and cached environments
  std::vector<T4> W(mps_size);
  for(int i=0; i<mps_size; i++){ W[i] = get_W(mpo, i); }

  std::vector<T3> Ls(mps_size), Rs(mps_size);
  Ls[0] = trivial_env();
  Rs[mps_size-1] = trivial_env();
  for(int i=mps_size-1; i>0; i--){
    Rs[i-1] = extend_R(Rs[i], s[i], W[i]);
  }

  cd E0 = expect_site(Ls[0], W[0], Rs[0], s[0]);
  printf("E before starting: %f + i%f\n", real(E0), imag(E0));

  double E = optimize_site(Ls[0], W[0], Rs[0], s[0]);
  double E_prev = E;
  int c = 0;
  bool move_right = true;
  int sweeps = 0;

  for(sweeps=1; sweeps<=max_half_sweeps; sweeps++){

    if(move_right){
      for(; c<mps_size-1; c++){
        shift_right(s, c);
        Ls[c+1] = extend_L(Ls[c], s[c], W[c]);
        E = optimize_site(Ls[c+1], W[c+1], Rs[c+1], s[c+1]);
      }
    }
    else{
      for(; c>0; c--){
        shift_left(s, c);
        Rs[c-1] = extend_R(Rs[c], s[c], W[c]);
        E = optimize_site(Ls[c-1], W[c-1], Rs[c-1], s[c-1]);
      }
    }
    move_right = !move_right;

    if(std::abs(E_prev - E) < tol*std::max(1.0, std::abs(E))){
      break;
    }
    E_prev = E;
  }

  printf("Ground state energy: %.12f after %d half sweeps\n", E, std::min(sweeps, max_half_sweeps));
  *center = c;
  return pack(s);
}

/*
  Samples from the state distribution by rejection sampling, stores n generated samples in a text file
  J indicates coefficient in source TFIM Hamiltonian
*/
int naive_sample(const Tensor<complex<double>,4>& mps, int n, double J, int center){

  std::vector<int> config(mps_size);

  string fname = to_string(n)+"_"+to_string(J)+".txt";
  ofstream file (fname);
  int N = 0;
  printf("Generating %d Samples:\n",n);

  while(N < n){

    //generate random configuration
    for(int i=0; i<mps_size; i++){
      config[i] = rand()%spin_deg;
    }

    double p = norm(evaluate(mps, config.data(), center));
    double r = ((double)rand())/RAND_MAX;

    if(p > r){
      for(int i=0; i<mps_size; i++){
        file << config[i];
      }
      file << "\n";
      N++;
      if(N%5000 == 0){
        printf("Sample %d Accepted\n",N);
      }
    }
  }

  return 0;
}

/*
  performs efficient sampling by conditionally selecting each site configuration given the previously selected ones
  also writes configuration's corresponding amplitude in same line, to calculate overlap
  N - number of generated samples
  J - coefficient in Hamiltonian (for file labeling)
  center - center of mps which will be moved throughout sampling
  print_p - indicates whether the amplitude of the sample should also be recorded
*/
int MPS_samp_plus_p(const Tensor<complex<double>,4>& omps, int N, float J, int center, bool print_p){

  string sJ = J_name(J);
  string fname;
  if(print_p){
    fname = to_string(mps_size)+"Samp+PData/"+sJ+"_plus_p.dat";
  }
  else{
    fname = "Training Samples/"+to_string(mps_size)+"TFIM/"+to_string(N)+"_"+sJ+".dat";
  }
  ofstream file (fname);
  if(!file.is_open()){
    printf("MPS_samp_plus_p: could not open %s\n", fname.c_str());
    return 1;
  }

  //move center to left end (once)
  Sites s = unpack(omps, center);
  shift_to(s, center, 0);
  T4 mps = pack(s);

  for(int n=0; n<N; n++){

    int *samp = get_MPS_samp(mps, 0);

    for(int i=0; i<mps_size; i++){
      file << samp[i];
    }
    if(print_p){
      file << "," << abs(evaluate(mps,samp,0));
    }
    if(n != N-1){
      file << "\n";
    }
    delete[] samp;
  }
  file.close();
  return 0;
}

/*
  Returns one sample from mps (caller owns the returned array, free with delete[])
  mps must be canonized at site 0 (all other sites right-canonical)
  p(s_i | s_<i) = || A^{s_1}...A^{s_{i-1}} A^{s_i} ||^2, reusing the product from previous sites
*/
int *get_MPS_samp(const Tensor<complex<double>,4>& mps, int center){

  int *samp = new int[mps_size];
  Eigen::RowVectorXcd prev = Eigen::RowVectorXcd::Ones(1);
  std::vector<Eigen::RowVectorXcd> cand(spin_deg);
  std::vector<double> p(spin_deg);

  for(int i=0; i<mps_size; i++){

    std::array<int,2> dims = get_dims(i, center);
    double tot = 0;
    for(int k=0; k<spin_deg; k++){
      cand[k] = prev * bond_map(mps, i, k, dims[0], dims[1]);
      p[k] = cand[k].squaredNorm();
      tot += p[k];
    }

    samp[i] = sample_index(p.data(), tot);
    prev.swap(cand[samp[i]]);
  }
  return samp;
}

/*
  Returns conditional probability of an MPS site given partially assigned configuration of length len
  entry k is (unnormalized) prob. of spin k at site len (0-indexed)
*/
Tensor<complex<double>,1> get_cond_p(const Tensor<complex<double>,4>& mps, int center, const int *config, int len){

  Tensor<complex<double>,1> ret(spin_deg);
  ret.setZero();

  if(len > mps_size-1 || len < 0){
    printf("get_cond_p() error!!!!! Bad input\n");
    return ret;
  }

  Eigen::RowVectorXcd prev = Eigen::RowVectorXcd::Ones(1);
  for(int i=0; i<len; i++){
    std::array<int,2> dims = get_dims(i, center);
    Eigen::RowVectorXcd prod = prev * bond_map(mps, i, config[i], dims[0], dims[1]);
    prev.swap(prod);
  }

  std::array<int,2> dims = get_dims(len, center);
  for(int k=0; k<spin_deg; k++){
    ret(k) = cd((prev * bond_map(mps, len, k, dims[0], dims[1])).squaredNorm(), 0);
  }
  return ret;
}

/*
  Increments binary vector x, return -1 if counter has reset
*/
int inc_bin_counter(int *x, int size){

  int i = 0;
  x[i] += 1;

  while(x[i] == 2){

    //if last, reset counter
    if(i == size-1){
      for(int j=0; j<size; j++){
        x[j] = 0;
      }
      return -1;
    }

    x[i] = 0;
    x[i+1] += 1;
    i++;
  }
  return 1;
}

/*
  converts binary number stored in x(length size) to integer
  index 0 is least significant bit
*/
int bin_to_int(const int *x, int size){

  int sum = 0;
  for(int i=0; i<size; i++){
    sum += x[i] << i;
  }
  return sum;
}

/*
  Returns two-point correlation function of local operator btw points p1 and p2 for canonized mps with center c
  locH(k,s) multiplies ket index k and bra index s (same convention as DMRG.cpp)
  returns -1 if p1 == p2
*/
double two_pt_corr(const Tensor<complex<double>,4>& omps, const Tensor<complex<double>,2>& locH, int p1, int p2, int c){

  if(p1 == p2){
    return -1;
  }

  int a = std::min(p1,p2);
  int b = std::max(p1,p2);

  //put center at leftmost point
  Sites s = unpack(omps, c);
  shift_to(s, c, a);

  //transfer matrix with operator: sum_{k,s} O(k,s) (A^s)^dag E A^k
  auto op_transfer = [&](const T3& A, const MatrixXcd& E){
    const Eigen::Index d0 = A.dimension(0), d1 = A.dimension(1);
    MatrixXcd ret = MatrixXcd::Zero(d1, d1);
    for(int k=0; k<spin_deg; k++){
      Eigen::Map<const MatrixXcd> Ak(A.data() + k*d0*d1, d0, d1);
      MatrixXcd EA = E * Ak;
      for(int sp=0; sp<spin_deg; sp++){
        if(locH(k,sp) == cd(0,0)){ continue; }
        Eigen::Map<const MatrixXcd> As(A.data() + sp*d0*d1, d0, d1);
        ret.noalias() += locH(k,sp) * (As.adjoint() * EA);
      }
    }
    return ret;
  };

  MatrixXcd E = MatrixXcd::Identity(s[a].dimension(0), s[a].dimension(0));
  E = op_transfer(s[a], E);

  for(int i=a+1; i<b; i++){
    const Eigen::Index d0 = s[i].dimension(0), d1 = s[i].dimension(1);
    MatrixXcd next = MatrixXcd::Zero(d1, d1);
    for(int k=0; k<spin_deg; k++){
      Eigen::Map<const MatrixXcd> Ak(s[i].data() + k*d0*d1, d0, d1);
      next.noalias() += Ak.adjoint() * (E * Ak);
    }
    E.swap(next);
  }

  //sites to the right of b are right-canonical, close with the identity
  cd f = op_transfer(s[b], E).trace();

  if(std::abs(imag(f)) > 1e-10){
    printf("Imaginary TPF: %f\n",imag(f));       //ensure result is real
  }

  return real(f);
}

/*
  writes probability distribution of z configs
  one per line, 00...00 -> 11...11
  J indicates coefficient in source TFIM Hamiltonian
*/
int write_distr(const Tensor<complex<double>,4>& mps, double J, int center){

  ofstream file (to_string(mps_size)+"Dist_"+to_string(J)+".txt");
  VectorXcd psi = get_state_vector(mps, center);

  for(Eigen::Index i=0; i<psi.size(); i++){
    file << norm(psi(i)) << "\n";
  }
  return 1;
}

/*
  writes wavefunction (magnitude, phase) of z configs
  one per line, 00...00 -> 11...11
  J indicates coefficient in source TFIM Hamiltonian
*/
int write_wf(const Tensor<complex<double>,4>& mps, double J, int center){

  ofstream file (to_string(mps_size)+"WF_"+to_string(J)+".txt");
  VectorXcd psi = get_state_vector(mps, center);

  for(Eigen::Index i=0; i<psi.size(); i++){
    file << abs(psi(i)) << "," << arg(psi(i)) << "\n";
  }
  return 1;
}

/*
  Applies single-site operator O to every site of MPS mps (can. center at c)
  Used to convert basis of MPS
*/
Tensor<complex<double>,4> app_loc_O_all(const Tensor<complex<double>,4>& mps, int c, const Tensor<complex<double>,2>& O){

  if(O.dimension(0) != spin_deg || O.dimension(1) != spin_deg){
    printf("Argument O is not single-site operator\n");
    T4 ret(mps_size,D,D,spin_deg);
    ret.setZero();
    return ret;
  }

  Sites s = unpack(mps, c);
  Eigen::array<IP,1> contr = {IP(2,1)};
  for(int i=0; i<mps_size; i++){
    T3 nsite = s[i].contract(O, contr);
    s[i] = nsite;
  }
  return pack(s);
}

/*
  Checks that input mps is canonized about center
  Prints matrices which should all be the identity if true
*/
int check_canon(const Tensor<complex<double>,4>& mps, int center){

  printf("Check left canonization (should all be identity)\n\n");
  for(int i=0; i<center; i++){
    std::array<int,2> dims = get_dims(i,center);
    MatrixXcd result = MatrixXcd::Zero(dims[1],dims[1]);
    for(int k=0; k<spin_deg; k++){
      BondMap A = bond_map(mps, i, k, dims[0], dims[1]);
      result.noalias() += A.adjoint()*A;
    }
    std::cout << result << std::endl;
  }
  printf("Check right canonization (should all be identity)\n\n");
  for(int i=mps_size-1; i>center; i--){
    std::array<int,2> dims = get_dims(i,center);
    MatrixXcd result = MatrixXcd::Zero(dims[0],dims[0]);
    for(int k=0; k<spin_deg; k++){
      BondMap A = bond_map(mps, i, k, dims[0], dims[1]);
      result.noalias() += A*A.adjoint();
    }
    std::cout << result << std::endl;
  }

  return 1;
}

/*
  Calculates overlap with RBM given samples and corresponding unnormalized probabilities
*/
int RBM_ovlp(const Tensor<complex<double>,4>& mps, int c, float J, int n, int run, int N){

  string sJ = J_label(J);
  string path = "./GenSamp+P30,20/"+sJ+"_"+to_string(n)+"_"+to_string(run)+".txt";
  ifstream ifile (path);
  string line;
  std::vector<int> config(mps_size);

  double ovlp = 0;
  if(ifile.is_open()){
    while(getline(ifile, line)){
      string conf = line.substr(0,mps_size);
      string prob = line.substr(mps_size+1);

      for(int i=0; i<mps_size; i++){
        config[i] = (int)conf[i]-48;
      }

      double p = stod(prob);
      ovlp += (abs(evaluate(mps,config.data(),c))/p)/N;
    }
  }
  else{
    printf("Input file not opened\n");
  }
  ifile.close();

  ofstream ofile("OvlpData30,20/"+sJ+"_"+to_string(n)+"_"+to_string(run)+".txt");
  ofile << to_string(ovlp);
  ofile.close();

  return 1;
}
