#include "DMRG.h"


// FUNCTION DEFINITIONS


/*
  Evaluate an mps for a given physical configuration
  mps is in canonical form with center passed as input
*/
complex<double> evaluate(const Tensor<complex<double>,4>& mps, int *config, int center){

  int *dims = NULL;
  dims = get_dims(0, center);

  //store  in this matrix, set equal to the identity
  // MatrixXcd prev(1,dims[1]);
  MatrixXcd prev(1,dims[1]);
  for(int i=0; i<dims[1]; i++){
    prev(0,i) = mps(0,0,i,config[0]);
  }

  //stores bond matrix being multiplied and current product
  MatrixXcd t;
  //MatrixXcd prod;
  MatrixXcd prod;

  for(int i=1; i<mps_size; i++){

    dims = get_dims(i, center);

    //resize matrices to store the product
    t.resize(dims[0],dims[1]);
    prod.resize(1,dims[1]);
    t = get_bond_matr(mps, i, config[i], dims);

    //multiply bond matrix with current product
    prod = prev*t;
    prev.resize(1,dims[1]);
    // for(int j=0; j<dims[1]; j++){
    //     prev(j) = prod(0,j);
    // }
    prev = prod;
  }

  return prod(0,0);
}

/*
  Returns state vector of mps by evaluating for every configuration
  May trigger stack smashing alert if system size is too large
*/
VectorXcd get_state_vector(const Tensor<complex<double>,4>& mps, int center){

  VectorXcd ret(int(pow(spin_deg,mps_size)));
  int config[mps_size] = {0};
  int j=0;

  for(int i=0; i<int(pow(spin_deg,mps_size)); i++){

    ret(i) = evaluate(mps, config, center);

    if(i != int(pow(spin_deg,mps_size))-1){
      config[0]++;
      while(config[j] == spin_deg){
        config[j] = 0;
        config[j+1]++;         
        j++;
      }
      j=0;
    }
  }
  return ret;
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
  complex<double> c1(mag*cos(theta), mag*sin(theta));
  return c1;
}

/*
  Helper function which returns a bool indicating whether matrix A with complex entries is Hermitian
*/
bool isHerm(MatrixXcd A){
  if((A - A.adjoint()).norm() < A.norm()*pow(10,-15)){
    return true;
  }
  return false;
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
  Returns the dimensions of a bond matrix at given site in a mixed-canonized mps
  output is given as a tuple with first value being # rows, second is # cols
  use center = -1 if mps is uncanonized
*/
int *get_dims(int site, int center){

  if(site >= mps_size || site < 0){
    return NULL;
  }

  int *ret = NULL;
  ret = new int[2];

  //if uncanonized, trivial dimensions
  if(center == -1){
    if(site == 0){
      ret[0] = 1;
      ret[1] = D;
    }
    else if(site == mps_size-1){
      ret[0] = D;
      ret[1] = 1;
    }
    else{
      ret[0] = D;
      ret[1] = D;
    }
    return ret;
  }

  //if far from the ends, the bond matrices are square
  if(pow(2,site) >= D && pow(2,mps_size-1-site) >= D){
    ret[0] = D;
    ret[1] = D;
    return ret;
  }
  
  //case where mps is large enough to contain DxD matrices
  if( (pow(2,site) < D) != (pow(2,mps_size-1-site) < D)){

    //bond matrix is on the left end
    if(pow(2,site) < D){

      // //if still further to the right than the center, bond matrix is DxD
      // if(site > center){
      //   ret[0] = D;
      //   ret[1] = D;
      //   return ret;
      // }

      //if site is to the left of center, dims will be sequential powers of 2
      //last nonsquare matrix will have D columns
      
      ret[0] = pow(2,site);
      ret[1] = min(pow(2,site+1), D);
      return ret;
      

      // if(site == center){
      //   ret[0] = pow(2,site);
      //   ret[1] = D;
      //   return ret;
      // }
    }
    //bond matrix on the right end
    if(pow(2,mps_size-1-site) < D){

      // if(site < center){
      //   ret[0] = D;
      //   ret[1] = D;
      //   return ret;
      // }


      ret[0] = min(pow(2,mps_size-site),D);
      ret[1] = pow(2,mps_size-site-1);
      return ret;
      

      // if(site == center){
      //   ret[0] = D;
      //   ret[1] = pow(2,mps_size-site-1);
      //   return ret;
      // }
    }
  }
  //shouldn't reach this point
  ret[0] = -1;
  return ret;
}


/*
  returns mps bond matrix for specific site and physical index
  dimensions of the bond matrix are passed in
*/
MatrixXcd get_bond_matr(const Tensor<complex<double>,4>& mps, int site, int phys_index, int *dims){

  MatrixXcd ret(dims[0],dims[1]);

  if((dims[0] == D) && (dims[1] == D)){
    Tensor<complex<double>,2> s = mps.chip(site,0).chip(phys_index,2);
    ret = Eigen::Map<Eigen::MatrixXcd>(s.data(), D, D);
  }
  else{
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        ret(i,j) = mps(site,i,j,phys_index);
      }
    }
  }
  return ret;
}

/*
  same as get_bond_matr excpet it returns an Eigen::Tensor struct, useful for contractions
*/
Tensor<complex<double>,2> get_bond_matr_t(const Tensor<complex<double>,4>& mps, int site, int phys_index, int *dims){

  Tensor<complex<double>,2> ret(dims[0],dims[1]);

  if((dims[0] == D) && (dims[1] == D)){
    return mps.chip(site,0).chip(phys_index,2);
  }
  else{
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        ret(i,j) = mps(site,i,j,phys_index);
      }
    }
  }
  return ret;

}

/*
  returns bond matrix at given site and physical index for an adjoint mps (different dims)
  don't take conjugate, mps passed in is already adjoint
  input mps in canonical form with center passed as input
*/
MatrixXcd get_adj_bond_matr(const Tensor<complex<double>,4>& adj, int site, int phys_index, int *dims){
  
  MatrixXcd ret(dims[1],dims[0]);

  if((dims[0] == D) && (dims[1] == D)){
    Tensor<complex<double>,2> s = adj.chip(site,0).chip(phys_index,2);
    ret = Eigen::Map<Eigen::MatrixXcd>(s.data(), D, D);
  }
  
  for(int i=0; i<dims[1]; i++){
    for(int j=0; j<dims[0]; j++){
      ret(i,j) = adj(site,i,j,phys_index);
    }
  }
  return ret;
}

/*
  Same thing as get_adj_bond_matr except it returns Eigen::Tensor struct, useful for contractions
*/
Tensor<complex<double>,2> get_adj_bond_matr_t(const Tensor<complex<double>,4>& adj, int site, int phys_index, int *dims){

  Tensor<complex<double>,2> ret(dims[1],dims[0]);

  if((dims[0] == D) && (dims[1] == D)){
    return adj.chip(site,0).chip(phys_index,2);
  }
  
  for(int i=0; i<dims[1]; i++){
    for(int j=0; j<dims[0]; j++){
      ret(i,j) = adj(site,i,j,phys_index);
    }
  }
  return ret;
}

/*
  returns mps in mixed canonized form with adjoint taken on all bond matrices
  first/last sites will switch from row/column vector to column/row vector
  input center = -1 is mps is uncanonized
*/
Tensor<complex<double>,4> t_adjoint(const Tensor<complex<double>,4>& mps, int center){

  MatrixXcd b;
  Tensor<complex<double>,4> t(mps_size,D,D,spin_deg);
  int *dims = NULL;

  //ensure valid center, cannot be an end point
  if(center < -1 || center > mps_size-1){
    printf("Invalid center of MPS given\n");
    return t;
  }

  //loop through sites and physical index
  for(int i=0; i<mps_size; i++){

    dims = get_dims(i, center);
    b.resize(dims[0],dims[1]);

    for(int j=0; j<spin_deg; j++){

      //get current bond matrix in loop, take adjoint
      b = get_bond_matr(mps, i, j, dims);
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<dims[1]; n++){
          t(i,n,m,j) = conj(b(m,n));
        }
      }
    }
  }
  return t;
}

/*
  Normalizes an input mps canonized at center
  input center = -1 if mps is uncanonized
*/
Tensor<complex<double>,4> normalize(const Tensor<complex<double>,4>& mps, int center){

  Tensor<complex<double>,4> ret(mps_size,D,D,spin_deg);
  complex<double> mag = overlap(mps,mps,center);

  // printf("Mag: %f + i%f\n",abs(mag), arg(mag));
  // printf("Division factor: %f\n",sqrt(abs(mag)));

  if(abs(imag(mag)) > .00001){
    printf("Non-real overlap of state with itself, line ~829\n");
  }
  if(center == -1){
    for(int i=0; i<mps_size; i++){
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            ret(i,m,n,k) = mps(i,m,n,k)/pow(abs(mag),1.0/(2*mps_size));
          }
        }
      }
    }
  }
  else{
    for(int i=0; i<mps_size; i++){
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            if(i == center){
              ret(center,m,n,k) = mps(center,m,n,k)/pow(abs(mag),1.0/2.0);
            }
            else{
              ret(i,m,n,k) = mps(i,m,n,k);
            }
          }
        }
      }
    }
  }
  return ret;
}

/*
  Returns the inner product of two mps
  Adjoint is taken on the first argument
  the mps are both in canonical form with the same center
  input center = -1 if mps are uncanonized
*/
complex<double> overlap(const Tensor<complex<double>,4>& mps2, const Tensor<complex<double>,4>& mps, int center){

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps2, center);

  // if(adj(0,0,0,0) == -1){
  //   return -1;
  // }

  int *dims = NULL;

  //structs to store matrices for multiplication
  MatrixXcd tot;
  MatrixXcd b1;
  MatrixXcd b2;
  MatrixXcd pr;

  //stores results of multiplication before summation
  Tensor<complex<double>,3> temp(D,D,spin_deg);

  //loop through all the sites
  for(int i=0; i<mps_size; i++){

    dims = get_dims(i, center);

    //perform summation over all physical indices
    //this loop fills temp struct with values from multiplication
    for(int j=0; j<spin_deg; j++){

      //create matrix from first sites (column times row vector)
      if(i == 0){

        for(int m=0; m<dims[1]; m++){
          for(int n=0; n<dims[1]; n++){
            temp(m,n,j) = mps(i,0,m,j)*adj(i,n,0,j);
          }
        }
      }

      //final multiplication (row times column vector) results in scalar
      //store values in (0,0) of bond matrices in temp
      else if(i == mps_size-1){
        
        //create vectors from the mps structs
        VectorXcd r(dims[0]);
        VectorXcd c(dims[0]);
        for(int k=0; k<dims[0]; k++){
          r(k) = adj(i,0,k,j);
          c(k) = mps(i,k,0,j);
        }

        //perform multiplication
        // VectorXcd p(dims[0]);
        // p = tot*c;
        // temp(0,0,j) = r.adjoint()*p;
        temp(0,0,j) = r.transpose()*tot*c;
      }

      //otherwise just perform multiplication with previous result and current bond matrices
      else{

        //resize necessary matrices
        b1.resize(dims[1],dims[0]);
        b2.resize(dims[0],dims[1]);
        pr.resize(dims[1],dims[1]);


        b1 = get_adj_bond_matr(adj,i,j,dims);   
        b2 = get_bond_matr(mps,i,j,dims);
        pr = b1*tot*b2;

        if(isHerm(pr) == false){
          printf("pr is not Hermitian!! i = %d, j = %d\n",i,j);
          //cout << pr-pr.adjoint() << "\n";
        }
        
        //copy values into temp struct
        for(int m=0; m<dims[1]; m++){
          for(int n=0; n<dims[1]; n++){
            temp(m,n,j) = pr(m,n);
          }
        }
      }
    }

    //sum matrices from all physical indeces to update tot
    tot.resize(dims[1],dims[1]);
    tot.setZero();
    for(int j=0; j<spin_deg; j++){
      for(int m=0; m<dims[1]; m++){
        for(int n=0; n<dims[1]; n++){
          tot(m,n) += temp(m,n,j);
        }
      }
    }

    if(isHerm(tot) == false){
      printf("Tot is not Hermitian!! i = %d\n",i);
    }
  }
  //return final sum
  //cout << "final: " << tot(0,0) << "\n";
  return tot(0,0);
}

/*
  Puts input mps in mixed canonical form around input site index
*/
Tensor<complex<double>,4> mps_mixed_canon(const Tensor<complex<double>,4>& mps, int center){

  Tensor<complex<double>,4> ret(mps_size,D,D,spin_deg);
  MatrixXcd U;
  MatrixXcd S;
  MatrixXcd V;
  MatrixXcd site;

  //SV stores contraction of S and V matrices in a Tensor
  //will use same struct for right canonization even though it's technically US
  Tensor<complex<double>,2> SV;
  Tensor<complex<double>,3> next(D,D,spin_deg);
  //SV contracted with next to produce prod
  //one for left (l) and right(r) canonization
  Tensor<complex<double>,3> lprod;
  Tensor<complex<double>,3> rprod;

  Eigen::JacobiSVD<MatrixXcd> svd;
  Eigen::array<Eigen::IndexPair<int>,1> contr = {Eigen::IndexPair<int>(1,0)};
  int *dims;

  //site canonized around, may coincide with center
  //done to deal with edge sites
  int mid;
  if(pow(2,center+1) < D  ){
    mid = floor(log2(D));
  }
  else if(pow(2,mps_size-center) < D){
    mid = mps_size-1-floor(log2(D));
  }
  else{
    mid = center;
  }


  //PERFORM LEFT CANONIZATION
  for(int i=0; i<mid; i++){

    dims = get_dims(i, center);

    //copy previously computed lprod into site, coupling physical index with row index
    if(i != 0){
      site.resize(spin_deg*dims[0], D);
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            site(spin_deg*m + k, n) = lprod(m,n,k);
          }
        }
      }
    }
    //otherwise copy first site in mps into site matrix
    else{
      site.resize(spin_deg,D);
      for(int n=0; n<D; n++){
        for(int k=0; k<spin_deg; k++){
          site(k,n) = mps(i,0,n,k);
        }
      }
    }

    //perform SVD on site matrix, assign U,S,V
    U.resize(site.rows(),min(site.cols(),site.rows()));
    S.resize(min(site.cols(),site.rows()),min(site.cols(),site.rows()));
    V.resize(min(site.cols(),site.rows()),site.cols());
    svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
    S = svd.singularValues().asDiagonal();
    U = svd.matrixU();
    V = svd.matrixV().adjoint();

    //copy U into ret tensor, uncoupling physical index
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          ret(i,m,n,k) = U(spin_deg*m + k, n);
        }
      }
    }

    //fill SV tensor from S and V matrices
    SV = Tensor<complex<double>,2>(dims[1],D);
    for(int m=0; m<dims[1]; m++){
      for(int n=0; n<D; n++){
        SV(m,n) = S(m,m)*V(m,n);
      }
    }

    //contract SV with next site in mps to produce lprod
    next = mps.chip(i+1,0);
    lprod = Tensor<complex<double>,3>(dims[1],D,spin_deg);
    lprod = SV.contract(next, contr);
  }

  //PERFORM RIGHT CANONIZATION
  for(int i=mps_size-1; i>mid; i--){

    dims = get_dims(i, center);

    //copy previously computed rprod into site, coupling physical index with column index
    if(i != mps_size-1){
      site.resize(D,spin_deg*dims[1]);
      for(int m=0; m<D; m++){
        for(int n=0; n<dims[1]; n++){
          for(int k=0; k<spin_deg; k++){
            site(m, spin_deg*n + k) = rprod(m,k,n);
          }
        }
      }
    }
    else{
      site.resize(D,spin_deg);
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          site(m,k) = mps(i,m,0,k);
        }
      }
    }

    //perform SVD on site matrix, assign U,S,V
    U.resize(site.rows(),min(site.cols(),site.rows()));
    S.resize(min(site.cols(),site.rows()),min(site.cols(),site.rows()));
    V.resize(min(site.cols(),site.rows()),site.cols());
    svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
    S = svd.singularValues().asDiagonal();
    U = svd.matrixU();
    V = svd.matrixV().adjoint();

    //copy V into ret tensor, uncoupling physical index
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          ret(i,m,n,k) = V(m,spin_deg*n + k);
        }
      }
    }

    //fill SV tensor from S and U matrices
    SV = Tensor<complex<double>,2>(D,dims[0]);
    for(int m=0; m<D; m++){
      for(int n=0; n<dims[0]; n++){
        SV(m,n) = S(n,n)*U(m,n);
      }
    }
    //contract SV with next site in mps to produce rprod if not ending
    if(i != mid + 1){
      next = mps.chip(i-1,0);
      rprod = Tensor<complex<double>,3>(D,spin_deg,dims[0]);      //odd dimension order due to contraction
      rprod = next.contract(SV, contr);
    }

  }

  //for small bond dimension, have to be sure that lprod and SV are correctly filled
  if(mid == 0){
    lprod = Tensor<complex<double>,3>(1,D,spin_deg);
    lprod = mps.chip(0,0);
  }

  //PREPARE FINAL SITE using lprod and SV
  dims = get_dims(mid, center);
  rprod.resize(dims[0],spin_deg, dims[1]);
  rprod = lprod.contract(SV, contr);
  //copy result into center site and return
  for(int i=0; i<dims[0]; i++){
    for(int j=0; j<dims[1]; j++){
      for(int k=0; k<spin_deg; k++){
        ret(mid,i,j,k) = rprod(i,k,j);
      }
    }
  }

  //put center at desired location
  if(mid > center){
    while(mid != center){
      ret = move_center(ret, mid, false);
      mid--;
    }
  }
  if(mid < center){
    while(mid != center){
      ret = move_center(ret, mid, true);
      mid++;
    }
  }

  return ret;
}

/*
  Puts input mps in mixed canonical form around input site index
  creates coeff tensor of state and uses createMPS(), not efficient
*/
// Tensor<complex<double>,4> mps_mixed_canon_new(const Tensor<complex<double>,4>& mps, int center){

//   Tensor<complex<double>,mps_size> coef(2,2,2,2,2,2);         //HARD CODED SYSTEM SIZE
  
//   int *x = new int[mps_size];
//   for(int i=0; i<mps_size; i++){
//     x[i] = 0;
//   }

//   bool reset = true;
//   double sum = 0;
//   complex<double> psi;

//   printf("Normalization test2: %f\n",abs(overlap(mps,mps,-1)));

//   while(inc_bin_counter(x,mps_size) != -1){

//     if(reset == true){
//       reset = false;
//       x[0] = 0;
//     }
//     psi = evaluate(mps,x,-1);
//     printf("Psi: %f + i%f\n",real(psi),imag(psi));
//     sum += pow(abs(psi),2);
//     coef(x[0],x[1],x[2],x[3],x[4],x[5]) = psi;            //HARD CODED SYSTEM SIZE
//   }
//   printf("Sum: %f\n",sum);

//   Tensor<complex<double>,4> ret = createMPS(coef);
//   int i = mps_size-1;
//   while(i != center){
//     ret = move_center(ret, i, false);
//     i--;
//   }
//   return ret;
// }

/*
  Couples physical index with row/col indices if moving right/left
  location of site and center of mps needed for bond dimensions
*/
MatrixXcd couple_index(const Tensor<complex<double>,3>& site, bool move_right, int center, int loc){

  MatrixXcd ret;
  int *dims;
  dims = get_dims(loc,center);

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
  returns the inner product of an mpo and canonized mps
  <psi|O|psi>
*/
complex<double> inner_product(const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,5> mpo, int center){

  int Dw = mpo.dimension(1);

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps, center);
  // if(adj(0,0,0,0) == -1){
  //   return -1;
  // }

  int *dims;
  dims = get_dims(center,center);

  Tensor<complex<double>,3> L(dims[0],Dw,dims[0]);
  Tensor<complex<double>,3> R(dims[1],Dw,dims[1]);
  L = compute_L(mpo,mps,adj,center);
  R = compute_R(mpo,mps,adj,center);

  Tensor<complex<double>,3> site(dims[0],dims[1],spin_deg);
  Tensor<complex<double>,3> adj_site(dims[1],dims[0],spin_deg);

  for(int i=0; i<dims[0]; i++){
    for(int j=0; j<dims[1]; j++){
      for(int k=0; k<spin_deg; k++){
        site(i,j,k) = mps(center,i,j,k);
        adj_site(j,i,k) = adj(center,j,i,k);
      }
    }
  }

  Tensor<complex<double>,4> W(Dw,Dw,spin_deg,spin_deg);

  if(center != 0 && center != mps_size-1){
    W = mpo.chip(center,0);
  }
  if(center == 0){
    W.resize(1,Dw,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(0,i,j,k) = mpo(center,0,i,j,k);
        }
      }
    }
  }
  if(center == mps_size-1){
    W.resize(Dw,1,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(i,0,j,k) = mpo(center,i,0,j,k);
        }
      }
    }
  }

  Eigen::array<Eigen::IndexPair<int>,1> contr1 = {Eigen::IndexPair<int>(2,1)};                                                               
  Eigen::array<Eigen::IndexPair<int>,2> contr2 = {Eigen::IndexPair<int>(1, 1), Eigen::IndexPair<int>(3, 3)};                                
  Eigen::array<Eigen::IndexPair<int>,2> contr3 = {Eigen::IndexPair<int>(1, 2), Eigen::IndexPair<int>(2, 1)};                                
  Eigen::array<Eigen::IndexPair<int>,3> contr4 = {Eigen::IndexPair<int>(0, 0),Eigen::IndexPair<int>(1, 2),Eigen::IndexPair<int>(2, 1)};     

  //perform contractions
  Tensor<complex<double>,0> prod = R.contract(site,contr1).contract(W,contr2).contract(L,contr3).contract(adj_site,contr4);
  return prod(0);
}

/*
  Moves the center of a canonized mps left/right
*/
Tensor<complex<double>,4> move_center(const Tensor<complex<double>,4>& mps, int center, bool move_right){

  Tensor<complex<double>,4> ret(mps_size,D,D,spin_deg);

  int *dims;          //bond matrix dims of current center
  int *ndims;         //bond matrix dims of next center
  MatrixXcd site;
  MatrixXcd U;
  MatrixXcd S;
  MatrixXcd V;
  Tensor<complex<double>,3> site_tensor(D,D,spin_deg);
  Tensor<complex<double>,2> SV;
  Tensor<complex<double>,3> next;
  Tensor<complex<double>,3> prod;

  //validate input
  if( (center < 0) || (center > mps_size-1) || (center == 0 && move_right == false) || (center == mps_size-1 && move_right == true)){
    printf("Invalid input combination to move_center()\n");
    return ret;
  }

  //copy everything except center and new center into ret
  for(int i=0; i<mps_size; i++){
    for(int m=0; m<D; m++){
      for(int n=0; n<D; n++){
        for(int k=0; k<spin_deg; k++){
          if( (i!=center) && !(i==center+1 && move_right==true) && !(i==center-1 && move_right==false)){
            ret(i,m,n,k) = mps(i,m,n,k);   
          }
        }
      }
    }
  }

  //copy site into matrix, coupling index
  site_tensor = mps.chip(center,0);
  site = couple_index(site_tensor, move_right, center, center);

  //resize necessary matrices
  if(move_right == true){               //site.rows > site.cols
    U.resize(site.rows(),site.cols());
    S.resize(site.cols(),site.cols());
    V.resize(site.cols(),site.cols());
  }else{                                //site.rows < site.cols
    U.resize(site.rows(),site.rows());
    S.resize(site.rows(),site.rows());
    V.resize(site.rows(),site.cols());
  }
  
  Eigen::JacobiSVD<MatrixXcd> svd;
  svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
  S = svd.singularValues().asDiagonal();
  U = svd.matrixU();
  V = svd.matrixV().adjoint();

  Eigen::array<Eigen::IndexPair<int>,1> contr = {Eigen::IndexPair<int>(1,0)};   //used to contract SV (or US) tensor with next site
  dims = get_dims(center, center);

  if(move_right == true){
    //copy U into ret, uncoupling physical index
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          ret(center,i,j,k) = U( k*dims[0] + i, j);
        }
      }
    }
    //create SV tensor
    SV.resize(S.rows(),S.cols());
    for(int i=0; i<SV.dimension(0); i++){
      for(int j=0; j<SV.dimension(1); j++){
        SV(i,j) = S(i,i)*V(i,j);
      }
    }

    //get site of new center and contract
    ndims = get_dims(center+1,center);
    next.resize(ndims[0],ndims[1],spin_deg);
    for(int i=0; i<ndims[0]; i++){
      for(int j=0; j<ndims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          next(i,j,k) = mps(center+1,i,j,k);
        }
      }
    }
    prod.resize(ndims[0],ndims[1],spin_deg);
    prod = SV.contract(next,contr);

    //copy result into ret as new center
    for(int i=0; i<prod.dimension(0); i++){
      for(int j=0; j<prod.dimension(1); j++){
        for(int k=0; k<spin_deg; k++){
          ret(center+1,i,j,k) = prod(i,j,k);
        }
      }
    }
  }

  else{     //moving left
    //copy V into ret, uncoupling physical index
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          ret(center,i,j,k) = V(i, k*dims[1] + j);
        }
      }
    }
    //create US tensor (called SV)
    SV.resize(S.rows(),S.cols());
    for(int i=0; i<SV.dimension(0); i++){
      for(int j=0; j<SV.dimension(1); j++){
        SV(i,j) = S(j,j)*U(i,j);
      }
    }

    //get site of new center and contract
    ndims = get_dims(center-1,center);
    next.resize(ndims[0],ndims[1],spin_deg);
    for(int i=0; i<ndims[0]; i++){
      for(int j=0; j<ndims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          next(i,j,k) = mps(center-1,i,j,k);
        }
      }
    }
    prod.resize(next.dimension(0),spin_deg,SV.dimension(1));
    prod = next.contract(SV, contr);
    
    //copy result into ret as new center   
    for(int i=0; i<prod.dimension(0); i++){
      for(int j=0; j<prod.dimension(2); j++){
        for(int k=0; k<spin_deg; k++){
          ret(center-1,i,j,k) = prod(i,k,j);
        }
      }
    } 
  }
  return ret;
}


/*
  Returns mps with optimized center site given an mpo
  mps in canonical form about index center
*/
Tensor<complex<double>,4> opt_site(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4> mps, int center){

  int Dw = mpo.dimension(1);

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps, center);
  // if(adj(0,0,0,0) == -1){
  //   ret(0,0,0,0) = -1;           //checks adjoint bond matrix successfully retrieved
  //   return ret;
  // }

  //stores left/right blocks respectively
  Tensor<complex<double>,3> L;
  Tensor<complex<double>,3> R;

  L = compute_L(mpo,mps,adj,center);
  R = compute_R(mpo,mps,adj,center);

  Tensor<complex<double>,4> W; 

  //at this point, just need site and operator matrices at site
  if(center != 0 && center != mps_size-1){
    W = mpo.chip(center,0);
  }
  if(center == 0){
    W.resize(1,Dw,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(0,i,j,k) = mpo(center,0,i,j,k);
        }
      }
    }
  }
  if(center == mps_size-1){
    W.resize(Dw,1,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(i,0,j,k) = mpo(center,i,0,j,k);
        }
      }
    }
  }

  //necessary structs for final contractions to make H matrix                pg 66 DMRGIAOMPS
  Tensor<complex<double>,5> temp3(W.dimension(0), spin_deg, spin_deg, R.dimension(0), R.dimension(1));               //(b_l-1, s_l, s_l', a_l, a_l')
  Tensor<complex<double>,6> bigH(L.dimension(0),L.dimension(2),spin_deg,spin_deg,R.dimension(0),R.dimension(2));     //(a_l-1, a_l-1', s_l, s_l', a_l, a_l')
  MatrixXcd H(L.dimension(0)*R.dimension(0)*spin_deg, L.dimension(2)*R.dimension(2)*spin_deg);

  Eigen::array<Eigen::IndexPair<int>,1> contr1 = {Eigen::IndexPair<int>(1,1)};
  Eigen::array<Eigen::IndexPair<int>,1> contr2 = {Eigen::IndexPair<int>(1,0)};

  temp3 = W.contract(R, contr1);
  bigH = L.contract(temp3, contr2);

  //couple indices of bigH to make H matrix (primes with col index, rest with row)
  for(int i=0; i<L.dimension(0); i++){
    for(int i_p=0; i_p<L.dimension(2); i_p++){
      for(int j=0; j<R.dimension(0); j++){
        for(int j_p=0; j_p<R.dimension(2); j_p++){
          for(int k=0; k<spin_deg; k++){
            for(int k_p=0; k_p<spin_deg; k_p++){
              H(i*(R.dimension(0)*spin_deg) + j*spin_deg + k,i_p*(R.dimension(2)*spin_deg) + j_p*spin_deg + k_p) = bigH(i,i_p,k,k_p,j,j_p);
            }
          }
        }
      }
    }
  }

  Eigen::SelfAdjointEigenSolver<MatrixXcd> eig;
  eig.compute(H);
  VectorXcd eigvals = eig.eigenvalues();
  MatrixXcd eigvects = eig.eigenvectors();

  //find index of min eigenvalue, 0 if eigenvalues are ordered
  int min = 0;
  // for(int i=0; i<eigvects.cols(); i++){
  //   if(eigvals[i] < eigvals[min]){
  //     min = i;
  //   }
  // }

  VectorXcd opt_vect(L.dimension(0)*R.dimension(0)*spin_deg);
  opt_vect = eigvects.col(min);
  // Tensor<complex<double>,3> opt(L.dimension(0),R.dimension(0),spin_deg);

  // //uncouple indices of eigenvector into opt tensor
  // for(int i=0; i<L.dimension(0); i++){
  //   for(int j=0; j<R.dimension(0); j++){
  //     for(int k=0; k<spin_deg; k++){
  //       opt(i,j,k) = opt_vect(i*(R.dimension(0)*spin_deg) + j*spin_deg + k);
  //     }
  //   }
  // }

  //copy input mps with optimized site into ret, uncoupling physical index
  int *dims;
  Tensor<complex<double>,4> ret = mps;
  dims = get_dims(center,center);
  for(int m=0; m<dims[0]; m++){
    for(int n=0; n<dims[1]; n++){
      for(int k=0; k<spin_deg; k++){
        ret(center,m,n,k) = opt_vect(m*(R.dimension(0)*spin_deg) + n*spin_deg + k);
      }
    }
  }
  return ret;   
}


Tensor<complex<double>,3> compute_L(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,4>& adj, int center){

  int Dw = mpo.dimension(1);

  //necessary structures for multiplication               (p. 63 DMRGIAOMPS)
  Tensor<complex<double>,3> prev;          //indices (ai-1, bi-1, ai-1')
  Tensor<complex<double>,4> W;             //(bi-1, bi, si, si')     s = sigma
  Tensor<complex<double>,3> site;          //(ai-1', ai', si')
  Tensor<complex<double>,3> adj_site;      //(ai, ai-1, si)
  Tensor<complex<double>,4> temp1;         //(ai-1, bi-1, ai', si')      result of contracting prev and site over ai-1'
  Tensor<complex<double>,4> temp2;         //(bi, si, ai-1, ai')         result of contracting W and temp1 over si', bi-1
  //Tensor<complex<double>,3> prod;          //(ai,bi,ai')                 result of contracting adj_site and temp_2 over si, ai-1

  if(center < 0 || center > mps_size-1){
    prev.resize(1,1,1);
    printf("Invalid center given\n");
    return prev;
  }

  int *dims;
  prev.resize(1,1,1);
  prev(0,0,0) = 1;

  //indices contracted over to produce temp1, temp2, and prod for left and right blocks
  Eigen::array<Eigen::IndexPair<int>,1> lcontr1 = {Eigen::IndexPair<int>(2,0)};
  Eigen::array<Eigen::IndexPair<int>,2> lcontr2 = {Eigen::IndexPair<int>(0, 1), Eigen::IndexPair<int>(3, 3)};
  Eigen::array<Eigen::IndexPair<int>,2> lcontr3 = {Eigen::IndexPair<int>(1, 2), Eigen::IndexPair<int>(2, 1)};

  //compute left block
  for(int i=0; i<center; i++){

    dims = get_dims(i,center);

    if(i == 0){
      W.resize(1,Dw,spin_deg,spin_deg);
    }
    site.resize(dims[0], dims[1], spin_deg);
    adj_site.resize(dims[1], dims[0], spin_deg);
    temp1.resize(dims[0],W.dimension(0), dims[1], spin_deg);
    temp2.resize(Dw,spin_deg, dims[0], dims[1]);
    
    
    //copy values from input
    if(dims[0] == D && dims[1] == D){
      site = mps.chip(i,0);
      adj_site = adj.chip(i,0);
    }
    else{
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<dims[1]; n++){
          for(int k=0; k<spin_deg; k++){
            site(m,n,k) = mps(i,m,n,k);
            adj_site(n,m,k) = adj(i,n,m,k);
          }
        }
      }
    }
    if(i == 0){
      for(int n=0; n<Dw; n++){
        for(int j=0; j<spin_deg; j++){
          for(int k=0; k<spin_deg; k++){
            W(0,n,j,k) = mpo(i,0,n,j,k);
          }
        }
      }
    }
    else{
      W = mpo.chip(i,0);
    }

    //perform contractions to get product, store in prev
    temp1 = prev.contract(site, lcontr1);
    temp2 = W.contract(temp1, lcontr2);
    prev.resize(dims[1],Dw,dims[1]);
    prev = adj_site.contract(temp2, lcontr3);

    if(i == 0){
      W.resize(Dw,Dw,spin_deg,spin_deg);        //resize W for remaining iterations
    }

    //ensures MPS was in canonical form and everything done correctly
    //should equal the identity
    //cout << "L: i = " << i << "\n" << prev.chip(Dw-1,1) << "\n\n";
      
  }
  //at this point, the complete L is stored in prev
  return prev;
}

Tensor<complex<double>,3> compute_R(const Tensor<complex<double>,5>& mpo, const Tensor<complex<double>,4>& mps, const Tensor<complex<double>,4>& adj, int center){

  int Dw = mpo.dimension(1);

  //necessary structures for multiplication               (p. 63 DMRGIAOMPS)
  Tensor<complex<double>,3> prev;          //indices (ai, bi, ai')
  Tensor<complex<double>,4> W;             //(bi-1, bi, si, si')     s = sigma
  Tensor<complex<double>,3> site;          //(ai-1', ai', si')
  Tensor<complex<double>,3> adj_site;      //(ai, ai-1, si)
  Tensor<complex<double>,4> temp1;         //(ai, bi, ai-1', si')      result of contracting prev and site over ai+1'
  Tensor<complex<double>,4> temp2;         //(bi-1, si, ai, ai-1')         result of contracting W and temp1 over si', bi+1
  //Tensor<complex<double>,3> prod;          //(ai-1,bi-1,ai-1')                 result of contracting adj_site and temp_2 over si, ai+1

  if(center > mps_size-1){
    prev.resize(1,1,1);
    printf("Invalid center given, line ~1308\n");
    return prev;
  }

  int *dims;

  prev.resize(1,1,1);
  prev(0,0,0) = 1;

  Eigen::array<Eigen::IndexPair<int>,1> rcontr1 = {Eigen::IndexPair<int>(2,1)};
  Eigen::array<Eigen::IndexPair<int>,2> rcontr2 = {Eigen::IndexPair<int>(1, 1), Eigen::IndexPair<int>(3, 3)};
  Eigen::array<Eigen::IndexPair<int>,2> rcontr3 = {Eigen::IndexPair<int>(0, 2), Eigen::IndexPair<int>(2, 1)};
  
  //compute right block
  for(int i=mps_size-1; i>center; i--){

    dims = get_dims(i,center);

    if(i == mps_size-1){
      W.resize(Dw,1,spin_deg,spin_deg);
    }
    site.resize(dims[0], dims[1], spin_deg);
    adj_site.resize(dims[1], dims[0], spin_deg);
    temp1.resize(dims[1],W.dimension(1), dims[0], spin_deg);
    temp2.resize(Dw,spin_deg, dims[1], dims[0]);

    //copy values from input
    if(dims[0] == D && dims[1] == D){
      site = mps.chip(i,0);
      adj_site = adj.chip(i,0);
    }
    else{
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<dims[1]; n++){
          for(int k=0; k<spin_deg; k++){
            site(m,n,k) = mps(i,m,n,k);
            adj_site(n,m,k) = adj(i,n,m,k);
          }
        }
      }
    }
    if(i == mps_size-1){
      for(int n=0; n<Dw; n++){
        for(int j=0; j<spin_deg; j++){
          for(int k=0; k<spin_deg; k++){
            W(n,0,j,k) = mpo(i,n,0,j,k);
          }
        }
      }
    }
    else{
      W = mpo.chip(i,0);
    }

    //perform contractions to get product, store in prev
    temp1 = prev.contract(site, rcontr1);
    temp2 = W.contract(temp1, rcontr2);
    prev.resize(dims[0],Dw,dims[0]);
    prev = adj_site.contract(temp2, rcontr3);

    if(i == mps_size-1){
      W.resize(Dw,Dw,spin_deg,spin_deg);      //resize W for remaining iterations
    }

    //ensures MPS was in canonical form/everything done correctly
    //should be the identity
    //cout << "R: i = " << i << "\n" << prev.chip(0,1) << "\n\n";
  }
  //at this point, the complete R is stored in prev
  return prev;
}

/*
  Takes an mpo and return the ground state in canonized, normalized MPS
  center argument to assign center of returned mps
*/
Tensor<complex<double>,4> iter_ground_state_search(const Tensor<complex<double>,5>& mpo, int* center){

  Tensor<complex<double>,4> current(mps_size,D,D,spin_deg);
  current.setRandom();

  //make mps left canonized
  current = mps_mixed_canon(current,0);
  current = normalize(current,0);
  
  // Tensor<complex<double>,4> up(mps_size,D,D,spin_deg);
  // Tensor<complex<double>,4> down(mps_size,D,D,spin_deg);
  // up.setZero();
  // down.setZero();


  // for(int i=0; i<mps_size; i++){
  //   if(i != 0 || i != mps_size-1){
  //     for(int n=0; n<D; n++){
  //       up(i,n,n,0) = 1;
  //       down(i,n,n,1) = 1;
  //     }
  //   }
  //   else{
  //     up(i,0,0,0) = 1;
  //     down(i,0,0,0) = 1;
  //   }
  // }

  
  // up = mps_mixed_canon(up,1);
  // down = mps_mixed_canon(down,1);

  //error parameter to determine when to return
  complex<double> E_p;      //prior energy, for cutoff
  complex<double> E;        //current energy
  E_p = inner_product(current,mpo,0);
  printf("E before starting: %f + i%f\n",real(E_p), imag(E_p));

  //current index in the loop
  int i=0;
  bool move_right = true;
  bool cont = true;
  int tot = 0;

  //loop back and forth across sites
  while(cont){

    // E = inner_product(current,mpo,i);
    // printf("Current energy before opt site %d: %f\n",i,real(E));
    //printf("Current overlap with itself before opt: %f\n",real(overlap(current,current,i)));

    //optimize the current center
    current = opt_site(mpo,current,i);
    E = inner_product(current,mpo,i);

    // if(imag(E) > pow(10,-10) || imag(E) < -1*pow(10,-10)){
    //   printf("Imaginary Energy Value: %f, line ~1319\n",imag(E));       //ensure E is real
    // }
    // printf("Current energy after opt site %d: %f\n",i,real(E));
    //printf("Stays normalized test: %f\n",real(overlap(current,current,i)));
    //printf("Overlap with up: %f\n",overlap(current,up,i));
    //printf("Overlap with down: %f\n",overlap(current,down,i));
    //printf("Current overlap with itself after opt: %f\n",real(overlap(current,current,i)));
    //printf("Grd overlap with itself: %f\n",overlap(grd,grd,i));
    //printf("\n");

    if(real(E_p)-real(E) < .00005 || tot > mps_size*5){
      cont = false;
    }

    //cout << "Final site:\n" << current.chip(mps_size-1,0).chip(0,1) << "\n";
    //check_canon(current, i);
    
    
    //update stuff if continuing
    if(cont){
      //change direction if at the end
      if(i == mps_size-1 && move_right == true){
        move_right = false;
      }
      if(i == 0 && move_right == false){
        move_right = true;
      }

      //move center of canonization
      current = move_center(current,i,move_right);
      // up = move_center(up,i,move_right);
      // down = move_center(down,i,move_right);

      //increment i
      if(move_right == true){
        i++;
      }
      if(move_right == false){
        i--;
      }
      tot++;
    }
    //if done, dont change mps and set center value
    else{
      *center = i;
    }
  }

  return current;
}

/*
  Samples from the state distribution, stores n generated samples in text file "samples.txt"
  J indicates coefficient in source TFIM Hamiltonian
  returns 1 if successful
*/
int naive_sample(const Tensor<complex<double>,4>& mps, int n, double J, int center){

  int *config = NULL;
  config = new int[mps_size];

  //string fname = to_string(mps_size)+"TFIM"+to_string(n)+".txt";
  string fname = to_string(n)+"_"+to_string(J)+".txt";
  ofstream file (fname);
  int N = 0;
  //long int tot = 0;
  printf("Generating %d Samples:\n",n);
  
  while(N < n){

    //generate random configuration
    for(int i=0; i<mps_size; i++){
      config[i] = rand()%2;
    }

    double p = pow(abs(evaluate(mps, config, center)),2);
    double r = ((double)rand())/RAND_MAX;

    //printf("(%f,%f\n",p,r);

    if(p > r){

      //write config to the text file
      for(int i=0; i<mps_size; i++){
        file << config[i];
      }
      file << "\n";
      N++;
      if(N%5000 == 0){
        printf("Sample %d Accepted\n",N);
      }
    }
    //tot++;
  }
  //printf("Acceptance Rate: %f\n\n",((double)N)/tot);

  return 0;
}


/*
  Samples from the state distributionusing Metropolis-Hastings MC sampling, stores n generated samples in text file "samples.txt"
  J indicates coefficient in source TFIM Hamiltonian
  returns 1 if successful
  run parameter to label output file when parallelizing for cluster
*/
// int MH_samp(const Tensor<complex<double>,4>& mps, int n, double J, int center, int run){

//   int *config = NULL;
//   config = new int[mps_size];
//   for(int i=0; i<mps_size; i++){
//     config[i] = 0;
//   }
//   double p = pow(abs(evaluate(mps, config, center)),2);     //all 0 state is initial starting point

//   string fname = to_string(n)+"_"+to_string(J)+"_"+to_string(run)+".txt";
//   ofstream file (fname);
//   int N = 0;
//   printf("Generating %d Samples:\n",n);
  
//   while(N < n){

//     //generate random configuration
//     for(int i=0; i<mps_size; i++){
//       config[i] = rand()%2;
//     }

//     double p_p = pow(abs(evaluate(mps, config, center)),2);       //proposed sample
//     double r = ((double)rand())/RAND_MAX;

//     if(p_p/p > r){

//       N++;

//       //write config to the text file
//       for(int i=0; i<mps_size; i++){
//         file << config[i];
//       }
//       if(N != n){
//         file << "\n";
//       }
//       if(N%500 == 0){
//         printf("Sample %d Accepted\n",N);
//       }
//       p = p_p;
//     }
//   }
//   file.close();

//   return 0;
// }



/*
  performs efficient sampling by conditionally selecting each site configuration given the previously selected ones
  N - number of generated samples
  J - coefficient in Hamiltonian (for file labeling)
  center - center of mps which will be moved throughout sampling
  INEFFICIENT
*/
// int MPS_samp(const Tensor<complex<double>,4>& omps, int N, double J, int center){


//   Tensor<complex<double>,4> mps = omps;
//   Tensor<complex<double>,1> p(spin_deg);            //stores red dens matr for single site, diagonal entries used to sample single site
  
//   int n=0;
//   int *config = new int[mps_size];
//   string fname = to_string(N)+"_"+to_string(J)+".txt";
//   ofstream file (fname);

//   //loop until N samples generated
//   while(n < N){

//     //move center back to left end
//     while(center != 0){
//       mps = move_center(mps, center, false);
//       center--;
//     }

//     for(int i=0; i<mps_size; i++){
//       p = get_cond_p(mps, center, config, i);
//       p = p/(p(0)+p(1));
//       //printf("%d: %f, %f\n", i, abs(p(0)), abs(p(1)));

//       double r = ((double)rand())/RAND_MAX;

//       if(r < abs(p(0))){
//         config[i] = 0;
//       }
//       else{
//         config[i] = 1;
//       }

//       if(i != mps_size-1){
//         mps = move_center(mps, center, true);
//         center++;
//       }
//     }

//     //write sampled configuration to file
//     for(int i=0; i<mps_size; i++){
//       file << config[i];
//     }
//     if(n != N-1){
//       file << "\n";
//     }
//     n++;
//   }
//   return 0;
// }


/*
  performs efficient sampling by conditionally selecting each site configuration given the previously selected ones
  also writes configuration's corresponding amplitude in same line, to calculate overlap
  N - number of generated samples
  J - coefficient in Hamiltonian (for file labeling)
  center - center of mps which will be moved throughout sampling
  print_p - indicates whether the amplitude of the sample should also be recorded, in order to approximate overlap with RBM state (large system size)
*/
int MPS_samp_plus_p(const Tensor<complex<double>,4>& omps, int N, float J, int center, bool print_p){


  Tensor<complex<double>,4> mps = omps;
  Tensor<complex<double>,1> p(spin_deg);            //stores red dens matr for single site, diagonal entries used to sample single site

  string sJ;
  if(J == 0 || J == 1 || J == 2){
    sJ = to_string((int)J);
  }
  else{
    sJ = to_string(J);
    sJ = sJ.substr(0,3);
  }
  
  int n=0;
  int *samp;
  string fname;
  if(print_p){
    fname = to_string(mps_size)+"Samp+PData/"+sJ+"_plus_p.dat";
  } 
  else{
    fname = "Training Samples/"+to_string(mps_size)+"TFIM/"+to_string(N)+"_"+to_string(J)+".dat";
  }
  ofstream file (fname);

  //move center back to left end
  while(center != 0){
    mps = move_center(mps, center, false);
    center--;
  }

  //loop until N samples generated
  while(n < N){

    samp = get_MPS_samp(mps, center);

    //write sampled configuration to file
    for(int i=0; i<mps_size; i++){
      file << samp[i];
    }
    if(print_p){
      file << "," << abs(evaluate(mps,samp,center));
    }

    if(n != N-1){
      file << "\n";
    }
    n++;
  }
  delete[] samp;
  file.close();
  return 0;
}



/*
  Returns one sample from mps. Built from get_cond_p but more efficient. Don't need to recompute the matrices from the assigned sites every time
*/
int *get_MPS_samp(const Tensor<complex<double>,4>& mps, int center){

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  Tensor<complex<double>,1> p(spin_deg);
  p.setZero();
  adj = t_adjoint(mps, center);
  int *samp = new int[mps_size];

  // if(adj(0,0,0,0) == -1){
  //   return -1;
  // }

  int *dims = NULL;

  VectorXcd prev;
  VectorXcd adj_prev;
  MatrixXcd b1;
  MatrixXcd b2; 
  VectorXcd prod;
  VectorXcd aprod;


  //loop through entire mps, assign one site value each iteration
  for(int i=0; i<mps_size; i++){

    dims = get_dims(i, center);
    b1.resize(dims[0],dims[1]);
    b2.resize(dims[1],dims[0]);

    //find conditional prob for current site given ones previously assigned, reusing computation from previous iterations
    for(int k=0; k<spin_deg; k++){

      b1 = get_bond_matr(mps, i, k, dims);
      b2 = get_adj_bond_matr(adj, i, k, dims);

      //only depends on first site
      if(i == 0){
        prev.resize(dims[1]);         //use prev/adj_prev structs, bond matrix is one dimensional
        adj_prev.resize(dims[1]);
        for(int j=0; j<dims[1]; j++){
          prev(j) = b1(0,j);
          adj_prev(j) = b2(j,0);
        }
        p(k) = prev.transpose()*adj_prev;
      }

      //also depends on previous site computation
      else{
        p(k) = prev.transpose()*b1*b2*adj_prev;
      }

    }

    //sample a configuration for site i given conditional probability

    double r = ((double)rand())/RAND_MAX;
    p = p/(p(0)+p(1));

    if(r < abs(p(0))){
      samp[i] = 0;
    }
    else{
      samp[i] = 1;
    }

    //update prev structures for next iteration, using just-sampled configuration at site i
    b1 = get_bond_matr(mps, i, samp[i], dims);
    b2 = get_adj_bond_matr(adj, i, samp[i], dims);
    prod.resize(dims[1]);
    aprod.resize(dims[1]);

    //if first, prev structs straight from bond matrices
    if(i == 0){
      prev.resize(dims[1]);
      adj_prev.resize(dims[1]);
      for(int j=0; j<dims[1]; j++){
        prev(j) = b1(0,j);
        adj_prev(j) = b2(j,0);
      }
    }

    //otherwise contract prev with current bond matrices
    else{
      prod = prev.transpose()*b1;
      aprod = b2*adj_prev;
      prev.resize(dims[1]);
      adj_prev.resize(dims[1]);
      prev = prod;
      adj_prev = aprod;
    }
  }

  delete[] dims;
  return samp;
}


/*
  Returns conditional probability of an MPS site given partially assigned configuration of length len
  creates matrix for site len (0-indexed), each entry is prob. of corresponding spin config
*/
Tensor<complex<double>,1> get_cond_p(const Tensor<complex<double>,4>& mps, int center, int *config, int len){

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  Tensor<complex<double>,1> ret(spin_deg);
  ret.setZero();
  adj = t_adjoint(mps, center);

  // if(adj(0,0,0,0) == -1){
  //   return -1;
  // }

  if(len > mps_size-1){
    printf("get_cond_p() error!!!!! Bad input\n");
  }

  int *dims = NULL;

  VectorXcd prev;
  VectorXcd adj_prev;
  MatrixXcd b1;
  MatrixXcd b2; 
  VectorXcd prod;
  VectorXcd aprod;

  //get contribution from previously assigned sites
  for(int i=0; i<len; i++){

    dims = get_dims(i, center);
    b1.resize(dims[0],dims[1]);
    b2.resize(dims[1],dims[0]);
    prod.resize(dims[1]);
    aprod.resize(dims[1]);
    b1 = get_bond_matr(mps, i, config[i], dims);
    b2 = get_adj_bond_matr(adj, i, config[i], dims);

    if(i == 0){
      prev.resize(dims[1]);
      adj_prev.resize(dims[1]);
      for(int j=0; j<dims[1]; j++){
        prev(j) = b1(0,j);
        adj_prev(j) = b2(j,0);
      }
    }

    else{

      prod = prev.transpose()*b1;
      aprod = b2*adj_prev;
      prev.resize(dims[1]);
      adj_prev.resize(dims[1]);
      prev = prod;
      adj_prev = aprod;
    }
  }

  dims = get_dims(len,center);
  b1.resize(dims[0],dims[1]);
  b2.resize(dims[1],dims[0]);

  //add current site
  for(int i=0; i<spin_deg; i++){

    b1 = get_bond_matr(mps, len, i, dims);
    b2 = get_adj_bond_matr(adj, len, i, dims);

    if(len != 0){
      ret(i) = prev.transpose()*b1*b2*adj_prev;
    }
    else{
      prev.resize(dims[1]);
      adj_prev.resize(dims[1]);
      for(int j=0; j<dims[1]; j++){
        prev(j) = b1(0,j);
        adj_prev(j) = b2(j,0);
      }
      ret(i) = prev.transpose()*adj_prev;
    }
  }

  return ret;
}



// double test_norm(const Tensor<complex<double>,4>& mps, int center){

//   double sum = 0;
//   double contr = 0;
//   int *config = new int[mps_size];
//   for(int i=0; i<mps_size; i++){
//     config[i] = 0;
//   }

//   bool first = true;

//   while(inc_bin_counter(config, mps_size) != -1){

//     if(first == true){
//       config[0] = 0;
//       first = false;
//     }
//     contr = pow(evaluate(mps, config, center),2);
//     sum += contr;
//     for(int i=0; i<mps_size; i++){
//       cout << config[i];
//     }
//     printf(", Prob: %f\n",contr);
//   }

//   return sum;
// }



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
int bin_to_int(int *x, int size){

  int sum = 0;
  for(int i=0; i<size; i++){
    sum += x[i]*pow(2,i);
  }
  return int(sum);
}


/*
  Returns two-point correlation function of local H btw points p1 and p2 for canonized mps with center c
  Will move center of mps if not at leftmost point, c will store center when done
*/
double two_pt_corr(const Tensor<complex<double>,4>& omps, const Tensor<complex<double>,2>& locH, int p1, int p2, int c){

  //initialize necessary structures
  int *dims;
  Tensor<complex<double>,2> prev(D,D);
  Tensor<complex<double>,3> site;
  Tensor<complex<double>,3> temp;
  Tensor<complex<double>,3> adj_site;
  Tensor<complex<double>,4> mps = omps;

  if(p1 == p2){
    return -1;      //infinite loop if they are the same
  }

  //ofstream file ("tpftest.txt");
  
  //start at leftmost point, put center here
  int i = min(p1,p2);
  while(c > i){
    mps = move_center(mps, c, false);
    c = c - 1;
  }
  while(c < i){
    mps = move_center(mps, c, true);
    c = c + 1;
  }

 

  //contract left end
  dims = get_dims(i,c);
  site.resize(dims[0],dims[1],spin_deg);
  temp.resize(dims[0], dims[1], spin_deg);
  adj_site.resize(dims[1],dims[0],spin_deg);
  for(int m=0; m<dims[0]; m++){
    for(int n=0; n<dims[1]; n++){
      for(int k=0; k<spin_deg; k++){
        site(m,n,k) = mps(i,m,n,k);
        adj_site(n,m,k) = conj(mps(i,m,n,k));
      }
    }
  }

  // file << "adj_SITE INITIAL \n";
  // for(int i=0; i<adj_site.dimension(0); i++){
  //   file << "\n";
  //   for(int j=0; j<adj_site.dimension(1); j++){
  //     file << "\n";
  //     for(int k=0; k<adj_site.dimension(2); k++){
  //       file << adj_site(i,j,k);
  //       file << ", ";
  //     }
  //   }
  // }

  Eigen::array<Eigen::IndexPair<int>,1> contr1 = {Eigen::IndexPair<int>(2,0)};
  temp = site.contract(locH,contr1);

  // file << "temp after contr1 \n";
  // for(int i=0; i<temp.dimension(0); i++){
  //   file << "\n";
  //   for(int j=0; j<temp.dimension(1); j++){
  //     file << "\n";
  //     for(int k=0; k<temp.dimension(2); k++){
  //       file << temp(i,j,k);
  //       file << ", ";
  //     }
  //   }
  // }
  // file << "\n";


  Eigen::array<Eigen::IndexPair<int>,2> contr2 = {Eigen::IndexPair<int>(2,2),Eigen::IndexPair<int>(0,1)};
  prev = temp.contract(adj_site,contr2);
  i++;


  Eigen::array<Eigen::IndexPair<int>,1> contr3 = {Eigen::IndexPair<int>(0,0)};

  //loop through sites between p1 and p2
  while(i != p1 && i != p2){

    dims = get_dims(i,c);
    site.resize(dims[0],dims[1],spin_deg);
    temp.resize(dims[0],dims[1],spin_deg);
    adj_site.resize(dims[1],dims[0],spin_deg);
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          site(m,n,k) = mps(i,m,n,k);
          adj_site(n,m,k) = conj(mps(i,m,n,k));
        }
      }
    }

    temp = prev.contract(site,contr3);          //contract prev with new site
    prev = temp.contract(adj_site, contr2);     //get new prev by contracting with adj

    i++;
  }

  //now just need to contract the right side
  dims = get_dims(i,c);
  site.resize(dims[0],dims[1],spin_deg);
  temp.resize(dims[0],dims[1],spin_deg);
  adj_site.resize(dims[1],dims[0],spin_deg);
  for(int m=0; m<dims[0]; m++){
    for(int n=0; n<dims[1]; n++){
      for(int k=0; k<spin_deg; k++){
        site(m,n,k) = mps(i,m,n,k);
        adj_site(n,m,k) = conj(mps(i,m,n,k));
      }
    }
  }

  // file << "prev\n";
  // for(int i=0; i<prev.dimension(0); i++){
  //   file << "\n";
  //   for(int j=0; j<prev.dimension(1); j++){

  //     file << prev(i,j);
  //     file << ", ";
      
  //   }
  // }
  // file << "\n\n\n";
  
  temp = prev.contract(site,contr3);

  // file << "\nSITE after contr3";
  // for(int i=0; i<site.dimension(0); i++){
  //   file << "\n";
  //   for(int j=0; j<site.dimension(1); j++){
  //     file << "\n";
  //     for(int k=0; k<site.dimension(2); k++){
  //       file << temp(i,j,k);
  //       file << ", ";
  //     }
  //   }
  // }

  site = temp.contract(locH,contr1);

  // file << "SITE after contr1";
  // for(int i=0; i<site.dimension(0); i++){
  //   file << "\n";
  //   for(int j=0; j<site.dimension(1); j++){
  //     file << "\n";
  //     for(int k=0; k<site.dimension(2); k++){
  //       file << site(i,j,k);
  //       file << ", ";
  //     }
  //   }
  // }


  Eigen::array<Eigen::IndexPair<int>,3> contr4 = {Eigen::IndexPair<int>(2,2),Eigen::IndexPair<int>(0,1),Eigen::IndexPair<int>(1,0)};
  Tensor<complex<double>,0> f = site.contract(adj_site,contr4);

  if(imag(f(0)) > pow(10,-10) || imag(f(0)) < -1*pow(10,-10)){
    printf("Imaginary TPF: %f, line ~1643\n",imag(f(0)));       //ensure result is real
  }

  return real(f(0));
}

/*
  writes probability distribution of z configs
  one per line, 00...00 -> 11...11
  J indicates coefficient in source TFIM Hamiltonian
*/
int write_distr(Tensor<complex<double>,4> mps, double J, int center){

  ofstream file (to_string(mps_size)+"Dist_"+to_string(J)+".txt");

  int config[mps_size] = {0};
  int j=0;
  complex<double> psi;
  // double sum = 0;

  for(int i=0; i<int(pow(spin_deg,mps_size)); i++){

    psi = evaluate(mps, config, center);
    // sum += real(psi*conj(psi));

    file << real(psi*conj(psi));
    file << "\n";

    if(i != int(pow(spin_deg,mps_size))){
      config[0]++;
      while(config[j] == spin_deg){
        config[j] = 0;
        config[j+1]++;
        j++;
      }
      j=0;
    }
  }

  // printf("Dist Norm Check: %f\n",sum);
  return 1;
}

/*
  writes probability distribution of z configs
  one per line, 00...00 -> 11...11
  J indicates coefficient in source TFIM Hamiltonian
*/
int write_wf(Tensor<complex<double>,4> mps, double J, int center){

  ofstream file (to_string(mps_size)+"WF_"+to_string(J)+".txt");

  int config[mps_size] = {0};
  int j=0;
  complex<double> psi;
  // double sum=0;

  for(int i=0; i<int(pow(spin_deg,mps_size)); i++){

    psi = evaluate(mps, config, center);

    file << abs(psi) << "," << arg(psi);
    file << "\n";

    // sum += real(psi*conj(psi));

    if(i != int(pow(spin_deg,mps_size))-1){
      config[0]++;
      while(config[j] == spin_deg){
        config[j] = 0;
        config[j+1]++;
        j++;
      }
      j=0;
    }
  }

  // printf("WF Norm Check: %f\n",sum);
  return 1;
}


/*
  creates canonized MPS given coefficient tensor in Z basis
  |psi> = Sum over sigma1 - sigmaL[ c(sigma1, ..., sigmaL)*|sigma1 ...sigmaL> ]
  creates fully left-canonized state
*/
// Tensor<complex<double>,4> createMPS(const Tensor<complex<double>,mps_size>& coef){

//   Tensor<complex<double>,4> ret(mps_size,D,D,spin_deg);
//   int *dims;
//   MatrixXcd U;
//   MatrixXcd S;
//   MatrixXcd V;
//   MatrixXcd psi(spin_deg, int(pow(spin_deg,mps_size-1)));

//   Eigen::JacobiSVD<MatrixXcd> svd;

//   //copy c tensor into psi, coupling all but first index into columns
//   int *x = new int[mps_size];
//   for(int i=0; i<mps_size; i++){    //structure to do coupling
//     x[i] = 0;
//   }
//   bool reset = true;
//   while(inc_bin_counter(x,mps_size) != -1){

//     if(reset == true){
//       x[0] = 0;
//       reset = false;
//     }
//     //printf("%d, %d\n",x[0],bin_to_int(&x[1], mps_size-1));
//     psi(x[0],bin_to_int(&x[1], mps_size-1)) = coef(x[0],x[1],x[2],x[3],x[4],x[5]);   //HARD CODED SYSTEM SIZE
//   }
//   delete[] x;

//   for(int i=0; i<mps_size-1; i++){

//     dims = get_dims(i, mps_size-1);
//     U.resize(psi.rows(), min(psi.rows(),psi.cols()));
//     S.resize(min(psi.rows(),psi.cols()), min(psi.rows(),psi.cols()));
//     V.resize(min(psi.rows(),psi.cols()), psi.cols());

//     //perform SVD on site matrix, assign U,S,V
//     svd.compute(psi, Eigen::ComputeThinU|Eigen::ComputeThinV);
//     S = svd.singularValues().asDiagonal();
//     U = svd.matrixU();
//     V = svd.matrixV().adjoint();

//     // std::cout << "psi:\n" << psi << "\n\n" << std::endl;
//     // std::cout << "U:\n" << U << "\n\n" << std::endl;
//     // std::cout << "S:\n" << S << "\n\n" << std::endl;
//     // std::cout << "V:\n" << V << "\n\n" << std::endl;

//     //copy U into ret MPS, decoupling index
//     for(int m=0; m<dims[0]; m++){
//       for(int n=0; n<dims[1]; n++){
//         for(int k=0; k<spin_deg; k++){
//           ret(i,m,n,k) = U(m*spin_deg + k,n);
//         }
//       }
//     }

//     //prepare psi for next round from SV
//     if(i != mps_size-2){
//       psi.resize(spin_deg*dims[1], pow(spin_deg, mps_size-i-2));

//       int *x = new int[mps_size-i-1];
//       for(int k=0; k<mps_size-i-1; k++){    //structure to do decoupling
//         x[k] = 0;
//       }

//       for(int k=0; k<dims[1]; k++){
//         bool reset = true;

//         while(inc_bin_counter(x,mps_size-i-1) != -1){

//           if(reset == true){
//             x[0] = 0;
//             reset = false;
//           }

//           psi(k*spin_deg + x[0], bin_to_int(&x[1],mps_size-i-2)) = S(k,k)*V(k,bin_to_int(x,mps_size-i-1));

//         }
//       }
//       delete[] x;
//     }
//     //or prepare final site if done
//     else{

//       //SV gets copied into last site, decoupling index
//       for(int m=0; m<dims[1]; m++){
//         for(int k=0; k<spin_deg; k++){
//           ret(mps_size-1,m,0,k) = S(m,m)*V(m,k);
//         }
//       }
//     }
//   }

//   return ret;
// }



/*
  Applies single-site operator O to every site of MPS mps (can. center at c)
  Used to convert basis of MPS
*/
Tensor<complex<double>,4> app_loc_O_all(const Tensor<complex<double>,4>& mps, int c, const Tensor<complex<double>,2>& O){

  Tensor<complex<double>,4> ret(mps_size,D,D,spin_deg);
  Tensor<complex<double>,3> site;
  Tensor<complex<double>,3> nsite;     //stores result of contraction ("new site")

  if(O.dimension(0) != spin_deg || O.dimension(1) != spin_deg){
    printf("Argument O is not single-site operator, line ~1969\n");
    return ret;
  }

  int *dims;
  Eigen::array<Eigen::IndexPair<int>,1> contr = {Eigen::IndexPair<int>(2,1)};

  for(int i=0; i<mps_size; i++){

    dims = get_dims(i, c);
    site.resize(dims[0], dims[1], spin_deg);
    nsite.resize(dims[0], dims[1], spin_deg);

    //copy site tensor from mps to be contracted
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          site(m,n,k) = mps(i,m,n,k);
        }
      }
    }

    nsite = site.contract(O,contr);

    //copy contracted site into ret MPS
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          ret(i,m,n,k) = nsite(m,n,k);
        }
      }
    }
  }

  return ret;
}


/*
  Checks that input mps is canonized about center
  Should return all identity matrices if true
*/
int check_canon(Tensor<complex<double>,4> mps, int center){

  Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps, center);

  //check mps is in canonical form
  MatrixXcd site;
  MatrixXcd adj_site;
  MatrixXcd prod;
  MatrixXcd result;
  int *dims;
  printf("Check left canonization (should all be identity)\n\n");
  for(int i=0; i<center; i++){
    dims = get_dims(i,center);
    site.resize(dims[0],dims[1]);
    adj_site.resize(dims[1],dims[0]);
    prod.resize(dims[1],dims[1]);
    result.resize(dims[1],dims[1]);
    result.setZero();
    for(int k=0; k<spin_deg; k++){
      site = get_bond_matr(mps,i,k,dims);
      // printf("Site:\n");
      // std::cout << site << std::endl;
      adj_site = get_adj_bond_matr(adj,i,k,dims);
      // printf("Adjoint site:\n");
      //std::cout << adj_site << std::endl;
      prod = adj_site*site;
      for(int m=0; m<dims[1]; m++){
        for(int n=0; n<dims[1]; n++){
          result(m,n) += prod(m,n);
        }
      }
    }
    std::cout << result << std::endl;
  }
  printf("Check right canonization (should all be identity)\n\n");
  for(int i=mps_size-1; i>center; i--){
    dims = get_dims(i,center);
    site.resize(dims[0],dims[1]);
    adj_site.resize(dims[1],dims[0]);
    prod.resize(dims[0],dims[0]);
    result.resize(dims[0],dims[0]);
    result.setZero();
    for(int k=0; k<spin_deg; k++){
      site = get_bond_matr(mps,i,k,dims);
      // printf("Site:\n");
      // std::cout << site << std::endl;
      adj_site = get_adj_bond_matr(adj,i,k,dims);
      // printf("Adjoint site:\n");
      // std::cout << adj_site << std::endl;
      prod = site*adj_site;
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<dims[0]; n++){
          result(m,n) += prod(m,n);
        }
      }
    }
    std::cout << result << std::endl;
  }

  return 1;
}




/*
  Calculates overlap with RBM given samples and corresponding unnormalized probabilities
*/
int RBM_ovlp(const Tensor<complex<double>,4>& mps, int c, float J, int n, int run, int N){

  string sJ;
  if(J == 0 || J == 1 || J == 2){
    sJ = to_string((int)J);
  }
  else{
    sJ = to_string(J);
    sJ = sJ.substr(0,3);
  }

  //Estimate Z of RBM
  string path = "./GenSamp+P30,20/"+sJ+"_"+to_string(n)+"_"+to_string(run)+".txt";
  ifstream file (path);
  string line;
  int *config = new int[mps_size];

  // double rec = 0;   //estimated value will be 1/Z

  // if(file.is_open()){
  //   while(getline(file, line)){
  //     string conf = line.substr(0,mps_size);
  //     string prob = line.substr(mps_size+1);

  //     for(int i=0; i<mps_size; i++){
  //       config[i] = (int)conf[i]-48;
  //     }

  //     double p = stod(prob);

  //     rec += (pow(abs(evaluate(mps, config, c)),2)/p)/N;

  //   }
  // }
  // else{
  //   printf("Input file not opened 1\n");
  // }

  // double Z = 1/rec;
  // printf("Z estimated\n");

  //Calculate Overlap
  file.close();
  ifstream ifile (path);
  double ovlp = 0;
  if(ifile.is_open()){
    while(getline(ifile, line)){
      string conf = line.substr(0,mps_size);
      string prob = line.substr(mps_size+1);

      for(int i=0; i<mps_size; i++){
        config[i] = (int)conf[i]-48;
      }

      double p = stod(prob);

      //ovlp += (abs(evaluate(mps,config,c))/(sqrt(p/Z)))/N;
      ovlp += (abs(evaluate(mps,config,c))/p)/N;

    }
  }
  else{
    printf("Input file not opened 2\n");
  }
  file.close();

  ofstream ofile("OvlpData30,20/"+sJ+"_"+to_string(n)+"_"+to_string(run)+".txt");
  ofile << to_string(ovlp);
  ofile.close();

  return 1;
}
/*
  Finds inner product of mps centered at c with single site operator O applied at index site
*/
// complex<double> loc_O_ip(const Tensor<comples<double>,4> mps, const Tensor<complex<double>,2> O, int site, int c){

//   int *dims = get_dims(c,c);

//   Tensor<complex<double>,3> site(dims[0],dims[1],spin_deg);
//   Tensor<complex<double>,3> adj_site(dims[1],dims[0],spin_deg);

//   return 


// }


//Older tests and experiments done when first developing the code


// int main(){

    //Hamiltonian parameters
    // J<0 is ferromagnetic (same J used in Heisenberg and Ising Hs)
    // double J=0;
    // double h=-1;

    // Tensor<complex<double>,2> Z(2,2);
    // Z.setZero();
    // Z(0,0) = C(1,0);
    // Z(1,1) = C(-1,0);

    // Tensor<complex<double>,2> X(2,2);
    // X.setZero();
    // X(0,1) = C(1,0);
    // X(1,0) = C(1,0);

    // Tensor<complex<double>,2> Had(2,2);
    // Had(0,0) = C(1/sqrt(2),0);
    // Had(0,1) = C(1/sqrt(2),0);
    // Had(1,0) = C(1/sqrt(2),0);
    // Had(1,1) = C(-1/sqrt(2),0);

    // //Unitary to go between Z and Y basis
    // Tensor<complex<double>,2> ZtoY(2,2);
    // ZtoY(0,0) = C(1/sqrt(2),0);
    // ZtoY(0,1) = C(1/sqrt(2),0);
    // ZtoY(1,0) = C(1/sqrt(2),M_PI);
    // ZtoY(1,1) = C(-1/sqrt(2),M_PI);

    //MPO of sum of single site sigma Xs everywhere, multiplied by h
    // Tensor<complex<double>,5> Xs(mps_size,3,3,spin_deg,spin_deg);
    // Xs.setZero();
    // for(int i=0; i<mps_size; i++){
    //     if(i == 0){
    //         Xs(i,0,0,0,1) = C(h,0);
    //         Xs(i,0,0,1,0) = C(h,0);
    //         Xs(i,0,2,0,0) = C(1,0);
    //         Xs(i,0,2,1,1) = C(1,0);
    //     }
    //     else if(i == mps_size-1){
    //         Xs(i,0,0,0,0) = C(1,0);
    //         Xs(i,0,0,1,1) = C(1,0);
    //         Xs(i,2,0,0,1) = C(h,0);
    //         Xs(i,2,0,1,0) = C(h,0);
    //     }
    //     else{
    //         Xs(i,0,0,0,0) = C(1,0);
    //         Xs(i,0,0,1,1) = C(1,0);
    //         Xs(i,2,0,0,1) = C(h,0);
    //         Xs(i,2,0,1,0) = C(h,0);
    //         Xs(i,2,2,0,0) = C(1,0);
    //         Xs(i,2,2,1,1) = C(1,0);
    //     }
    // }


    //prepare simple Hamiltonian 
    // Tensor<complex<double>,5> Sz(mps_size,3,3,2,2);
    // Sz.setZero();
    // for(int i=0; i<mps_size; i++){
    //     if(i == 0){
    //         Sz(i,0,1,0,0) = C(J,0);
    //         Sz(i,0,1,1,1) = C(-J,0);
    //         Sz(i,0,2,0,0) = C(1,0);
    //         Sz(i,0,2,1,1) = C(1,0);
    //     }
    //     else if(i == mps_size-1){
    //         Sz(i,0,0,0,0) = C(1,0);
    //         Sz(i,0,0,1,1) = C(1,0);
    //         Sz(i,1,0,0,0) = C(1,0);
    //         Sz(i,1,0,0,0) = C(-1,0);
    //     }
    //     else{
    //         Sz(i,0,0,0,0) = C(1,0);
    //         Sz(i,0,0,1,1) = C(1,0);
    //         Sz(i,1,0,0,0) = C(1,0);
    //         Sz(i,1,0,1,1) = C(-1,0);
    //         Sz(i,2,1,0,0) = C(J,0);
    //         Sz(i,2,1,1,1) = C(-J,0);
    //         Sz(i,2,2,0,0) = C(1,0);
    //         Sz(i,2,2,1,1) = C(1,0);
    //     }
    // }

    // Tensor<complex<double>,5> heis(mps_size,5,5,2,2);
    // heis.setZero();
    // for(int i=0; i<mps_size; i++){
    //     if(i == 0){
    //         heis(i,0,1,1,0) = C(J,0);
    //         heis(i,0,2,0,1) = C(J,0);
    //         heis(i,0,3,0,0) = C(J,0);
    //         heis(i,0,3,1,1) = C(-J,0);
    //         heis(i,0,4,0,0) = C(1,0);
    //         heis(i,0,4,1,1) = C(1,0);
    //     }
    //     else if(i == mps_size-1){
    //         heis(i,0,0,0,0) = C(1,0);
    //         heis(i,0,0,1,1) = C(1,0);
    //         heis(i,1,0,0,1) = C(2,0);
    //         heis(i,2,0,1,0) = C(2,0);
    //         heis(i,3,0,0,0) = C(1,0);
    //         heis(i,3,0,1,1) = C(-1,0);
    //     }
    //     else{
    //         heis(i,0,0,0,0) = C(1,0);
    //         heis(i,0,0,1,1) = C(1,0);
    //         heis(i,1,0,0,1) = C(2,0);
    //         heis(i,2,0,1,0) = C(2,0);
    //         heis(i,3,0,0,0) = C(1,0);
    //         heis(i,3,0,1,1) = C(-1,0);
    //         heis(i,4,1,1,0) = C(J,0);
    //         heis(i,4,2,0,1) = C(J,0);
    //         heis(i,4,3,0,0) = C(J,0);
    //         heis(i,4,3,1,1) = C(-J,0);
    //         heis(i,4,4,0,0) = C(1,0);
    //         heis(i,4,4,1,1) = C(1,0);
    //     }
    // }

    // Tensor<complex<double>,5> I_mpo(mps_size,1,1,spin_deg,spin_deg);
    // I_mpo.setZero();
    // for(int i=0; i<mps_size; i++){
    //     I_mpo(i,0,0,0,0) = C(1,0);
    //     I_mpo(i,0,0,1,1) = C(1,0);
    // }

    // Tensor<complex<double>,5> TFIM(mps_size,3,3,spin_deg,spin_deg);
    // TFIM.setZero();
    // for(int i=0; i<mps_size; i++){
    //     if(i == 0){
    //         TFIM(i,0,0,0,1) = C(h,0);
    //         TFIM(i,0,0,1,0) = C(h,0);
    //         TFIM(i,0,1,0,0) = C(J,0);
    //         TFIM(i,0,1,1,1) = C(-J,0);
    //         TFIM(i,0,2,0,0) = C(1,0);
    //         TFIM(i,0,2,1,1) = C(1,0);
    //     }
    //     if(i == mps_size-1){
    //         TFIM(i,0,0,0,0) = C(1,0);
    //         TFIM(i,0,0,1,1) = C(1,0);
    //         TFIM(i,1,0,0,0) = C(1,0);
    //         TFIM(i,1,0,1,1) = C(-1,0);
    //         TFIM(i,2,0,0,1) = C(h,0);
    //         TFIM(i,2,0,1,0) = C(h,0);
    //     }
    //     else{
    //         TFIM(i,0,0,0,0) = C(1,0);
    //         TFIM(i,0,0,1,1) = C(1,0);
    //         TFIM(i,1,0,0,0) = C(1,0);
    //         TFIM(i,1,0,1,1) = C(-1,0);
    //         TFIM(i,2,0,0,1) = C(h,0);
    //         TFIM(i,2,0,1,0) = C(h,0);
    //         TFIM(i,2,1,0,0) = C(J,0);
    //         TFIM(i,2,1,1,1) = C(-J,0);
    //         TFIM(i,2,2,0,0) = C(1,0);
    //         TFIM(i,2,2,1,1) = C(1,0);
    //     }
    // }
    

    // //test overlap

    // Tensor<complex<double>,4> up(mps_size,D,D,spin_deg);
    // up.setZero();

    // for(int i=0; i<mps_size; i++){
    //     if(i != 0 || i != mps_size-1){
    //         for(int n=0; n<D; n++){
    //             up(i,n,n,0) = 1;
    //         }    
    //     }
    //     else{
    //         up(i,0,0,0) = 1;
    //     }
    // }

    // double sum = 0;
    // VectorXd state(int(pow(spin_deg,mps_size)));


    // Tensor<complex<double>,4> upcan(mps_size,D,D,spin_deg);
    // upcan = mps_mixed_canon(up,2);
    // //printf("Overlap after canonizing(ideally 1): %f\n",overlap(upcan,upcan,2));

    // int *x = new int[mps_size];
    // for(int i=0; i<mps_size; i++){    
    //     x[i] = 0;
    // }

    
    // //initialize canonized mps
    // Tensor<complex<double>,4> mps(mps_size,D,D,spin_deg);
    // int center = 4;
    // mps.setRandom();
    // mps = mps_mixed_canon(mps,center);
    // mps = normalize(mps,center);
    // // printf("MPS Successfully Created\n");
    // // complex<double> eval = evaluate(mps, x, center);
    // // printf("Eval initially: %f + i%f\n",real(eval), imag(eval));
    // complex<double> E = inner_product(mps,TFIM,center);
    // printf("E initially: %f + i%f\n\n",real(E), imag(E));

    // mps = move_center(mps,center,true);
    // // eval = evaluate(mps, x, center+1);
    // // printf("Eval after right move: %f + i%f\n",real(eval), imag(eval));
    // E = inner_product(mps,TFIM,center+1);
    // printf("E after right move: %f + i%f\n\n",real(E), imag(E));

    // mps = move_center(mps,center+1,false);
    // // eval = evaluate(mps, x, center);
    // // printf("Eval after left move: %f + i%f\n",real(eval), imag(eval));
    // E = inner_product(mps,TFIM,center);
    // printf("E after left move: %f + i%f\n\n",real(E), imag(E));

    // complex<double> ovlp = overlap(mps, mps, -1);
    // printf("Ovlp initially: %f + i%f\n",real(ovlp), imag(ovlp));

    // // sum = overlap(mps, mps, -1);
    // // printf("Overlap before normalization: %f\n",sum);

    // Tensor<complex<double>,4> norm(mps_size,D,D,spin_deg);
    // norm = normalize(mps,-1);
    // eval = evaluate(norm, x, -1);
    // printf("Eval after normalization: %f + i%f\n",real(eval), imag(eval));
    // ovlp = overlap(norm, norm, -1);
    // printf("Ovlp after norm: %f + i%f\n",real(ovlp), imag(ovlp));

    

    // //put mps in canonical form
    // Tensor<complex<double>,4> can(mps_size,D,D,spin_deg);
    // int center = 3;
    // // complex<double> eval = evaluate(norm, x, -1);
    // // printf("%f + i%f\n",real(eval), imag(eval));
    // can = mps_mixed_canon(mps, center);
    // eval = evaluate(can, x, center);
    // printf("Eval after can: %f + i%f\n",real(eval), imag(eval));
    // ovlp = overlap(can, can, center);
    // printf("Ovlp after can: %f + i%f\n",real(ovlp), imag(ovlp));


    // //printf("Normalized MPS put in canonical form\n");
    // // complex<double> ovlp = overlap(can, can, center);
    // // printf("Overlap of canon. MPS: %f + i%f\n",real(ovlp), imag(ovlp));
    // can = normalize(can, center);
    // eval = evaluate(can, x, center);
    // printf("Eval after norm and can: %f + i%f\n",real(eval), imag(eval));
    // ovlp = overlap(can, can, center);
    // printf("Ovlp after norm and can: %f + i%f\n",real(ovlp), imag(ovlp));


    // // complex<double> ip = inner_product(can, TFIM, center);
    // // printf("Inner product with TFIM: %f + i%f\n",real(ip), imag(ip));

    // Tensor<complex<double>,4> adj(mps_size,D,D,spin_deg);
    // adj = t_adjoint(can, center);
    


    // sum = inner_product(can,I_mpo,center);
    // printf("Inner product function: %f\n",sum);
    // sum = overlap(can, can, center);
    // printf("Overlap function: %f\n",sum);

    // Tensor<complex<double>,4> moved(mps_size,D,D,spin_deg);
    // moved = move_center(can,center,false);
    // printf("Overlap after moving center: %f\n",overlap(can,moved,center-1));
    
  

    // int* c = new int;
    // Tensor<complex<double>,5> TFIM;
    // TFIM = make_TFIM_H(J, h);

    // Tensor<complex<double>,4> ground(mps_size,D,D,spin_deg);
    // ground = iter_ground_state_search(TFIM,c);
    // complex<double> energy = inner_product(ground,TFIM,*c);
    // printf("Ground state energy: %f + i%f\n",real(energy),imag(energy));
    //printf("%f\n", abs(overlap(ground, ground, *c)));
    //MPS_samp_plus_p(ground, 100, J, *c);


    // ofstream file (to_string(mps_size)+"DMRGobsA_"+to_string(-J)+".txt");
    // for(int i=1; i<mps_size; i++){
    //     file << two_pt_corr(ground, Z, 0, i,*c);
    //     file << "\n";
    //     file << two_pt_corr(ground, X, 0, i,*c);
    //     file << "\n";
    // }


    // // energy = inner_product(ground,Xs,*c);
    // // printf("Ground state energy: %f + i%f\n",real(energy),imag(energy));

    // // Tensor<complex<double>,4> Xground(mps_size,D,D,spin_deg);
    // // Xground = app_loc_O_all(ground, *c, Had);

    // Tensor<complex<double>,4> Yground(mps_size,D,D,spin_deg);
    // Yground = app_loc_O_all(ground, *c, ZtoY);

    
    // write_wf(ground, -J, *c);
    // write_distr(ground, -J, *c);
    // int n[] = {100, 500, 1000, 5000, 10000, 50000};

    //MPS_samp(ground, 50000, -J, *c);

    // for(int i=0; i<int(sizeof(n)/sizeof(n[0])); i++){
    //     MPS_samp(ground, n[i], -J, *c);
    // }
    
    
    // printf("First set of Obs calculated");

    // ofstream file1 (to_string(mps_size)+"DMRGobs_"+to_string(J/h)+".txt");
    // file1 << two_pt_corr(ground, X, 0, 1,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, X, 0, 2,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, X, 0, 3,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, X, 1, 2,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, X, 1, 3,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, Z, 0, 1,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, Z, 0, 2,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, Z, 0, 3,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, Z, 1, 2,*c);
    // file1 << "\n";
    // file1 << two_pt_corr(ground, Z, 1, 3,*c);



    // printf("Z TPF <%d,%d>: %f\n", 0, 1, two_pt_corr(ground, Z, 0, 1,*c));
    // printf("Z TPF <%d,%d>: %f\n", 0, 2, two_pt_corr(ground, Z, 0, 2,*c));
    // printf("Z TPF <%d,%d>: %f\n", 0, 3, two_pt_corr(ground, Z, 0, 3,*c));
    // printf("Z TPF <%d,%d>: %f\n", 1, 2, two_pt_corr(ground, Z, 1, 2,*c));
    // printf("Z TPF <%d,%d>: %f\n", 1, 3, two_pt_corr(ground, Z, 1, 3,*c));

    // printf("X TPF <%d,%d>: %f\n", 0, 1, two_pt_corr(ground, X, 0, 1,*c));
    // printf("X TPF <%d,%d>: %f\n", 0, 2, two_pt_corr(ground, X, 0, 2,*c));
    // printf("X TPF <%d,%d>: %f\n", 0, 3, two_pt_corr(ground, X, 0, 3,*c));
    // printf("X TPF <%d,%d>: %f\n", 1, 2, two_pt_corr(ground, X, 1, 2,*c));
    // printf("X TPF <%d,%d>: %f\n", 1, 3, two_pt_corr(ground, X, 1, 3,*c));

    // printf("X TPF <%d,%d>: %f\n", 0, 1, two_pt_corr(ground, X, 0, 1,c));
    // printf("Z TPF <%d,%d>: %f\n", 0, 1, two_pt_corr(ground, Z, 0, 1,c));
    // for(int i=0; i<mps_size-1; i++){
    //     printf("X TPF <%d,%d>: %f\n", i, i+1, two_pt_corr(ground, X, i, i+1,*c));
    //     printf("Z TPF <%d,%d>: %f\n", i, i+1, two_pt_corr(ground, Z, i, i+1,*c));
    // }
   // printf("X TPF <01>: %f\n", two_pt_corr(ground, X, 1, 2,c));

    // printf("Test Normalization: %f\n", overlap(ground,ground,*c));
    // printf("Test: %f\n",test_norm(ground, *c));

    //sample(ground, 100, *c);
    // for(int i=8; i<16; i++){
    //     sample(ground,1000*i,*c);
    // }
    //write_distr(ground, *c);

    
    // printf("2P Correlation Test:\n");
    //printf("1 and 2: %f\n",two_pt_corr(ground,Z,1,2,c));
    //printf("1 and 5: %f\n",two_pt_corr(ground,Z,0,5,c));


    //coefficient tensor for signed GHZ state, must hard code system size if changing it
    // Tensor<complex<double>,6> csGHZ(2,2,2,2,2,2);
    // csGHZ.setZero();
    // csGHZ(0,0,0,0,0,0) = C(1/sqrt(2),0);
    // csGHZ(1,1,1,1,1,1) = C(-1/sqrt(2),0);

    // Tensor<complex<double>,4> sGHZ(mps_size,D,D,spin_deg);        //MPS of signed GHZ state   |0...0> - |1...1>
    // sGHZ = createMPS(csGHZ);
    // *c = 0;
    // sGHZ = app_loc_O_all(sGHZ, *c, ZtoY);

    



    // //coefficient tensor for phased GHZ state, must hard code system size if changing it
    // Tensor<complex<double>,6> ciGHZ(2,2,2,2,2,2);
    // ciGHZ.setZero();
    // ciGHZ(0,0,0,0,0,0) = C(1/sqrt(2),0);
    // ciGHZ(1,1,1,1,1,1) = C(1/sqrt(2),M_PI/2);

    // Tensor<complex<double>,4> iGHZ(mps_size,D,D,spin_deg);        //MPS of phased GHZ state   |0...0> + i|1...1>
    // iGHZ = createMPS(ciGHZ);
    // *c = 0;
    // // write_wf(iGHZ, *c);
    // // write_distr(iGHZ, *c);
    // iGHZ = app_loc_O_all(iGHZ, *c, ZtoY);

    // int n[] = {100, 250, 500, 750, 1000, 2500, 5000, 7500, 10000};
    // // int n[] = {100};

    // //sample(ground, 400, *c);

    // for(int i=0; i<int(sizeof(n)/sizeof(n[0])); i++){
    //     sample(iGHZ, n[i], *c);
    // }

    //coefficient tensor for the W state, must be hard coded to system size
    // Tensor<complex<double>,6> cW(2,2,2,2,2,2);
    // cW.setZero();
    // cW(1,0,0,0,0,0) = C(1/sqrt(6),0);
    // cW(0,1,0,0,0,0) = C(1/sqrt(6),0);
    // cW(0,0,1,0,0,0) = C(1/sqrt(6),0);
    // cW(0,0,0,1,0,0) = C(1/sqrt(6),0);
    // cW(0,0,0,0,1,0) = C(1/sqrt(6),0);
    // cW(0,0,0,0,0,1) = C(1/sqrt(6),0);

    // Tensor<complex<double>,4> W(mps_size,D,D,spin_deg);
    // W = createMPS(cW);

    // Tensor<complex<double>,4> xGHZ(mps_size,D,D,spin_deg);
    // xGHZ = app_loc_O_all(GHZ, mps_size-1, Had);


    //for testing distributions of generated MPSs
    
    // int *x = new int[mps_size];
    // for(int i=0; i<mps_size; i++){    //structure to do coupling
    //     x[i] = 0;
    // }
    // bool reset = true;
    // complex<double> psi;
    // while(inc_bin_counter(x,mps_size) != -1){

    //     if(reset == true){
    //     x[0] = 0;
    //     reset = false;
    //     }
    //     psi = evaluate(GHZ,x,mps_size-1);
    //     printf("%d, %f + %fi\n",bin_to_int(x,mps_size),abs(psi),arg(psi));
    // }
// }

    