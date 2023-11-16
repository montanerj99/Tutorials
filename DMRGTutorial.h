#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <sstream>
#include <cmath>
#include <iostream>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

using namespace std;
using Eigen::Tensor;
using Eigen::MatrixXd;
using Eigen::VectorXd;

//Global variables   
const int D = {10};
const int spin_deg = {2};
const int mps_size = {20};


//function declarations
double evaluate(const Tensor<double,4>& mps, int *config, int center);
VectorXd get_state_vector(const Tensor<double,4>& mps, int center);
int min(int a, int b);
int *get_dims(int site, int center);
Tensor<double,4> mps_mixed_canon(const Tensor<double,4>& mps, int site);
Tensor<double,4> t_adjoint(const Tensor<double,4>& mps, int center);
MatrixXd get_adj_bond_matr(const Tensor<double,4>& mps, int site, int phys_index, int center);
MatrixXd get_bond_matr(const Tensor<double,4>& mps, int site, int phys_index, int center);
Tensor<double,4> normalize(const Tensor<double,4>& mps, int center);
double overlap(const Tensor<double,4>& mps2, const Tensor<double,4>& mps, int center);
Tensor<double,4> move_center(const Tensor<double,4>& mps, int center, bool move_right);
MatrixXd couple_index(const Tensor<double,3>& site, bool move_right, int center, int loc);
double inner_product(const Tensor<double,4>& mps, const Tensor<double,5> mpo, int center);
Tensor<double,4> opt_site(const Tensor<double,5>& mpo, const Tensor<double,4> mps, int center);
Tensor<double,3> compute_L(const Tensor<double,5>& mpo, const Tensor<double,4>& mps, const Tensor<double,4>& adj, int center);
Tensor<double,3> compute_R(const Tensor<double,5>& mpo, const Tensor<double,4>& mps, const Tensor<double,4>& adj, int center);
Tensor<double,4> iter_ground_state_search(const Tensor<double,5>& mpo, Tensor<double,4> mps, int* center);


/*
  Evaluate an mps for a given physical configuration
  mps is in canonical form with center passed as input
*/
double evaluate(const Tensor<double,4>& mps, int *config, int center){

  //store  in this matrix, set equal to the identity
  MatrixXd prev(1,2);
  prev(0,0) = mps(0,0,0,config[0]);
  prev(0,1) = mps(0,0,1,config[0]);

  //stores bond matrix being multiplied and current product
  MatrixXd t;
  MatrixXd prod;

  for(int i=1; i<mps_size; i++){

    int *dims = NULL;
    dims = get_dims(i, center);

    //resize matrices to store the product
    t.resize(dims[0],dims[1]);
    prod.resize(1,dims[1]);
    t = get_bond_matr(mps, i, config[i], center);

    //multiply bond matrix with current product
    prod = prev*t;
    prev.resize(1,dims[1]);
    for(int j=0; j<dims[1]; j++){
        prev(0,j) = prod(0,j);
    }
  }

  return prod(0,0);
}

/*
  Returns state vector of mps by evaluating for every configuration
*/
VectorXd get_state_vector(const Tensor<double,4>& mps, int center){

  VectorXd ret(int(pow(spin_deg,mps_size)));
  int config[mps_size] = {0};
  int j=0;

  for(int i=0; i<int(pow(spin_deg,mps_size)); i++){

    ret(i) = evaluate(mps, config, center);

    config[0]++;
    while(config[j] == spin_deg){
      config[j] = 0;
      config[j+1]++;
      j++;
    }
    j=0;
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
  Returns the dimensions of a bond matrix at given site in a mixed-canonized mps
  output is given as a tuple with first value being # rows, second is # cols
  use center = -1 if mps is uncanonized
*/
int *get_dims(int site, int center){

  int *ret = NULL;
  ret = new int[2];

  //if uncanonized, trivial dimensions
  if(center == -1){
    if(site == 0){
      ret[0] = 1;
      ret[1] = D;
    }
    if(site == mps_size-1){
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
  mps must be in canonized form with center passed as input
*/
MatrixXd get_bond_matr(const Tensor<double,4>& mps, int site, int phys_index, int center){

  int *dims = NULL;
  dims = get_dims(site, center);
  MatrixXd ret(dims[0],dims[1]);

  //ensure get_dims was successful
  if(dims[0] == -1){
    ret(0,0) = -1;
    return ret;
  }

  for(int i=0; i<dims[0]; i++){
    for(int j=0; j<dims[1]; j++){
      ret(i,j) = mps(site,i,j,phys_index);
    }
  }
  return ret;
}

/*
  returns bond matrix at given site and physical index for an adjoint mps (different dims)
  input mps in canonical form with center passed as input
*/
MatrixXd get_adj_bond_matr(const Tensor<double,4>& mps, int site, int phys_index, int center){
  
  int *dims = NULL;
  dims = get_dims(site, center);
  MatrixXd ret(dims[1],dims[0]);

  //ensure get_dims was successful
  if(dims[0] == -1){
    ret(0,0) = -1;
    return ret;
  }

  for(int i=0; i<dims[1]; i++){
    for(int j=0; j<dims[0]; j++){
      ret(i,j) = mps(site,i,j,phys_index);
    }
  }
  return ret;
}

/*
  returns mps in mixed canonized form with adjoint taken on all bond matrices
  first/last sites will switch from row/column vector to column/row vector
  input center = -1 is mps is uncanonized
*/
Tensor<double,4> t_adjoint(const Tensor<double,4>& mps, int center){

  MatrixXd b;
  Tensor<double,4> t(mps_size,D,D,spin_deg);
  int *dims = NULL;

  //ensure valid center, cannot be an end point
  if(center < -1 || center > mps_size-1){
    t(0,0,0,0) = -1;
    return t;
  }

  //loop through sites and physical index
  for(int i=0; i<mps_size; i++){

    dims = get_dims(i, center);
    b.resize(dims[0],dims[1]);

    for(int j=0; j<spin_deg; j++){

      //get current bond matrix in loop, take adjoint
      b = get_bond_matr(mps, i, j, center);
      for(int m=0; m<dims[0]; m++){
        for(int n=0; n<dims[1]; n++){
          t(i,n,m,j) = b(m,n);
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
Tensor<double,4> normalize(const Tensor<double,4>& mps, int center){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);
  double mag = overlap(mps,mps,center);
  for(int i=0; i<mps_size; i++){
    for(int m=0; m<D; m++){
      for(int n=0; n<D; n++){
        for(int k=0; k<spin_deg; k++){
          ret(i,m,n,k) = mps(i,m,n,k)/pow(mag,1.0/(2*mps_size));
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
double overlap(const Tensor<double,4>& mps2, const Tensor<double,4>& mps, int center){

  Tensor<double,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps2, center);

  if(adj(0,0,0,0) == -1){
    return -1;
  }

  int *dims = NULL;

  //structs to store matrices for multiplication
  MatrixXd tot;
  MatrixXd b1;
  MatrixXd b2;
  MatrixXd pr;

  //stores results of multiplication before summation
  Tensor<double,3> temp(D,D,spin_deg);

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
        VectorXd r(dims[0]);
        VectorXd c(dims[0]);
        for(int k=0; k<dims[0]; k++){
          r(k) = adj(i,0,k,j);
          c(k) = mps(i,k,0,j);
        }

        //perform multiplication
        VectorXd p(dims[0]);
        p = tot*c;
        temp(0,0,j) = r.adjoint()*p;
      }

      //otherwise just perform multiplication with previous result and current bond matrices
      else{

        //resize necessary matrices
        b1.resize(dims[1],dims[0]);
        b2.resize(dims[0],dims[1]);
        pr.resize(dims[1],dims[1]);

        b1 = get_adj_bond_matr(adj,i,j,center);   
        b2 = get_bond_matr(mps,i,j,center);
        pr = b1*tot*b2;
        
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
    tot.setZero(dims[1],dims[1]);
    for(int j=0; j<spin_deg; j++){
      for(int m=0; m<dims[1]; m++){
        for(int n=0; n<dims[1]; n++){
          tot(m,n) += temp(m,n,j);
        }
      }
    }
  }
  //return final sum
  return tot(0,0);
}


/*
  Puts input mps in mixed canonical form around input site index
*/
Tensor<double,4> mps_mixed_canon(const Tensor<double,4>& mps, int center){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);
  MatrixXd U;
  MatrixXd S;
  MatrixXd V;
  MatrixXd site(spin_deg,D);

  //SV stores contraction of S and V matrices in a Tensor
  //will use same struct for right canonization even though it's technically US
  Tensor<double,2> SV;
  Tensor<double,3> next(D,D,spin_deg);
  //SV contracted with next to produce prod
  //one for left (l) and right(r) canonization
  Tensor<double,3> lprod;
  Tensor<double,3> rprod;

  Eigen::JacobiSVD<MatrixXd> svd;
  Eigen::array<Eigen::IndexPair<int>,1> dims = {Eigen::IndexPair<int>(1,0)};

  //copy initial site in mps into site matrix
  //couple physical index with row index
  for(int i=0; i<D; i++){
    for(int j=0; j<spin_deg; j++){
      site(j,i) = mps(0,0,i,j);
    }
  }

  //PERFORM LEFT CANONIZATION
  for(int i=0; i<center; i++){

    //fist couple site will have rectangular bond matrices
    if(pow(spin_deg,i) < D){

      //resize necessary matrices
      U.resize(pow(spin_deg,i+1),min(D,pow(spin_deg,i+1)));
      S.resize(min(D,pow(spin_deg,i+1)),min(D,pow(spin_deg,i+1)));
      V.resize(min(D,pow(spin_deg,i+1)),D);

      //if not first iteration, copy previous result tensor into site matrix
      //coupling physical index with the row index
      if(i != 0){
        site.resize(int(pow(spin_deg,i+1)),D);
        for(int m=0; m<pow(spin_deg,i); m++){
          for(int n=0; n<site.cols(); n++){
            for(int k=0; k<spin_deg; k++){
              site( int(U.cols()/spin_deg)*k + m, n) = lprod(m,n,k);
            }
          }
        }
      }

      //perform SVD on site matrix, assign U,S,V
      svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();

      //case if site is last non-square matrix from left in canonized mps
      if(pow(spin_deg,i+1) >= D){

        //In this case S.rows > S.cols so we can discard all but the first D columns of U

        //Copy just first D columns of U into ret tensor, uncouple physical index from row index
        for(int m=0; m<pow(spin_deg,i); m++){
          for(int n=0; n<D; n++){
            for(int k=0; k<spin_deg; k++){
              ret(i,m,n,k) = U(k*int(U.cols()/spin_deg) + m, n);
            }
          }
        }

        //fill SV tensor from S and V matrices
        SV = Tensor<double,2>(D,D);
        for(int m=0; m<D; m++){
          for(int n=0; n<D; n++){
            SV(m,n) = S(m,m)*V(m,n);
          }
        }

        //resize matrices for the remaining iterations
        U.resize(spin_deg*D,D);
        S.resize(D,D);
        V.resize(D,D);
        site.resize(spin_deg*D,D);
        lprod = Tensor<double,3>(D,D,spin_deg);

      }
      //case if next site in canonized mps is also non-square
      else{

        //copy U into ret Tensor, uncouple physical index
        for(int m=0; m<pow(spin_deg,i); m++){
          for(int n=0; n<U.cols(); n++){
            for(int k=0; k<spin_deg; k++){
              ret(i,m,n,k) = U(k*int(U.cols()/spin_deg) + m, n);
            }
          }
        }

        //fill SV tensor from S and V matrices
        SV = Tensor<double,2>(pow(spin_deg,i+1),D);
        for(int m=0; m<SV.dimension(0); m++){
          for(int n=0; n<SV.dimension(1); n++){
            SV(m,n) = V(m,n)*S(m,m);
          }
        }
      }
    }

  
    //general case for square DxD bond matrix
    else{

      //copy previous result to site matrix, coupling physical with row index
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            site(D*k + m, n) = lprod(m,n,k);
          }
        }
      }

      //perform SVD on site matrix, assign U,S,V
      svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();


      //copy U into ret tensor, uncoupling physical index
      //also fill SV tensor from corresponding matrices
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            ret(i,m,n,k) = U(D*k+m,n);
          }
          SV(m,n) = S(m,m)*V(m,n);
        }
      }
    }

    //if center is last site, just return left canonized state
    if(i+1 == center && center == mps_size-1){

      Tensor<double,3> lsite(D,1,spin_deg);
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          lsite(m,0,k) = mps(mps_size-1,m,0,k);
        }
      }
      lprod = SV.contract(lsite,dims);
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          ret(mps_size-1,m,0,k) = lprod(m,0,k);
        }
      }
      return ret;
    }

    if(pow(spin_deg,i+1) <= D){
      lprod = Tensor<double,3>(pow(spin_deg,i+1),D,spin_deg);
    }

    //contract SV with next site in mps
    next = mps.chip(i+1,0);
    lprod = SV.contract(next, dims);

  }

  //copy last site in mps to site matrix
  site.resize(D,spin_deg);
  for(int i=0; i<D; i++){
    for(int k=0; k<spin_deg; k++){
      site(i,k) = mps(mps_size-1,i,0,k);
    }
  }


  //PERFORM RIGHT CANONIZATION
  for(int i=mps_size-1; i> center; i--){

    //first couple resulting matrices will be rectangular
    if(pow(spin_deg, mps_size-i-1) < D){

      //resize necessary matrices
      U.resize(D,min(D,pow(spin_deg,mps_size-i)));
      S.resize(min(D,pow(spin_deg,mps_size-i)),min(D,pow(spin_deg,mps_size-i)));
      V.resize(min(D,pow(spin_deg,mps_size-i)),min(D,pow(spin_deg,mps_size-i)));

      //if not the first iteration, copy previous result into site matrix
      //coupling physical index with column index
      if(i != mps_size-1){
        site.resize(D,pow(spin_deg,mps_size-i));
        for(int m=0; m<D; m++){
          for(int n=0; n<pow(spin_deg,mps_size-i-1); n++){
            for(int k=0; k<spin_deg; k++){
              site(m, k*int(V.cols()/spin_deg)+n) = rprod(m,n,k);
            }
          }
        }
      }

      //perform SVD on site matrix, assign U,S,V
      svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();


      //case if this site is last rectangular bond matrix in canonized mps
      if(pow(spin_deg,mps_size-i) >= D){

        //in this case S.cols > S.rows so we can copy just the first D rows of V
        //uncoupling the physical index from the column
        SV = Tensor<double,2>(D,D);
        for(int m=0; m<D; m++){
          for(int n=0; n<pow(spin_deg, mps_size-i-1); n++){
            for(int k=0; k<spin_deg; k++){
              ret(i,m,n,k) = V(m, k*int(V.cols()/spin_deg) + n);
            }
          }
          //also fill SV tensor
          for(int n=0; n<D; n++){
            SV(m,n) = U(m,n)*S(n,n);
          }
        }

        //resize matrices for remaining iterations
        U.resize(D,D);
        S.resize(D,D);
        V.resize(D,spin_deg*D);
        site.resize(D,D*spin_deg);
        rprod = Tensor<double,3>(D,D,spin_deg);
      }

      //case if this site is not last rectangular matrix
      else{

        //copy V into ret tensor, uncoupling physical index
        for(int m=0; m<pow(spin_deg,mps_size-i); m++){
          for(int n=0; n<pow(spin_deg,mps_size-i-1); n++){
            for(int k=0; k<spin_deg; k++){
              ret(i,m,n,k) = V(m,k*int(V.cols()/spin_deg)+n);
            }
          }
        }

        //fill SV tensor (technically US)
        SV = Tensor<double,2>(D,pow(spin_deg,mps_size-i));
        for(int m=0; m<U.rows(); m++){
          for(int n=0; n<S.cols(); n++){
            SV(m,n) = U(m,n)*S(n,n);
          }
        }
      }
    }

    //case for general, square matrix at resulting site
    else{

      //copy previous result in site matrix
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            site(m, D*k+n) = rprod(m,n,k);
          }
        }
      }

      //perform SVD on site matrix, assign U,S,V
      svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();

      //copy first D rows of V into ret tensor, uncoupling physical index
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            ret(i,m,n,k) = V(m,D*k + n);
          }
        }
      }

      //prepare SV tensor from resulting matrices
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          SV(m,n) = U(m,n)*S(n,n);
        }
      }
    }

    //if iterating more, update rprod by contracting SV with next site
    if(i != center + 1){
      next = mps.chip(i-1,0);

      if(pow(spin_deg,mps_size-i) <= D){
        rprod = Tensor<double,3>(D,pow(spin_deg,mps_size-i),spin_deg);
      }
      rprod = next.contract(SV, dims);
    }

    //if center is at left end, return right-canonized state
    if(i == center + 1 && center == 0){

      Tensor<double,3> fsite(1,D,spin_deg);
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          fsite(0,m,k) = mps(0,0,m,k);
        }
      }

      rprod = fsite.contract(SV,dims);

      //copy result to first site of ret and return
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          ret(0,0,m,k) = rprod(0,m,k);
        }
      }
      return ret;
    }
  }

  //at this point entire mps is canonized except for centered site
  //contraction of lprod and SV will give the final site
  rprod = lprod.contract(SV,dims);

  //copy result into center site and return
  for(int i=0; i<D; i++){
    for(int j=0; j<D; j++){
      for(int k=0; k<spin_deg; k++){
        ret(center,i,j,k) = rprod(i,j,k);
      }
    }
  }
  return ret;
}


/*
  Couples physical index with row/col indices if moving right/left
  location of site and center of mps needed for bond dimensions
*/
MatrixXd couple_index(const Tensor<double,3>& site, bool move_right, int center, int loc){

  MatrixXd ret;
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
double inner_product(const Tensor<double,4>& mps, const Tensor<double,5> mpo, int center){

  int Dw = mpo.dimension(1);

  Tensor<double,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps, center);
  if(adj(0,0,0,0) == -1){
    return -1;
  }

  int *dims;
  dims = get_dims(center,center);

  Tensor<double,3> L(dims[0],Dw,dims[0]);
  Tensor<double,3> R(dims[1],Dw,dims[1]);
  L = compute_L(mpo,mps,adj,center);
  R = compute_R(mpo,mps,adj,center);

  Tensor<double,3> site(dims[0],dims[1],spin_deg);
  Tensor<double,3> adj_site(dims[1],dims[0],spin_deg);

  for(int i=0; i<dims[0]; i++){
    for(int j=0; j<dims[1]; j++){
      for(int k=0; k<spin_deg; k++){
        site(i,j,k) = mps(center,i,j,k);
        adj_site(j,i,k) = adj(center,j,i,k);
      }
    }
  }

  Tensor<double,4> W(Dw,Dw,spin_deg,spin_deg);

  if(center != 0 || center != mps_size-1){
    W = mpo.chip(center,0);
  }
  if(center == 0){
    W.resize(1,Dw,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(0,i,j,k) = mpo(0,0,i,j,k);
        }
      }
    }
  }
  if(center == mps_size-1){
    W.resize(Dw,1,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(i,0,j,k) = mpo(0,i,0,j,k);
        }
      }
    }
  }

  Tensor<double,4> temp1(R.dimension(0),R.dimension(1),site.dimension(0),spin_deg);         //product of contracting R and site
  Tensor<double,4> temp2(W.dimension(0),spin_deg,R.dimension(0),site.dimension(0));         //product of contracting W and temp1
  Tensor<double,3> temp3(L.dimension(0),spin_deg,R.dimension(0));                           //product of contracting L and temp2
  //Tensor<double,1> temp4(1);                                                                //stores final product (adj_site with temp3)

  Eigen::array<Eigen::IndexPair<int>,1> contr1 = {Eigen::IndexPair<int>(2,1)};                                                              //makes temp1 
  Eigen::array<Eigen::IndexPair<int>,2> contr2 = {Eigen::IndexPair<int>(1, 1), Eigen::IndexPair<int>(3, 3)};                                //makes temp2
  Eigen::array<Eigen::IndexPair<int>,2> contr3 = {Eigen::IndexPair<int>(1, 0), Eigen::IndexPair<int>(2, 3)};                                //makes temp3
  Eigen::array<Eigen::IndexPair<int>,3> contr4 = {Eigen::IndexPair<int>(0, 2),Eigen::IndexPair<int>(1, 0),Eigen::IndexPair<int>(2, 1)};     //makes temp4

  //perform contractions
  temp1 = R.contract(site,contr1);
  temp2 = W.contract(temp1,contr2);
  temp3 = L.contract(temp2,contr3);
  Tensor<double,0> temp4 = adj_site.contract(temp3,contr4);
  return temp4(0);
}

/*
  Moves the center of a canonized mps left/right
*/
Tensor<double,4> move_center(const Tensor<double,4>& mps, int center, bool move_right){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);

  int *dims;
  MatrixXd site;
  MatrixXd U;
  MatrixXd S;
  MatrixXd V;
  Tensor<double,3> site_tensor(D,D,spin_deg);
  Tensor<double,2> SV;
  Tensor<double,3> next;
  Tensor<double,3> prod;

  //validate input
  if( (center < 0) || (center > mps_size-1) || (center == 0 && move_right == false) || (center == mps_size-1 && move_right == true)){
    ret(0,0,0,0) = -1;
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
  
  Eigen::JacobiSVD<MatrixXd> svd;
  svd.compute(site, Eigen::ComputeThinU|Eigen::ComputeThinV);
  S = svd.singularValues().asDiagonal();
  U = svd.matrixU();
  V = svd.matrixV().transpose();

  Eigen::array<Eigen::IndexPair<int>,1> contr = {Eigen::IndexPair<int>(1,0)};

  if(move_right == true){
    //copy U into ret, uncoupling physical index
    for(int i=0; i<U.rows()/spin_deg; i++){
      for(int j=0; j<U.cols(); j++){
        for(int k=0; k<spin_deg; k++){
          ret(center,i,j,k) = U( k*(U.rows()/spin_deg) + i, j);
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
    dims = get_dims(center+1,center);
    next.resize(dims[0],dims[1],spin_deg);
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
        for(int k=0; k<spin_deg; k++){
          next(i,j,k) = mps(center+1,i,j,k);
        }
      }
    }
    prod.resize(SV.dimension(0),next.dimension(1),spin_deg);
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
  else{
    //copy V into ret, uncoupling physical index
    for(int i=0; i<V.rows(); i++){
      for(int j=0; j<V.cols()/spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          ret(center,i,j,k) = V(i, k*(V.cols()/spin_deg) + j);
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
    dims = get_dims(center-1,center);
    next.resize(dims[0],dims[1],spin_deg);
    for(int i=0; i<dims[0]; i++){
      for(int j=0; j<dims[1]; j++){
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
Tensor<double,4> opt_site(const Tensor<double,5>& mpo, const Tensor<double,4> mps, int center){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);

  int Dw = mpo.dimension(1);

  Tensor<double,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(mps, center);
  if(adj(0,0,0,0) == -1){
    ret(0,0,0,0) = -1;
    return ret;
  }

  //stores left/right blocks respectively
  Tensor<double,3> L;
  Tensor<double,3> R;

  L = compute_L(mpo,mps,adj,center);
  R = compute_R(mpo,mps,adj,center);

  Tensor<double,4> W(Dw,Dw,spin_deg,spin_deg); 

  //at this point, just need site and operator matrices at site
  if(center != 0 || center != mps_size-1){
    W = mpo.chip(center,0);
  }
  if(center == 0){
    W.resize(1,Dw,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(0,i,j,k) = mpo(0,0,i,j,k);
        }
      }
    }
  }
  if(center == mps_size-1){
    W.resize(Dw,1,spin_deg,spin_deg);
    for(int i=0; i<Dw; i++){
      for(int j=0; j<spin_deg; j++){
        for(int k=0; k<spin_deg; k++){
          W(i,0,j,k) = mpo(0,i,0,j,k);
        }
      }
    }
  }

  //necessary structs for final contractions to make H matrix                pg 66 DMRGIAOMPS
  Tensor<double,5> temp3(W.dimension(0), spin_deg, spin_deg, R.dimension(0), R.dimension(1));               //(b_l-1, s_l, s_l', a_l, a_l')
  Tensor<double,6> bigH(L.dimension(0),L.dimension(2),spin_deg,spin_deg,R.dimension(0),R.dimension(2));     //(a_l-1, a_l-1', s_l, s_l', a_l, a_l')
  MatrixXd H(L.dimension(0)*R.dimension(0)*spin_deg, L.dimension(2)*R.dimension(2)*spin_deg);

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

  Eigen::SelfAdjointEigenSolver<MatrixXd> eig;
  eig.compute(H);
  VectorXd eigvals = eig.eigenvalues();
  MatrixXd eigvects = eig.eigenvectors();

  //find index of min eigenvalue, 0 if eigenvalues are ordered
  int min = 0;
  // for(int i=0; i<eigvects.cols(); i++){
  //   if(eigvals[i] < eigvals[min]){
  //     min = i;
  //   }
  // }

  VectorXd opt_vect(L.dimension(0)*R.dimension(0)*spin_deg);
  opt_vect = eigvects.col(min);
  Tensor<double,3> opt(L.dimension(0),R.dimension(0),spin_deg);

  //uncouple indices of eigenvector into opt tensor
  for(int i=0; i<L.dimension(0); i++){
    for(int j=0; j<R.dimension(0); j++){
      for(int k=0; k<spin_deg; k++){
        opt(i,j,k) = opt_vect(i*(R.dimension(0)*spin_deg) + j*spin_deg + k);
      }
    }
  }

  //copy input mps with optimized site into ret
  int *dims;
  for(int i=0; i<mps_size; i++){
    dims = get_dims(i,center);
    for(int m=0; m<dims[0]; m++){
      for(int n=0; n<dims[1]; n++){
        for(int k=0; k<spin_deg; k++){
          if(i != center){
            ret(i,m,n,k) = mps(i,m,n,k);
          }
          else{
            ret(i,m,n,k) = opt(m,n,k);
          }
        }
      }
    }
  }
  return ret;   
}


Tensor<double,3> compute_L(const Tensor<double,5>& mpo, const Tensor<double,4>& mps, const Tensor<double,4>& adj, int center){

  int Dw = mpo.dimension(1);

  //necessary structures for multiplication               (p. 63 DMRGIAOMPS)
  Tensor<double,3> prev;          //indices (ai-1, bi-1, ai-1')
  Tensor<double,4> W;             //(bi-1, bi, si, si')     s = sigma
  Tensor<double,3> site;          //(ai-1', ai', si')
  Tensor<double,3> adj_site;      //(ai, ai-1, si)
  Tensor<double,4> temp1;         //(ai-1, bi-1, ai', si')      result of contracting prev and site over ai-1'
  Tensor<double,4> temp2;         //(bi, si, ai-1, ai')         result of contracting W and temp1 over si', bi-1
  Tensor<double,3> prod;          //(ai,bi,ai')                 result of contracting adj_site and temp_2 over si, ai-1

  if(center <= 0 || center > mps_size-1){
    prod.resize(1,1,1);
    prod(0,0,0) = -1;
    return prod;
  }

  int *dims;

  //indices contracted over to produce temp1, temp2, and prod for left and right blocks
  Eigen::array<Eigen::IndexPair<int>,1> lcontr1 = {Eigen::IndexPair<int>(2,0)};
  Eigen::array<Eigen::IndexPair<int>,2> lcontr2 = {Eigen::IndexPair<int>(0, 1), Eigen::IndexPair<int>(3, 3)};
  Eigen::array<Eigen::IndexPair<int>,2> lcontr3 = {Eigen::IndexPair<int>(1, 2), Eigen::IndexPair<int>(2, 1)};

  //compute left block
  for(int i=0; i<center; i++){

    //be careful with nonrectangular bond matrices
    if(pow(spin_deg,i) < D || pow(spin_deg,mps_size-i-1) < D){

      //PREPARE INPUT

      //resize necessary structs
      if(i == 0){
        site.resize(1,spin_deg,spin_deg);
        adj_site.resize(spin_deg,1,spin_deg);
        prod.resize(spin_deg,Dw,spin_deg);
        W.resize(1,Dw,spin_deg,spin_deg);
        temp1.resize(1,1,spin_deg,spin_deg);
        temp2.resize(Dw,spin_deg,1,spin_deg);
      }
      else{
        dims = get_dims(i,i);
        site.resize(dims[0],dims[1],spin_deg);
        adj_site.resize(dims[1],dims[0],spin_deg);
        prod.resize(dims[1],Dw,dims[1]);
        temp1.resize(dims[0],Dw,dims[1],spin_deg);
        temp2.resize(Dw,spin_deg,dims[0],dims[1]);
      }

      //copy values into structs from input
      for(int m=0; m<site.dimension(0); m++){
        for(int n=0; n<site.dimension(1); n++){
          for(int k=0; k<spin_deg; k++){
            site(m,n,k) = mps(i,m,n,k);
            adj_site(n,m,k) = adj(i,n,m,k);
          }
        }
      }
      for(int m=0; m<W.dimension(0); m++){
        for(int n=0; n<W.dimension(1); n++){
          for(int j=0; j<spin_deg; j++){
            for(int k=0; k<spin_deg; k++){
              W(m,n,j,k) = mpo(i,m,n,j,k);
            }
          }
        }
      }

      //PERFORM CONTRACTIONS

      //copy site into temp1 for first iteration
      if(i == 0){
        for(int m=0; m<spin_deg; m++){
          for(int n=0; n<spin_deg; n++){
            temp1(0,0,m,n) = site(0,m,n);
          }
        }
      }

      //otherwise compute temp1 by contracting with prev
      else{
        temp1 = prev.contract(site, lcontr1);
      }

      //perform contractions to get temp2 and prod
      temp2 = W.contract(temp1,lcontr2);
      prod = adj_site.contract(temp2,lcontr3);

      //after first iteration, W will be constant size
      if(i == 0){
        W.resize(Dw,Dw,spin_deg,spin_deg);
      }

      //if last non-square bond matrix, resize structs for remaining iterations
      if(pow(spin_deg,i+1) >= D && pow(spin_deg,mps_size-i-1) >= D){
        site.resize(D,D,spin_deg);
        adj_site.resize(D,D,spin_deg);
        prod.resize(D,Dw,D);
        temp1.resize(D,Dw,D,spin_deg);
        temp2.resize(Dw,spin_deg,D,D);
      }  
    }

    //case for rectangular bond matrices
    else{

      //prepare structs from input
      site = mps.chip(i,0);
      adj_site = adj.chip(i,0);
      W = mpo.chip(i,0);

      //perform contractions, assign prod
      temp1 = prev.contract(site, lcontr1);
      temp2 = W.contract(temp1, lcontr2);
      prod = adj_site.contract(temp2, lcontr3);
    }

    //update prev
    prev.resize(prod.dimension(0),prod.dimension(1),prod.dimension(2));
    for(int j=0; j<prev.dimension(0); j++){
      for(int k=0; k<prev.dimension(1); k++){
        for(int l=0; l<prev.dimension(2); l++){
          prev(j,k,l) = prod(j,k,l);   
        }
      }
    }
  }

  //at this point, the complete L is stored in prod
  return prod;
}

Tensor<double,3> compute_R(const Tensor<double,5>& mpo, const Tensor<double,4>& mps, const Tensor<double,4>& adj, int center){

  int Dw = mpo.dimension(1);

  //necessary structures for multiplication               (p. 63 DMRGIAOMPS)
  Tensor<double,3> prev;          //indices (ai+1, bi+1, ai+1')
  Tensor<double,4> W;             //(bi, bi+1, si, si')     s = sigma
  Tensor<double,3> site;          //(ai', ai+1', si')
  Tensor<double,3> adj_site;      //(ai+1, ai, si)
  Tensor<double,4> temp1;         //(ai+1, bi+1, ai', si')      result of contracting prev and site over ai+1'
  Tensor<double,4> temp2;         //(bi, si, ai+1, ai')         result of contracting W and temp1 over si', bi+1
  Tensor<double,3> prod;          //(ai,bi,ai')                 result of contracting adj_site and temp_2 over si, ai+1

  if(center >= mps_size-1){
    prod.resize(1,1,1);
    prod(0,0,0) = -1;
    return prod;
  }

  int *dims;

  Eigen::array<Eigen::IndexPair<int>,1> rcontr1 = {Eigen::IndexPair<int>(2,1)};
  Eigen::array<Eigen::IndexPair<int>,2> rcontr2 = {Eigen::IndexPair<int>(1, 1), Eigen::IndexPair<int>(3, 3)};
  Eigen::array<Eigen::IndexPair<int>,2> rcontr3 = {Eigen::IndexPair<int>(0, 2), Eigen::IndexPair<int>(2, 1)};
  
  //compute right block
  for(int i=mps_size-1; i>center; i--){

    //be careful with non-square bond matrices
    if(pow(spin_deg,mps_size-i-1) < D || pow(spin_deg,i) < D){

      //resize necessary structs
      if(i == mps_size-1){
        site.resize(spin_deg,1,spin_deg);
        adj_site.resize(1,spin_deg,spin_deg);
        W.resize(Dw,1,spin_deg,spin_deg);
        prod.resize(spin_deg,Dw,spin_deg);
        temp1.resize(1,1,spin_deg,spin_deg);
        temp2.resize(Dw,spin_deg,1,spin_deg);
      }
      else{
        dims = get_dims(i,i);
        site.resize(dims[0], dims[1], spin_deg);
        adj_site.resize(dims[1], dims[0], spin_deg);
        prod.resize(dims[0], Dw, dims[0]);
        temp1.resize(dims[1],Dw, dims[0], spin_deg);
        temp2.resize(Dw,spin_deg, dims[1], dims[0]);
      }

      //copy values from input
      for(int m=0; m<site.dimension(0); m++){
        for(int n=0; n<site.dimension(1); n++){
          for(int k=0; k<site.dimension(2); k++){
            site(m,n,k) = mps(i,m,n,k);
            adj_site(n,m,k) = adj(i,n,m,k);
          }
        }
      }
      if(i == mps_size-1){
        for(int m=0; m<Dw; m++){
          for(int j=0; j<spin_deg; j++){
            for(int k=0; k<spin_deg; k++){
              W(m,0,j,k) = mpo(i,m,0,j,k);
            }
          }
        }
        //if first time, copy site into temp1
        for(int j=0; j<spin_deg; j++){
          for(int k=0; k<spin_deg; k++){
            temp1(0,0,j,k) = site(j,0,k);
          }
        }
      }
      else{
        W = mpo.chip(i,0);

        //otherwise compute temp1 from prev
        temp1 = prev.contract(site, rcontr1);
      }

      //perform rest of contractions to get prod
      temp2 = W.contract(temp1, rcontr2);
      prod = adj_site.contract(temp2, rcontr3);

      //after first iteration, W will be fixed size
      if(i ==mps_size-1){
        W.resize(Dw,Dw,spin_deg,spin_deg);
      }

      //if last non-square bond matrix, resize structs for remaining iterations
      if(pow(spin_deg,mps_size-i) >= D && pow(spin_deg,i) >= D){
        site.resize(D,D,spin_deg);
        adj_site.resize(D,D,spin_deg);
        prod.resize(D,Dw,D);
        temp1.resize(D,Dw,D,spin_deg);
        temp2.resize(Dw,spin_deg,D,D);
      }
    }

    //case with rectangular bond matrices
    else{

      //prepare structs from input
      site = mps.chip(i,0);
      adj_site = adj.chip(i,0);
      W = mpo.chip(i,0);

      //perform contractions, assign prod
      temp1 = prev.contract(site, rcontr1);
      temp2 = W.contract(temp1, rcontr2);
      prod = adj_site.contract(temp2, rcontr3);

    }

    //update prev
    prev.resize(prod.dimension(0),prod.dimension(1),prod.dimension(2));
    for(int j=0; j<prev.dimension(0); j++){
      for(int k=0; k<prev.dimension(1); k++){
        for(int l=0; l<prev.dimension(2); l++){
          prev(j,k,l) = prod(j,k,l);   
        }
      }
    }
  }   

  //at this point, the complete R is stored in prod
  return prod;
}

/*
  Takes uncanonized mps and an mpo and return the ground state
  center argument to assign center of returned mps
*/
Tensor<double,4> iter_ground_state_search(const Tensor<double,5>& mpo, Tensor<double,4> mps, int* center){

  Tensor<double,4> current(mps_size,D,D,spin_deg);

  //make mps left canonized
  current = mps_mixed_canon(mps,1);

  
  Tensor<double,4> up(mps_size,D,D,spin_deg);
  Tensor<double,4> down(mps_size,D,D,spin_deg);
  up.setZero();
  down.setZero();


  for(int i=0; i<mps_size; i++){
    if(i != 0 || i != mps_size-1){
      for(int n=0; n<D; n++){
        up(i,n,n,0) = 1;
        down(i,n,n,1) = 1;
      }
    }
    else{
      up(i,0,0,0) = 1;
      down(i,0,0,0) = 1;
    }
  }

  
  up = mps_mixed_canon(up,1);
  down = mps_mixed_canon(down,1);

  //error parameter to determine when to return
  double eps = 1;
  double E;

  //current index in the loop
  int i=1;
  bool move_right = true;
  bool cont = true;
  int tot = 0;

  //loop back and forth across sites
  while(cont){

    //optimize the current center
    current = opt_site(mpo,current,i);
    E = inner_product(current,mpo,i);
    printf("Current energy: %f\n",E);
    printf("Overlap with up: %f\n",overlap(current,up,i));
    printf("Overlap with down: %f\n",overlap(current,down,i));
    //printf("Current overlap with itself: %f\n",overlap(current,current,i));
    //printf("Grd overlap with itself: %f\n",overlap(grd,grd,i));
    printf("\n");

    if(eps < .05 || tot > mps_size*4){
      cont = false;
    }
    
    //update stuff if continuing
    if(cont){
      //change direction if at the end
      if(i == mps_size-2 && move_right == true){
        move_right = false;
      }
      if(i == 1 && move_right == false){
        move_right = true;
      }

      //move center of canonization
      current = move_center(current,i,move_right);
      up = move_center(up,i,move_right);
      down = move_center(down,i,move_right);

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

