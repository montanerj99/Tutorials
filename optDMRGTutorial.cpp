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
const int D = {5};
const int Dw = {3};
const int spin_deg = {2};
const int mps_size = {6};

//function declarations
double evaluate(const Tensor<double,4>& mps, int *config);
VectorXd get_state_vector(const Tensor<double,4>& mps);
double overlap(const Tensor<double,4>& mps2, const Tensor<double,4>& mps);
Tensor<double,4> apply_MPO(const Tensor<double,4>& mps, const Tensor<double,5>& mpo);
Tensor<double,4> compress(const Tensor<double,4>& mps);
MatrixXd couple_row_index(const Tensor<double,3>& site);
Tensor<double,3> uncouple_row_index(const MatrixXd& m, int site);
Tensor<double,4> DMRG(const Tensor<double,5>& H, const Tensor<double,4>& i, const MatrixXd& idims);

//functions that account for non-square bond matrices at ends
int min(int a, int b);
int *get_dims(int site, int center);
Tensor<double,4> mixed_canon(const Tensor<double,4>& mps, int site);
Tensor<double,4> t_adjoint(const Tensor<double,4>& mps, int center);
MatrixXd get_bond_matr(const Tensor<double,4>& mps, int site, int phys_index, int center);

int main(){
  //store mps as degree 4 tensor, first index for the site, next two are bond indices, last is physical index
  Tensor<double,4> mps1(mps_size,D,D,spin_deg);
  mps1.setRandom();

  Tensor<double,4> mps2(mps_size,D,D,spin_deg);
  mps2.setRandom();

  //make first/last matrices a row/column vector
  for(int i=1; i < D; i++){
    for(int j=0; j < D; j++){
      for(int k=0; k < spin_deg; k++){
        mps1(0, i, j, k) = 0;
        mps1(mps_size-1, j, i, k) = 0;
        mps2(0, i, j, k) = 0;
        mps2(mps_size-1, j, i, k) = 0;
      }
    }
  }

  printf("MPS generated successfully\n");

  
  
  // int config[3] = {0,1,1};
  // double eval = evaluate(mps1, config);
  // printf("MPS evaluated at [0,1,1]: %f\n",eval);

  // double o = overlap(mps1, mps2);
  // printf("Overlap performed: %f\n",o);

  // Tensor<double,5> mpo(mps_size,Dw,Dw,spin_deg,spin_deg);
  // mpo.setRandom();

  //double exp = overlap(mps1, apply_MPO(mps2,mpo));
  //printf("Operator applied with expectation: %f\n", exp);

  Tensor<double,4> can(mps_size,D,D,spin_deg);
  // for(int i=0; i<mps_size; i++){
  //   can = mixed_canon(mps1,i);
  // }
  can = mixed_canon(mps1,2);
  //printf("MPS put in canonical form\n");    

  Tensor<double,4> adj(mps_size,D,D,spin_deg);
  adj = t_adjoint(can, 2);

}

double evaluate(const Tensor<double,4>& mps, int *config){

  //store product in this matrix, set equal to the identity
  MatrixXd t(D,D);
  t.setZero();
  for(int i=0; i<mps_size; i++){
    t(i,i) = 1;
  }

  //stores bond matrix being multiplied
  MatrixXd b;

  for(int i=0; i<mps_size; i++){

    //b = get_bond_matr(mps, i, config[i]);
    //multiply bond matrix with current product
    t = t*b;
  }

  return t(0,0);
}

/*
  Returns state vector of mps by evaluating for every configuration
*/
VectorXd get_state_vector(const Tensor<double,4>& mps){

  VectorXd ret(int(pow(spin_deg,mps_size)));
  int config[mps_size] = {0};
  int j=0;

  for(int i=0; i<int(pow(spin_deg,mps_size)); i++){

    ret(i) = evaluate(mps, config);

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
  only works for mps size > 6
*/
int *get_dims(int site, int center){

  int *ret = NULL;
  ret = new int[2];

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

      //if still further to the right than the center, bond matrix is DxD
      if(site > center){
        ret[0] = D;
        ret[1] = D;
        return ret;
      }

      //if site is to the left of center, dims will be sequential powers of 2
      //last nonsquare matrix will have D columns
      if(site < center){
        ret[0] = pow(2,site);
        ret[1] = min(pow(2,site+1), D);
        return ret;
      }

      if(site == center){
        ret[0] = pow(2,site);
        ret[1] = D;
        return ret;
      }
    }
    //bond matrix on the right end
    if(pow(2,mps_size-1-site) < D){

      if(site < center){
        ret[0] = D;
        ret[1] = D;
        return ret;
      }

      if(site > center){
        ret[0] = min(pow(2,mps_size-site),D);
        ret[1] = pow(2,mps_size-site-1);
        return ret;
      }

      if(site == center){
        ret[0] = D;
        ret[1] = pow(2,mps_size-site-1);
        return ret;
      }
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
  returns mps in mixed canonized form with adjoint taken on all bond matrices
  first/last sites will switch from row/column vector to column/row vector
*/
Tensor<double,4> t_adjoint(const Tensor<double,4>& mps, int center){

  MatrixXd b;
  Tensor<double,4> t(mps_size,D,D,spin_deg);
  int *dims = NULL;

  //ensure valid center, cannot be an end point
  if(center <= 0 || center <= mps_size-1){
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
  Returns the inner product of two mps
  Adjoint is taken on the first argument
*/
double overlap(const Tensor<double,4>& mps2, const Tensor<double,4>& mps){

  Tensor<double,4> adj(mps_size,D,D,spin_deg);
  //adj = t_adjoint(mps2);

  //structs to store matrices for multiplication
  MatrixXd tot(D,D);
  MatrixXd b1(D,D);
  MatrixXd b2(D,D);
  MatrixXd pr(D,D);

  //stores results of multiplication before summation
  Tensor<double,3> temp(D,D,spin_deg);

  //loop through all the sites
  for(int i=0; i<mps_size; i++){

    //perform summation over all physical indices
    //this loop fills temp struct with values from multiplication
    for(int j=0; j<spin_deg; j++){

      //create matrix from first sites (column times row vector)
      if(i == 0){

        for(int m=0; m<D; m++){
          for(int n=0; n<D; n++){
            temp(m,n,j) = mps(i,0,m,j)*adj(i,n,0,j);
          }
        }
      }

      //final multiplication (row times column vector) results in scalar
      //store values in (0,0) of bond matrices in temp
      else if(i == mps_size-1){
        
        //create vectors from the mps structs
        VectorXd r(D);
        VectorXd c(D);
        for(int k=0; k<D; k++){
          r(k) = adj(i,0,k,j);
          c(k) = mps(i,k,0,j);
        }

        //perform multiplication
        VectorXd p(D);
        p = tot*c;
        temp(0,0,j) = r.adjoint()*p;
      }

      //otherwise just perform multiplication with previous result and current bond matrices
      else{
        //b1 = get_bond_matr(adj,i,j);   
        //b2 = get_bond_matr(mps,i,j);
        pr = b1*tot*b2;

        //copy values into temp struct
        for(int m=0; m<D; m++){
          for(int n=0; n<D; n++){
            temp(m,n,j) = pr(m,n);
          }
        }
      }
    }

    //sum matrices from all physical indeces to update tot
    tot.Zero(D,D);
    for(int j=0; j<spin_deg; j++){
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          tot(m,n) += temp(m,n,j);
        }
      }
    }
  }
  //return final sum
  return tot(0,0);
}


/*
  returns resulting mps from application of an mpo
  performs the tensor product as well as the renornalization back to
  an mps with bond dimension D
*/
Tensor<double,4> apply_MPO(const Tensor<double,4>& mps, const Tensor<double,5>& mpo){

  //stores uncompressed product
  Tensor<double,4> prod(mps_size,D*Dw,D*Dw,spin_deg);

  //struct to store results of tensor contraction at each block
  Tensor<double,3> temp(D,D,spin_deg);

  Tensor<double,2> W(spin_deg,spin_deg);
  Tensor<double,3> M(D,D,spin_deg);
  Tensor<double,4> w4(D,D,spin_deg,spin_deg);
  Tensor<double,3> w3(D,spin_deg,spin_deg);

  //loop through sites of mps
  for(int i=0; i<mps_size; i++){

    //fill blocks of larger matrix
    //these loops are over global indices of block location
    for(int m=0; m<Dw; m++){
      for(int n=0; n<Dw; n++){

        //create tensors to perform contraction
        M = mps.chip(i,0);
        w4 = mpo.chip(i,0);
        w3 = w4.chip(m,0);
        W = w3.chip(n,0);

        Eigen::array<Eigen::IndexPair<int>,1> dims = {Eigen::IndexPair<int>(1,2)};
        temp = W.contract(M, dims);

        //fill block in larger tensor with result of contraction
        for(int l=0; l<spin_deg; l++){  
          for(int j=0; j<D; j++){
            for(int k=0; k<D; k++){
              prod(i,m*D+j,n*D+k,l) = temp(j,k,l);     
            }
          }
        }
      }
    }
  }

  Tensor<double,4> ret(mps_size,D,D,spin_deg);
  ret = compress(prod);
  return ret;   
}


/*
  Compresses MPS with bond dimension D*Dw down to dimension D
  Done by performing SVD iteratively left to right
  Input mps should be (mps_size, D*Dw, D*Dw, spin_deg) tensor
  Output mps should be (mps_size,D,D,spin_deg) tensor
*/
Tensor<double,4> compress(const Tensor<double,4>& mps){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);
  MatrixXd site(D*Dw*spin_deg,D*Dw);

  //stores result of svd before and after truncation
  MatrixXd U(D*Dw*spin_deg,D*Dw);
  MatrixXd V(D*Dw,D*Dw);
  MatrixXd S(D*Dw,D*Dw);

  //special structs for endpoints (first f, last l)
  MatrixXd fsite(spin_deg,D*Dw);
  Tensor<double,3> ftensor(1,D*Dw,spin_deg);
  MatrixXd fU(spin_deg,D*Dw);
  Tensor<double,3> fA(1,D*Dw,spin_deg);
  Tensor<double,3> last(D*Dw,1,spin_deg);
  Tensor<double,3> lprod(D,0,spin_deg);
  

  //next site of mps to contract with U and V
  Tensor<double,3> next(D*Dw,D*Dw,spin_deg);
  //SV product stored in tensor to contract with next
  Tensor<double,2> SV(D,D*Dw);
  //uncoupled, canonized site to be truncated and copied into ret struct
  Tensor<double,3> A(D*Dw,D*Dw,spin_deg);
  //stores result of contraction with SV and next, then used in next iteration
  Tensor<double,3> prod(D,D*Dw,spin_deg);

  Eigen::array<Eigen::IndexPair<int>,1> dims = {Eigen::IndexPair<int>(1,0)};
  Eigen::JacobiSVD<MatrixXd> svd;

  for(int i=0; i<mps_size-1; i++){

    //PERFORM SVD, DEAL WITH LEFT SIDE, ASSIGN RETURN VALUES FOR THE SITE

    //handle endpoint separately
    if(i == 0){

      S.resize(D*Dw, D*Dw);
      V.resize(D*Dw, D*Dw);

      //Eigen::BDCSVD< MatrixXd, Eigen::ComputeFullU| Eigen::ComputeFullV>::compute(site);

      //copy first site into ftensor struct
      for(int m=0; m<D*Dw; m++){
        for(int k=0; k<spin_deg; k++){
          ftensor(0,m,k) = mps(i,0,m,k);
        }
      }

      //couple indices to form matrix
      fsite = couple_row_index(ftensor);

      //perform svd; assign fU,V, and s
      svd.compute(fsite, Eigen::ComputeFullU|Eigen::ComputeFullV);
      S = svd.singularValues().asDiagonal();
      fU = svd.matrixU();
      V = svd.matrixV().transpose();
  

      //uncouple physical index, copy first D values in bond vector to ret struct
      fA = uncouple_row_index(fU, i);
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          ret(i,0,m,k) = fA(0,m,k);
        }
      }
    }

    //general case for non-endpoint bonds
    else{

      site = couple_row_index(prod);
      //perform svd; assign U,V, and S
      svd.compute(site, Eigen::ComputeFullU|Eigen::ComputeFullV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();

      //uncouple physical index and copy first DxD entries of bond matrices to ret
      A = uncouple_row_index(U, i);
      for(int m=0; m<D; m++){
        for(int n=0; n<D; n++){
          for(int k=0; k<spin_deg; k++){
            ret(i,m,n,k) = A(m,n,k);
          }
        }
      }
    }

    //DEAL WITH RIGHT HAND SIDE, PREPARE UPDATED SITE FOR NEXT ITERATION

    //truncate S and V
    V.conservativeResize(D,D*Dw);
    S.conservativeResize(D,D);

    //use these to populate SV
    for(int m=0; m<D; m++){
      for(int n=0; n<D*Dw; n++){
        SV(m,n) = S(m,m)*V(m,n);
      }
    }

    //case to handle last site
    if(i == mps_size-2){

      //copy values from mps into last struct
      for(int m=0; m<D*Dw; m++){
        for(int k=0; k<spin_deg; k++){
          last(m,0,k) = mps(i,m,0,k);
        }
      }
      
      lprod = SV.contract(last, dims);

      //copy result into last site of ret
      for(int m=0; m<D; m++){
        for(int k=0; k<spin_deg; k++){
          ret(i+1,m,0,k) = lprod(m,0,k);
        }
      }
    }
    //general case for non-endpoint bonds
    else{

      //contract result with next site tensor
      next = mps.chip(i+1,0);
      prod = SV.contract(next, dims);
      
    }
  }

  return ret;
}

/*
  Couples physical index of site tensor with a bond index to make a matrix
  couples with the row index for left normalization
*/
MatrixXd couple_row_index(const Tensor<double,3>& site){

  MatrixXd ret(site.dimension(0)*spin_deg, site.dimension(1));


  for(int i=0; i<site.dimension(0); i++){
    for(int j=0; j<site.dimension(1); j++){
      for(int k=0; k<spin_deg; k++){
        ret(site.dimension(0)*k + i, j) = site(i,j,k);
      }
    }
  }

  return ret;
}

/*
  uncouples physical index from bond index to make a tensor
  uncouples with row index
*/
Tensor<double,3> uncouple_row_index(const MatrixXd& m, int site){

  Tensor<double,3> ret(D*Dw,D*Dw,spin_deg);
  int dim0 = D*Dw;
  int dim1 = D*Dw;
  if(site == 0){
    dim0 = 1;
  }

  for(int i=0; i<dim0; i++){
    for(int j=0; j<dim1; j++){
      for(int k=0; k<spin_deg; k++){
        ret(i,j,k) = m(dim0*k + i, j);
      }
    }
  }

  return ret;
}

/*
  Puts input mps in mixed canonical form around input site index
*/
Tensor<double,4> mixed_canon(const Tensor<double,4>& mps, int center){

  Tensor<double,4> ret(mps_size,D,D,spin_deg);
  MatrixXd U;
  MatrixXd S;
  MatrixXd V;
  MatrixXd site(spin_deg,D);

  //SV stores contraction of S and V matrices in a Tensor
  //will use same struct for right canonization even though it's technically US
  Tensor<double,2> SV(D,D);
  Tensor<double,3> next(D,D,spin_deg);
  //SV contracted with next to produce prod
  //one for left (l) and right(r) canonization
  Tensor<double,3> lprod(D,D,spin_deg);
  Tensor<double,3> rprod(D,D,spin_deg);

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
    if(pow(spin_deg,i) <= D){

      //resize necessary matrices
      U.resize(pow(spin_deg,i+1),pow(spin_deg,i+1));
      S.resize(pow(spin_deg,i+1),D);
      V.resize(D,D);

      //if not first iteration, copy previous result tensor into site matrix
      //coupling physical index with the row index
      if(i != 0){
        site.resize(pow(spin_deg,i+1),D);
        for(int m=0; m<pow(spin_deg,i); m++){
          for(int n=0; n<site.cols(); n++){
            for(int k=0; k<spin_deg; k++){
              site( int(U.cols()/spin_deg)*k + m, n) = lprod(m,n,k);
            }
          }
        }
      }

      //perform SVD on site matrix, assign U,S,V
      svd.compute(site, Eigen::ComputeFullU|Eigen::ComputeFullV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();

      //case if site is last non-square matrix from left in canonized mps
      if(pow(spin_deg,i+1) > D){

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
        U.resize(spin_deg*D,spin_deg*D);
        S.resize(spin_deg*D,D);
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
        for(int m=0; m<S.rows(); m++){
          for(int n=0; n<V.cols(); n++){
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
      svd.compute(site, Eigen::ComputeFullU|Eigen::ComputeFullV);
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
    if(pow(spin_deg, mps_size-i-1) <= D){

      //resize necessary matrices
      U.resize(D,D);
      S.resize(D,pow(spin_deg,mps_size-i));
      V.resize(pow(spin_deg,mps_size-i),pow(spin_deg,mps_size-i));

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
      svd.compute(site, Eigen::ComputeFullU|Eigen::ComputeFullV);
      S = svd.singularValues().asDiagonal();
      U = svd.matrixU();
      V = svd.matrixV().transpose();

      //case if this site is last rectangular bond matrix in canonized mps
      if(pow(spin_deg,mps_size-i) > D){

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
        S.resize(D,spin_deg*D);
        V.resize(spin_deg*D,spin_deg*D);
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
      svd.compute(site, Eigen::ComputeFullU|Eigen::ComputeFullV);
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
          SV(m,n) = U(m,n)*S(m,m);
        }
      }
    }

    //if iterating more, update rprod by contracting SV with next site
    if(i != center + 1){
      next = mps.chip(i,0);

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
  Performes DMRG algorithm, returns ground state given a Hamiltonian and an initial guess
*/
Tensor<double,4> DMRG(const Tensor<double,5>& H, const Tensor<double,4>& i, const MatrixXd& idims){

  Tensor<double,4> mps(mps_size,D,D,spin_deg);
  return mps;


}