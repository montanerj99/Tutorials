#include "DMRGTutorial.h"

int main(){

    //prepare simple Hamiltonian 
    Tensor<double,5> Sz(mps_size,3,3,2,2);
    int J = 1;
    Sz.setZero();
    for(int i=0; i<mps_size; i++){
        if(i == 0){
            Sz(i,0,1,0,0) = J;
            Sz(i,0,1,1,1) = -J;
            Sz(i,0,2,0,0) = 1;
            Sz(i,0,2,1,1) = 1;
        }
        else if(i == mps_size-1){
            Sz(i,0,0,0,0) = 1;
            Sz(i,0,0,1,1) = 1;
            Sz(i,1,0,0,0) = 1;
            Sz(i,1,0,0,0) = -1;
        }
        else{
            Sz(i,0,0,0,0) = 1;
            Sz(i,0,0,1,1) = 1;
            Sz(i,1,0,0,0) = 1;
            Sz(i,1,0,1,1) = -1;
            Sz(i,2,1,0,0) = J;
            Sz(i,2,1,1,1) = -J;
            Sz(i,2,2,0,0) = 1;
            Sz(i,2,2,1,1) = 1;
        }
    }

    Tensor<double,5> heis(mps_size,5,5,2,2);
    heis.setZero();
    for(int i=0; i<mps_size; i++){
        if(i == 0){
            heis(i,0,1,1,0) = J;
            heis(i,0,2,0,1) = J;
            heis(i,0,3,0,0) = J;
            heis(i,0,3,1,1) = -J;
            heis(i,0,4,0,0) = 1;
            heis(i,0,4,1,1) = 1;
        }
        else if(i == mps_size-1){
            heis(i,0,0,0,0) = 1;
            heis(i,0,0,1,1) = 1;
            heis(i,1,0,0,1) = 2;
            heis(i,2,0,1,0) = 2;
            heis(i,3,0,0,0) = 1;
            heis(i,3,0,1,1) = -1;
        }
        else{
            heis(i,0,0,0,0) = 1;
            heis(i,0,0,1,1) = 1;
            heis(i,1,0,0,1) = 2;
            heis(i,2,0,1,0) = 2;
            heis(i,3,0,0,0) = 1;
            heis(i,3,0,1,1) = -1;
            heis(i,4,1,1,0) = J;
            heis(i,4,2,0,1) = J;
            heis(i,4,3,0,0) = J;
            heis(i,4,3,1,1) = -J;
            heis(i,4,4,0,0) = 1;
            heis(i,4,4,1,1) = 1;
        }
    }

    Tensor<double,5> I_mpo(mps_size,1,1,spin_deg,spin_deg);
    I_mpo.setZero();
    for(int i=0; i<mps_size; i++){
        I_mpo(i,0,0,0,0) = 1;
        I_mpo(i,0,0,1,1) = 1;
    }

    // //test overlap

    Tensor<double,4> up(mps_size,D,D,spin_deg);
    up.setZero();

    for(int i=0; i<mps_size; i++){
        if(i != 0 || i != mps_size-1){
            for(int n=0; n<D; n++){
                up(i,n,n,0) = 1;
            }    
        }
        else{
            up(i,0,0,0) = 1;
        }
    }

    double sum = 0;
    VectorXd state(int(pow(spin_deg,mps_size)));


    Tensor<double,4> upcan(mps_size,D,D,spin_deg);
    upcan = mps_mixed_canon(up,2);
    //printf("Overlap after canonizing(ideally 1): %f\n",overlap(upcan,upcan,2));

    
    //initialize uncanonized mps
    Tensor<double,4> mps(mps_size,D,D,spin_deg);
    mps.setRandom();
    printf("MPS Successfully Created\n");

    sum = overlap(mps, mps, -1);
    printf("Overlap before normalization: %f\n",sum);

    Tensor<double,4> norm(mps_size,D,D,spin_deg);
    norm = normalize(mps,-1);
    printf("Normalization test: %f\n",overlap(norm,norm,-1));

    

    //put mps in canonical form
    Tensor<double,4> can(mps_size,D,D,spin_deg);
    int center = 2;
    can = mps_mixed_canon(norm, center);
    printf("Normalized MPS put in canonical form\n");
    


    sum = inner_product(can,I_mpo,center);
    printf("Inner product function: %f\n",sum);
    sum = overlap(can, can, center);
    printf("Overlap function: %f\n",sum);

    Tensor<double,4> moved(mps_size,D,D,spin_deg);
    moved = move_center(can,center,false);
    printf("Overlap after moving center: %f\n",overlap(can,moved,center-1));

    //check mps is in canonical form
    // MatrixXd site;
    // MatrixXd adj_site;
    // MatrixXd prod;
    // MatrixXd result;
    // int *dims;
    // printf("Check left canonization (should all be identity)\n\n");
    // for(int i=0; i<center; i++){
    //     dims = get_dims(i,center);
    //     site.resize(dims[0],dims[1]);
    //     adj_site.resize(dims[1],dims[0]);
    //     prod.resize(dims[1],dims[1]);
    //     result.resize(dims[1],dims[1]);
    //     result.setZero();
    //     for(int k=0; k<spin_deg; k++){
    //         site = get_bond_matr(can,i,k,center);
    //         // printf("Site:\n");
    //         // std::cout << site << std::endl;
    //         adj_site = get_adj_bond_matr(adj,i,k,center);
    //         // printf("Adjoint site:\n");
    //         // std::cout << adj_site << std::endl;
    //         prod = adj_site*site;
    //         for(int m=0; m<dims[1]; m++){
    //             for(int n=0; n<dims[1]; n++){
    //                 result(m,n) += prod(m,n);
    //             }
    //         }
    //     }
    //     std::cout << result << std::endl;
    // }
    // printf("Check right canonization (should all be identity)\n\n");
    // for(int i=mps_size-1; i>center; i--){
    //     dims = get_dims(i,center);
    //     site.resize(dims[0],dims[1]);
    //     adj_site.resize(dims[1],dims[0]);
    //     prod.resize(dims[0],dims[0]);
    //     result.resize(dims[0],dims[0]);
    //     result.setZero();
    //     for(int k=0; k<spin_deg; k++){
    //         site = get_bond_matr(can,i,k,center);
    //         // printf("Site:\n");
    //         // std::cout << site << std::endl;
    //         adj_site = get_adj_bond_matr(adj,i,k,center);
    //         // printf("Adjoint site:\n");
    //         // std::cout << adj_site << std::endl;
    //         prod = site*adj_site;
    //         for(int m=0; m<dims[0]; m++){
    //             for(int n=0; n<dims[0]; n++){
    //                 result(m,n) += prod(m,n);
    //             }
    //         }
    //     }
    //     std::cout << result << std::endl;
    // }
    
  

    int* c = new int;
    Tensor<double,4> ground(mps_size,D,D,spin_deg);
    ground = iter_ground_state_search(heis,norm,c);
    double energy = inner_product(ground,heis,*c);
    printf("Ground state energy: %f\n",energy);
 
}