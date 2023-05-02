#include "DMRGTutorial.h"

int main(){

    // //test overlap
    // Tensor<double,4> I(mps_size,D,D,spin_deg);
    // I.setZero();

    // for(int i=0; i<mps_size; i++){

    //     if(i != 0 || i != mps_size-1){
    //         for(int n=0; n<D; n++){
    //             I(i,n,n,0) = 1;
    //         }
    //     }
    //     else{
    //         I(i,0,0,0) = 1;
    //     }
    // }

    // printf("Overlap test (ideally 1): %f\n",overlap(I,I,2));
    double sum = 0;
       VectorXd state(int(pow(spin_deg,mps_size)));

    // state = get_state_vector(I,2);
    // for(int i=0; i<pow(spin_deg,mps_size); i++){
    //     sum += pow(state(i),2);
    // }
    // printf("Inner product from state vector test (ideally 1): %f\n",sum);
    
    //initialize uncanonized mps
    Tensor<double,4> mps(mps_size,D,D,spin_deg);
    mps.setRandom();
    printf("MPS Successfully Created\n");

    //put mps in canonical form
    Tensor<double,4> can(mps_size,D,D,spin_deg);
    int center = 2;
    can = mps_mixed_canon(mps, center);
    printf("MPS put in canonical form\n");

    
    
    state = get_state_vector(can, center);
    
    for(int i=0; i<pow(spin_deg,mps_size); i++){
        sum += pow(state(i),2);
    }
    printf("Inner product from state vector: %f\n",sum);

    sum = overlap(can, can, center);
    printf("Inner product from overlap function: %f\n",sum);

    //prepare Ising model Hamiltonian
    Tensor<double,5> ising(mps_size,3,3,2,2);
    int J = -1;
    ising.setZero();
    for(int i=0; i<mps_size; i++){
        if(i == 0){
            ising(i,0,1,0,0) = J;
            ising(i,0,1,1,1) = -J;
            ising(i,0,2,0,0) = 1;
            ising(i,0,2,1,1) = 1;
        }
        else if(i == mps_size-1){
            ising(i,0,0,0,0) = 1;
            ising(i,0,0,1,1) = 1;
            ising(i,1,0,0,0) = 1;
            ising(i,1,0,0,0) = -1;
        }
        else{
            ising(i,0,0,0,0) = 1;
            ising(i,0,0,1,1) = 1;
            ising(i,1,0,0,0) = 1;
            ising(i,1,0,1,1) = -1;
            ising(i,2,1,0,0) = J;
            ising(i,2,1,1,1) = -J;
            ising(i,2,2,0,0) = 1;
            ising(i,2,2,1,1) = 1;
        }
    }

}