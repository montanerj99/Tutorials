#include "DMRGTutorial.h"

int main(){
    
    //initialize uncanonized mps
    Tensor<double,4> mps(mps_size,D,D,spin_deg);
    mps.setRandom();
    printf("MPS Successfully Created\n");

    //put mps in canonical form
    Tensor<double,4> can(mps_size,D,D,spin_deg);
    int center = 2;
    can = mixed_canon(mps, center);
    printf("MPS put in canonical form\n");

    
    VectorXd state(int(pow(spin_deg,mps_size)));
    state = get_state_vector(mps, center);
    double sum = 0;
    for(int i=0; i<pow(spin_deg,mps_size); i++){
        sum += pow(state(i),2);
    }
    printf("Inner product from state vector: %f\n",sum);

    sum = overlap(mps, mps, center);
    printf("Inner product from overlap function: %f\n",sum);


}