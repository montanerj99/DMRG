#include "DMRG.h"


int main(int argc, char *argv[]){

    // if(argc != 3){
    //     printf("Requires two arguments: ratio J/h and seed");
    //     return -1;
    // }

    // float Js[13] = {0, 0.2, 0.4, 0.6, 0.8, 0.9, 1, 1.1, 1.2, 1.4, 1.6, 1.8, 2};
    // int ns[6] = {100, 500, 1000, 5000, 10000, 50000};
    // float J = Js[(int)stoi(argv[1])/18];
    // int n = ns[(int)((stoi(argv[1])%18)/3)];
    // int run = stoi(argv[1])%3;
    //float J = Js[stoi(argv[1])];
    float J = 1;
    //srand((unsigned int)atoi(argv[2]));
    Tensor<complex<double>,5> TFIM;
    TFIM = make_TFIM_H(-1*J, -1);

    // int N = 100000;

    // Tensor<complex<double>,2> Z(2,2);
    // Z.setZero();
    // Z(0,0) = C(1,0);
    // Z(1,1) = C(-1,0);

    // Tensor<complex<double>,2> X(2,2);
    // X.setZero();
    // X(0,1) = C(1,0);
    // X(1,0) = C(1,0);

    //initialize all 0 state
    // Tensor<complex<double>,4> psi(mps_size,D,D,spin_deg);
    // psi.setZero();
    // for(int i=0; i<mps_size; i++){
    //     psi(i,0,0,0) = 1;
    // }

    // psi = mps_mixed_canon(psi,0);
    // psi = normalize(psi,0);

    int* c = new int;
    Tensor<complex<double>,4> ground(mps_size,D,D,spin_deg);
    ground = iter_ground_state_search(TFIM,c);
    //MH_samp(ground, 10000, J, *c, stoi(argv[1]));
    complex<double> energy = inner_product(ground,TFIM,*c);
    //complex<double> energy = inner_product(psi,TFIM,0);
    printf("Ground state energy: %f + i%f\n",real(energy),imag(energy));

    MPS_samp_plus_p(ground, 50000, J, *c, false);
    //RBM_ovlp(ground, *c, J, n, run, N);


    // ofstream file (to_string(mps_size)+"DMRGobsA_"+to_string(J)+".txt");
    // for(int i=1; i<mps_size; i++){
    //     file << two_pt_corr(ground, Z, 0, i,*c);
    //     file << "\n";
    //     file << two_pt_corr(ground, X, 0, i,*c);
    //     file << "\n";
    // }
    // file.close();

    // write_wf(ground, J, *c);
    // write_distr(ground, J, *c);
   
    // int n[] = {100, 500, 1000, 5000, 10000, 50000};

    // for(int i=0; i<int(sizeof(n)/sizeof(n[0])); i++){
    // // for(int i=0; i<stoi(argv[1])+1; i++){
    //     MPS_samp(ground, n[i], J, *c);
    // }
    
}

    




