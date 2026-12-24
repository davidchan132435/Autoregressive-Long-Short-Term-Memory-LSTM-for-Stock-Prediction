#include <stdio.h>
#include <stdlib.h>
#include <math.h>

//Initiate matrix of dimension (m,n) with isRand() indicating whether the entries are randomly generated
float** initMatrix(int m, int n, int isRand){
    float** res = (float**)malloc(sizeof(float*) * m);
    int sign;
    float val;

    for(int i = 0;i<m;i++){
        float* row = (float*)malloc(sizeof(float) * n);
        for(int j = 0;j<n;j++){

            //Generate random numbers of range [0,1]
            if(isRand){
                sign = rand();
                val = sqrtf(6.0f / (m + n)) * rand() / (float)RAND_MAX;
                row[j] =  (sign%2)?  -val: val;
            }
            else{
                row[j] = 0;
            }
        }
        res[i] = row;
    }

    return res;
}

//Print matrix with dimension (m,n)
void printMatrix(float** matrix, int m, int n){
    // printf("PRINT MATRIX OF DIMENSION (%d,%d):\n=====\n",m,n);
    for(int i = 0;i<m;i++){
        for(int j = 0;j<n;j++){
            printf("%.3f ",matrix[i][j]);
        }
        printf("\n");
    }
    // printf("=====\n");
}

//Free pointers from matrices.
void freePtrs(float** m, int r){
    for(int i = 0;i<r;i++){
        free(m[i]);
        m[i] = NULL;
    }
    free(m);
    m=NULL;
}

float sigmoid(float entry){
    return 1 / (1 + exp(-entry));
}

/*
*========================
*Weighted Sum Calculation
*========================
*/
//Calculate the activated weighted sum for vectors during forward propagation involving concat(h_t, x_t).
void actWeightedSumInput(float* target, float* inputVec, float* hiddenVec, float* bias, float** weightMatrix, int activationFunc, int inputLength, int hiddenLength, int outputLength){
    float outputEntry = 0;
    for(int i = 0;i<outputLength;i++){
        
        outputEntry = 0;
        for(int j = 0;j<hiddenLength;j++){
        
            outputEntry += (hiddenVec)? weightMatrix[i][j] * hiddenVec[j]: 0;
        }
        for(int j = hiddenLength;j<hiddenLength + inputLength;j++){
            outputEntry += (inputVec)? weightMatrix[i][j] * inputVec[j-hiddenLength]: 0;
        }
        outputEntry += bias[i];
        switch(activationFunc){
            case 0 : outputEntry = sigmoid(outputEntry); break;
            case 1: outputEntry = tanh(outputEntry); break;
            case 2: outputEntry = tanh(outputEntry); break;
            default: outputEntry = tanh(outputEntry); break;
        }
        target[i] = outputEntry;
    }
}

//Calculate the activated weighted sum for vectors during forward propagation
void actWeightedSum(float* target, float* inputVec, float* bias, float** weightMatrix, int activationFunc, int inputLength, int outputLength){
    float outputEntry = 0;
    for(int i = 0;i<outputLength;i++){
        outputEntry = 0;
        for(int j = 0;j<inputLength;j++){
            outputEntry += weightMatrix[i][j] * inputVec[j];
        }
        outputEntry += bias[i];
        switch(activationFunc){
            case 0 : outputEntry = sigmoid(outputEntry); break;
            case 1: outputEntry = tanh(outputEntry); break;
            case 2: outputEntry = tanh(outputEntry); break;
            default: outputEntry = tanh(outputEntry); break;
        }
        target[i] = outputEntry;
    }
}

//Calculate the weighted sum without any activation functions.
void weightedSum(float* target, float* inputVec, float* bias, float** weightMatrix, int m, int n){
    float outputEntry = 0;
    for(int i = 0;i<m;i++){

        outputEntry = 0;
        for(int j = 0;j<n;j++){
            outputEntry += weightMatrix[i][j]  * inputVec[j];
        }
        outputEntry += bias[i];
        target[i] = outputEntry;

    }
}


/*
*====================
*Hadamard Calculation
*====================
*/

//Calculate current cell vector
void cellHadamard(float* target, int isPrev, float* prevCell, float* forget, float* input, float* candidate, int m){
    for(int i = 0;i<m;i++){
        if(isPrev)
            target[i] = prevCell[i] * forget[i];
        else
            target[i] = 0;
        target[i] += input[i] * candidate[i];
    }
}

//Calculate current hidden state vector
void hiddenHadamard(float* target, float* cell, float* output, int m){
    for(int i = 0;i<m;i++){
        target[i] = tanh(cell[i]) * output[i];
    }
}