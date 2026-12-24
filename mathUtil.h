#ifndef MATHUTIL_H
#define MATHUTIL_H

//Initiate matrix of dimension (m,n) with isRand() indicating whether the entries are randomly generated
float** initMatrix(int m, int n, int isRand);

//Print matrix with dimension (m,n)
void printMatrix(float** matrix, int m, int n);

//Free pointers from matrices.
void freePtrs(float** m, int r);

//Compute sigmoid function for a scalar
float sigmoid(float entry);

/*
*========================
*Weighted Sum Calculation
*========================
*/
//Calculate the activated weighted sum for vectors during forward propagation
void actWeightedSumInput(float* target, float* inputVec, float* hiddenVec, float* bias, float** weightMatrix, int activationFunc, int inputLength, int hiddenLength, int outputLength);

void actWeightedSum(float* target, float* inputVec, float* bias, float** weightMatrix, int activationFunc, int inputLength, int outputLength);

//Calculate the weighted sum without any activation functions.
void weightedSum(float* target, float* inputVec, float* bias, float** weightMatrix, int m, int n);
/*
*====================
*Hadamard Calculation
*====================
*/

//Calculate current cell vector
void cellHadamard(float* target, int isPrev, float* prevCell, float* forget, float* input, float* candidate, int m);

//Calculate current hidden state vector
void hiddenHadamard(float* target, float* cell, float* output, int m);

#endif