#ifndef FILEUTIL_H
#define FILEUTIL_H


typedef struct testCaseInfo{
    int testCases, inputLength, outputLength, inputCellNum, outputCellNum;
    float*** input;
    float*** output;
}TestCaseInfo;

typedef struct{
    int inputLength, outputLength;
    float** forgetGateWeight, **inputGateWeight, **candidateValueGateWeight, **outputGateWeight, **outputLayerWeight;
    float* forgetGateBias, *inputGateBias, *candidateValueGateBias, *outputGateBias, *outputLayerBias;
}ParamInfo;

typedef struct{
    int inputLength, outputLength, inputCellNum, outputCellNum;
    float** inputMatrix;
}InputInfo;

//Print parameters in file
void printParam(char* filepath, int inputLength, int outputLength, float** forgetGateWeight, float** inputGateWeight, float **candidateValueGateWeight, float** outputGateWeight, float** outputLayerWeight, float* forgetGateBias, float* inputGateBias, float* candidateValueGateBias, float* outputGateBias, float* outputLayerBias);

TestCaseInfo* getTestCases(char* filepath);

ParamInfo* getParam(char* filepath);

InputInfo* getInput(char* filepath);

#endif