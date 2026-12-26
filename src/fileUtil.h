#ifndef FILEUTIL_H
#define FILEUTIL_H


typedef struct{
    int testCases, inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum;
    float*** input;
    float*** output;
}TestCaseInfo;

typedef struct{
    int inputLength, hiddenLength, outputLength;
    int nextLine, testCases, inputCellNum, outputCellNum;
    float** forgetGateWeight, **inputGateWeight, **candidateValueGateWeight, **outputGateWeight, **outputLayerWeight;
    float* forgetGateBias, *inputGateBias, *candidateValueGateBias, *outputGateBias, *outputLayerBias;
}ParamInfo;

typedef struct{
    int inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum;
    float** inputMatrix;
}InputInfo;

//Print parameters in file
void printParam(char* filepath, int nextLine, int testCase, int inputCellNum, int outputCellNum, int inputLength, int hiddenLength, int outputLength, float** forgetGateWeight, float** inputGateWeight, float **candidateValueGateWeight, float** outputGateWeight, float** outputLayerWeight, float* forgetGateBias, float* inputGateBias, float* candidateValueGateBias, float* outputGateBias, float* outputLayerBias);

TestCaseInfo* getTestCases(char* filepath, int offset, int dataCount, int inputLength, int hiddenLength, int outputLength, int inputCellNum, int outputCellNum);

ParamInfo* getParam(char* filepath);

InputInfo* getInput(char* filepath);

//Count number of data in input.txt
int countData(char* filepath);

//Count input dimension in input.txt
int findInputDim(char* filepath);


#endif