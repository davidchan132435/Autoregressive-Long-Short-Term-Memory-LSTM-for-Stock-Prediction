#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "fileUtil.h"
#include "mathUtil.h"
#include "validate.h"

LSTMNetworkTest* initTestNetwork(ParamInfo* param, int inputCellNum, int outputCellNum){
    LSTMNetworkTest* n = (LSTMNetworkTest*)malloc(sizeof(LSTMNetworkTest));
    n->inputLength = param->inputLength;
    //TODO: Remember to add hiddenLength in param
    n->hiddenLength = param->hiddenLength;
    n->outputLength = param->outputLength;
    n->inputCellNum = inputCellNum;
    n->outputCellNum = outputCellNum;

    n->forgetGateWeight = param->forgetGateWeight;
    n->inputGateWeight = param->inputGateWeight;
    n->candidateValueGateWeight = param->candidateValueGateWeight;
    n->outputGateWeight = param->outputGateWeight;
    n->outputLayerWeight = param->outputLayerWeight;
    
    n->forgetGateBias = param->forgetGateBias;
    n->inputGateBias = param->inputGateBias;
    n->candidateValueGateBias = param->candidateValueGateBias;
    n->outputGateBias = param->outputGateBias;
    n->outputLayerBias = param->outputLayerBias;
}

LSTMCellTest* initTestCell(InputInfo* input){
    LSTMCellTest* res = (LSTMCellTest*)malloc(sizeof(LSTMCellTest));

    LSTMCellTest* ptr = res;
    ptr->isInputLayer = 1;
    ptr->isOutputLayer = 0;
    ptr->input = input->inputMatrix[0];

    ptr->prev = NULL;

    for(int i = 1;i<input->inputCellNum;i++){
        ptr->next = (LSTMCellTest*)malloc(sizeof(LSTMCellTest));
        ptr->next->prev = ptr;
        ptr = ptr->next;
        ptr->next = NULL;

        ptr->input = input->inputMatrix[i];
        ptr->isInputLayer = 1;
        ptr->isOutputLayer = 0;
    }
    for(int i = 0;i<input->outputCellNum;i++){
        ptr->next = (LSTMCellTest*)malloc(sizeof(LSTMCellTest));
        ptr->next->prev = ptr;
        ptr = ptr->next;
        ptr->next = NULL;

        ptr->input = NULL;
        ptr->output = (float*)calloc(input->outputLength, sizeof(float));
        ptr->isInputLayer = 0;
        ptr->isOutputLayer = 1;        
    }
    return res;
}

void updateInput(LSTMCellTest* root, float** input, int inputCellNum){
    LSTMCellTest* ptr = root;
    for(int i = 0;i<inputCellNum;i++){
        ptr->input = input[i];
        ptr = ptr->next;
    }
}

//Perform forward propagation in LSTM network
void forwardPropagationTest(LSTMCellTest* root, LSTMNetworkTest* n, float* forgetGate, float* inputGate, float* candidateValueGate, float* outputGate, float* hidden, float* cell){
    //LSTM cell pointer
    LSTMCellTest* ptr = root;

    int isPrev = 0;
    
    while(ptr){
        //Check whether there is a previous cell
        isPrev = !!ptr->prev;

        
        //Gates Handling
        //Use matrix multiplication, addition and element-wise tanh/sigmoid to derive gates.
        float* prevHidden = (isPrev)? hidden: NULL;
        
        actWeightedSumInput(forgetGate, ptr->input, prevHidden, n->forgetGateBias, n->forgetGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(inputGate, ptr->input, prevHidden, n->inputGateBias, n->inputGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(candidateValueGate, ptr->input, prevHidden, n->candidateValueGateBias, n->candidateValueGateWeight, 1,n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(outputGate, ptr->input, prevHidden, n->outputGateBias, n->outputGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        
        //Hidden Layer, Cell Layer
        //Use hadamard multiplication to obtain new hidden and cell states
        if(isPrev)
            cellHadamard(cell, isPrev, cell, forgetGate, inputGate, candidateValueGate, n->hiddenLength);
        else
            cellHadamard(cell, isPrev, NULL, forgetGate, inputGate, candidateValueGate, n->hiddenLength);
        hiddenHadamard(hidden, cell, outputGate, n->hiddenLength);
        
        //Output Layer
        //Use matrix multiplication, addition and element-wise tanh/sigmoid to derive the output layer, given that the cell generate an output vector.
        if(ptr->isOutputLayer){
            actWeightedSum(ptr->output, hidden, n->outputLayerBias, n->outputLayerWeight, 2, n->hiddenLength, n->outputLength);
        }
        

        ptr = ptr->next;
        
    }
}
void freeNetworkPtrs(LSTMNetworkTest* n){
    if(!n->forgetGateWeight) {freePtrs(n->forgetGateWeight, n->inputLength); n->forgetGateWeight = NULL;}
    if(!n->inputGateWeight) {freePtrs(n->inputGateWeight, n->inputLength); n->inputGateWeight = NULL;}
    if(!n->candidateValueGateWeight) {freePtrs(n->candidateValueGateWeight, n->inputLength); n->candidateValueGateWeight = NULL;}
    if(!n->outputGateWeight) {freePtrs(n->outputGateWeight, n->inputLength);  n->outputGateWeight = NULL;}
    if(!n->outputLayerWeight) {freePtrs(n->outputLayerWeight, n->outputLength); n->outputLayerWeight = NULL;}

    if(!n->forgetGateBias) {free(n->forgetGateBias); n->forgetGateBias = NULL;}
    if(!n->inputGateBias) {free(n->inputGateBias); n->inputGateBias = NULL;}
    if(!n->candidateValueGateBias) {free(n->candidateValueGateBias); n->candidateValueGateBias = NULL;}
    if(!n->outputGateBias) {free(n->outputGateBias); n->outputGateBias = NULL;}
    if(!n->outputLayerBias) {free(n->outputLayerBias); n->outputLayerBias = NULL;}

    if(!n){free(n);n=NULL;}
}

void freeCells(LSTMCellTest* c){
    LSTMCellTest* ptr = c;

   
    while(ptr->next){
        ptr = ptr->next;
    }

    while(ptr){
        if(ptr->next) {free(ptr->next); ptr->next = NULL;}
        if(ptr->isInputLayer) { free(ptr->input); ptr->input = NULL;}
        if(ptr->isOutputLayer) {free(ptr->output); ptr->output=NULL;}
        ptr = ptr->prev;
        
    }
    if(c) {free(c); c=NULL;}
}

//This is where user test their model
int test(char* src, char* paramSrc){
    
    ParamInfo* param = getParam(paramSrc);
    
    TestCaseInfo* testCases = getTestCases(src, param->nextLine, param->testCases, param->inputLength, param->hiddenLength, param->outputLength, param->inputCellNum, param->outputCellNum);
    
    InputInfo* input = (InputInfo*)malloc(sizeof(InputInfo));
   
    input->inputLength = testCases->inputLength;
    input->outputLength = testCases->outputLength;
    input->inputCellNum = testCases->inputCellNum;
    input->outputCellNum = testCases->outputCellNum;
    input->inputMatrix = testCases->input[0];

    float* forgetGate = (float*)calloc(input->hiddenLength, sizeof(float));
    float* inputGate = (float*)calloc(input->hiddenLength, sizeof(float));
    float* candidateValueGate = (float*)calloc(input->hiddenLength, sizeof(float));
    float* outputGate = (float*)calloc(input->hiddenLength, sizeof(float));

    float* hidden = (float*)calloc(input->hiddenLength, sizeof(float));
    float* cell = (float*)calloc(input->hiddenLength, sizeof(float));

    
    LSTMNetworkTest* n = initTestNetwork(param, testCases->inputCellNum, testCases->outputCellNum);
    LSTMCellTest* c = initTestCell(input);
    
    float predict;
    float actual;
    // printf("[TEST]%d\n",testCases->testCases);
    printf("PREDICT  \tACTUAL  \tABSOLUTE ERROR\n");
    for(int i = 0;i<testCases->testCases;i++){
        updateInput(c, testCases->input[i], testCases->inputCellNum);
        
        // for(int j = 0;j<testCases->inputCellNum;j++){
            // for(int k = 0;k<testCases->inputLength;k++){
                // printf("%.3f ",testCases->input[i][j][k]);
            // }
            // printf("\n");
        // }

        forwardPropagationTest(c,n, forgetGate,inputGate,candidateValueGate,outputGate,hidden,cell);
        //  printf("[TEST]\n");
        LSTMCellTest* temp = c;
        while(temp!=NULL){
            if(temp->isOutputLayer){
                for(int j = 0;j<testCases->outputLength;j++){
                    predict = temp->output[j];
                    printf("%.6f\t%.6f\t%.6f\n",predict, testCases->output[i][0][j], fabs(predict-testCases->output[i][0][j]));
                }
            }
            temp = temp->next;
        }
    }
    


    //Free pointers
    if(!inputGate){free(inputGate);inputGate=NULL;}
    if(!candidateValueGate){free(candidateValueGate);candidateValueGate=NULL;}
    
    if(!outputGate){free(outputGate);outputGate=NULL;}
    if(!hidden){free(hidden);hidden=NULL;}
    if(!cell){free(cell);cell=NULL;}
    freeNetworkPtrs(n);
    freeCells(c);
    
    for(int i = 0;i<testCases->testCases-1;i++){
        for(int j = 0;j<testCases->inputCellNum;j++){
            if(testCases->input[i][j]) {free(testCases->input[i][j]); testCases->input[i][j]=NULL;}
        }
        if(!testCases->input[i]){free(testCases->input[i]); testCases->input[i] = NULL;}
    }
    if(!testCases->input[testCases->testCases-1]){free(testCases->input[testCases->testCases-1]);testCases->input[testCases->testCases-1]=NULL;}
    if(!testCases->input){free(testCases->input);testCases->input=NULL;}
   
    for(int i = 0;i<testCases->testCases;i++){
        for(int j = 0;j<testCases->outputCellNum;j++){
            if(testCases->output[i][j]) {free(testCases->output[i][j]); testCases->output[i][j]=NULL;}
        }
        if(!testCases->output[i]){free(testCases->output[i]); testCases->output[i] = NULL;}
    }
    if(!testCases->output){free(testCases->output);testCases->output=NULL;}
    if(!testCases){free(testCases);testCases=NULL;}
    if(!param){free(param);param=NULL;}
    if(!input){free(input);input=NULL;}
}