#include <stdio.h>
#include <stdlib.h>
#include "deploy.h"
#include "fileUtil.h"
#include "mathUtil.h"

LSTMNetworkDeploy* initNetwork(ParamInfo* param, int inputCellNum, int outputCellNum){
    LSTMNetworkDeploy* n = (LSTMNetworkDeploy*)malloc(sizeof(LSTMNetworkDeploy));
    n->inputLength = param->inputLength;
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

LSTMCellDeploy* initCell(InputInfo* input){
    LSTMCellDeploy* res = (LSTMCellDeploy*)malloc(sizeof(LSTMCellDeploy));

    LSTMCellDeploy* ptr = res;
    ptr->isInputLayer = 1;
    ptr->isOutputLayer = 0;
    ptr->input = input->inputMatrix[0];

    ptr->prev = NULL;

    for(int i = 1;i<input->inputCellNum;i++){
        ptr->next = (LSTMCellDeploy*)malloc(sizeof(LSTMCellDeploy));
        ptr->next->prev = ptr;
        ptr = ptr->next;
        ptr->next = NULL;

        ptr->input = input->inputMatrix[i];
        ptr->isInputLayer = 1;
        ptr->isOutputLayer = 0;
    }
    for(int i = 0;i<input->outputCellNum;i++){
        ptr->next = (LSTMCellDeploy*)malloc(sizeof(LSTMCellDeploy));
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

//Perform forward propagation in LSTM network
void forwardPropagation(LSTMCellDeploy* root, LSTMNetworkDeploy* n){
    //LSTM cell pointer
    LSTMCellDeploy* ptr = root;

    int isPrev = 0;

    float* forgetGate = (float*)calloc(n->inputLength, sizeof(float));
    float* inputGate = (float*)calloc(n->inputLength, sizeof(float));
    float* candidateValueGate = (float*)calloc(n->inputLength, sizeof(float));
    float* outputGate = (float*)calloc(n->inputLength, sizeof(float));

    float* hidden = (float*)calloc(n->inputLength, sizeof(float));
    float* cell = (float*)calloc(n->inputLength, sizeof(float));

    
    while(ptr){
        //Check whether there is a previous cell
        isPrev = !!ptr->prev;
        
        
        //Gates Handling
        //Use matrix multiplication, addition and element-wise tanh/sigmoid to derive gates.
        float* prevHidden = (isPrev)? hidden: NULL;
        
       
        actWeightedSum(forgetGate, ptr->input, prevHidden, n->forgetGateBias, n->forgetGateWeight, 0, n->inputLength);
        actWeightedSum(inputGate, ptr->input, prevHidden, n->inputGateBias, n->inputGateWeight, 0, n->inputLength);
        actWeightedSum(candidateValueGate, ptr->input, prevHidden, n->candidateValueGateBias, n->candidateValueGateWeight, 1, n->inputLength);
        actWeightedSum(outputGate, ptr->input, prevHidden, n->outputGateBias, n->outputGateWeight, 0, n->inputLength);
        
        
        //Hidden Layer, Cell Layer
        //Use hadamard multiplication to obtain new hidden and cell states
        if(isPrev)
            cellHadamard(cell, isPrev, cell, forgetGate, inputGate, candidateValueGate, n->inputLength);
        else
            cellHadamard(cell, isPrev, NULL, forgetGate, inputGate, candidateValueGate, n->inputLength);
        hiddenHadamard(hidden, cell, outputGate, n->inputLength);
        
        //Output Layer
        //Use matrix multiplication and addition to derive the output layer, given that the cell generate an output vector.
        if(ptr->isOutputLayer){
            weightedSum(ptr->output, hidden, n->outputLayerBias, n->outputLayerWeight, n->outputLength, n->inputLength);
        }
        

        ptr = ptr->next;
    }
    free(forgetGate);
    free(inputGate);
    free(candidateValueGate);
    free(outputGate);
    free(hidden);
    free(cell);
}

void freeNetworkPtrs(LSTMNetworkDeploy* n){
    if(n->forgetGateWeight) {freePtrs(n->forgetGateWeight, n->inputLength); n->forgetGateWeight = NULL;}
    if(n->inputGateWeight) {freePtrs(n->inputGateWeight, n->inputLength); n->inputGateWeight = NULL;}
    if(n->candidateValueGateWeight) {freePtrs(n->candidateValueGateWeight, n->inputLength); n->candidateValueGateWeight = NULL;}
    if(n->outputGateWeight) {freePtrs(n->outputGateWeight, n->inputLength);  n->outputGateWeight = NULL;}
    if(n->outputLayerWeight) {freePtrs(n->outputLayerWeight, n->outputLength); n->outputLayerWeight = NULL;}

    if(n->forgetGateBias) {free(n->forgetGateBias); n->forgetGateBias = NULL;}
    if(n->inputGateBias) {free(n->inputGateBias); n->inputGateBias = NULL;}
    if(n->candidateValueGateBias) {free(n->candidateValueGateBias); n->candidateValueGateBias = NULL;}
    if(n->outputGateBias) {free(n->outputGateBias); n->outputGateBias = NULL;}
    if(n->outputLayerBias) {free(n->outputLayerBias); n->outputLayerBias = NULL;}

    free(n);
}

void freeCells(LSTMCellDeploy* c){
    LSTMCellDeploy* ptr = c;

   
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

// int main(){

//     ParamInfo* param = getParam("./text/param.txt");
//     InputInfo* input = getInput("./text/input.txt");
//     if(param->inputLength != input->inputLength || param->outputLength != input->outputLength){
//         printf("Incompatible Lengths");
//         exit(-1);
//     }

//     LSTMNetworkDeploy* n = initNetwork(param,input->inputCellNum, input->outputCellNum);
//     LSTMCellDeploy* c = initCell(input);

//     forwardPropagation(c, n);
    

//     LSTMCellDeploy* temp = c;
//     while(temp!=NULL){
//         if(temp->isOutputLayer){
//             for(int i = 0;i<n->outputLength;i++) printf("%f ",temp->output[i]);
//             printf("\n");
//         }
//         temp = temp->next;
//     }

    
//     freeNetworkPtrs(n);
   
//     freeCells(c);
    
//     free(param);
//     free(input->inputMatrix);
//     free(input);

    
//     return 0;
// }