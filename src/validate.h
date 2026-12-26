#ifndef VALIDATE_H
#define VALIDATE_H
typedef struct LSTMNetworkTest{
    //Input length and output length
    int inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum;
    
    //Weight and biases
    float** forgetGateWeight, **inputGateWeight, **candidateValueGateWeight, **outputGateWeight, **outputLayerWeight;
    float* forgetGateBias, *inputGateBias, *candidateValueGateBias, *outputGateBias, *outputLayerBias;
}LSTMNetworkTest;

//Store information for a single cell at a particular time step.
//Remove gates, hidden and cell state because there is no need to backpropagate
typedef struct LSTMCellTest{
    //Since the model is asynchronous, output layer is optional
    int isOutputLayer, isInputLayer;

    //input, hidden state, cell states
    float* input, *output;

    //Using linked list for transfering information between cells.
    struct LSTMCellTest* next, *prev;

}LSTMCellTest;

//This is where user test their model
int test(char* src, char* paramSrc);
#endif
