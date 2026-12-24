#ifndef DEPLOY_H
#define DEPLOY_H

//Store information for the whole network
//Remove all gradients because there is no need to backpropagate
typedef struct LSTMNetworkDeploy{
    //Input length and output length
    int inputLength, outputLength, inputCellNum, outputCellNum;
    
    //Weight and biases
    float** forgetGateWeight, **inputGateWeight, **candidateValueGateWeight, **outputGateWeight, **outputLayerWeight;
    float* forgetGateBias, *inputGateBias, *candidateValueGateBias, *outputGateBias, *outputLayerBias;
}LSTMNetworkDeploy;

//Store information for a single cell at a particular time step.
//Remove gates, hidden and cell state because there is no need to backpropagate
typedef struct LSTMCellDeploy{
    //Since the model is asynchronous, output layer is optional
    int isOutputLayer, isInputLayer;

    //input, hidden state, cell states
    float* input, *output;

    //Using linked list for transfering information between cells.
    struct LSTMCellDeploy* next, *prev;

}LSTMCellDeploy;

#endif