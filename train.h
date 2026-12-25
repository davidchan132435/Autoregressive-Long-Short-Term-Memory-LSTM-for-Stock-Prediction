#ifndef TRAIN_H
#define TRAIN_H

//Store information for the whole network
typedef struct LSTMNetwork{
    //Input length and output length
    int inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum;
    
    //Weight and biases
    float** forgetGateWeight, **inputGateWeight, **candidateValueGateWeight, **outputGateWeight, **outputLayerWeight;
    float* forgetGateBias, *inputGateBias, *candidateValueGateBias, *outputGateBias, *outputLayerBias;

    
    float** forgetGateWeightGrad, **inputGateWeightGrad, **candidateValueGateWeightGrad, **outputGateWeightGrad, **outputLayerWeightGrad;
    float* forgetGateBiasGrad, *inputGateBiasGrad, *candidateValueGateBiasGrad, *outputGateBiasGrad, *outputLayerBiasGrad;

    float* deltaH, *deltaO, *deltaI, *deltaHatC, *deltaF, *deltaC, *deltaHC;

}LSTMNetwork;

//Store information for a single cell at a particular time step.
typedef struct LSTMCell{
    //Since the model is asynchronous, output layer is optional
    int isOutputLayer, isInputLayer;

    //input, hidden state, cell states
    float* input, *hidden, *cell, *output;

    //Forget gate, input gate, candidate value gate and output gate
    float* forgetGate, *inputGate, *candidateValueGate, *outputGate;

    //Weigh and bias gradient
    float* errorGrad;

    //Using linked list for transfering information between cells.
    struct LSTMCell* next, *prev;

}LSTMCell;

//Initialize LSTM Network and assign variables (weights and bias).
LSTMNetwork* initNetwork(int inputLength, int hiddenLength, int outputLength, int inputCellNum, int outputCellNum);

//Free all the pointers inside the LSTM network.
void freeNetwork(LSTMNetwork* n);

//Initialize a single LSTM cell in a time step.
LSTMCell* initCell(LSTMNetwork* n, float* inputVec, int isInputLayer, int isOutputLayer);

//An auxillary function that print information about the network
void printCellInformation(LSTMCell* root, LSTMNetwork* n);

//Perform forward propagation in LSTM network
void forwardPropagation(LSTMCell* root, LSTMNetwork* n);

//Calculate the error between the expected output and model's prediction
float findError(LSTMCell* cell, LSTMNetwork* n, float** expectedOutput);

//Perform backpropagation to find the gradient for each parameter
float backpropagation(LSTMCell* cell, LSTMNetwork* n);

//Using Stochastic Gradient Descent to update parameters
void optimizer(LSTMNetwork* n, float learningRate);

//This is where the model gets trained
int train(char* src, int testCount, int inputCellNum, int outputCellNum, int inputLength, int outputLength, int hiddenLength, int epoch, float learningRate);

#endif