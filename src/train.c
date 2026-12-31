#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "train.h"
#include "mathUtil.h"
#include "fileUtil.h"


//Initialize LSTM Network and assign variables (weights and bias).
LSTMNetwork* initNetwork(int inputLength, int hiddenLength, int outputLength, int inputCellNum, int outputCellNum){
    LSTMNetwork* network = (LSTMNetwork*)malloc(sizeof(LSTMNetwork));
    network->inputLength = inputLength;
    network->hiddenLength = hiddenLength;
    network->outputLength = outputLength;
    network->inputCellNum = inputCellNum;
    network->outputCellNum = outputCellNum;

    network->forgetGateWeight = initMatrix(hiddenLength, hiddenLength + inputLength, 1);
    network->inputGateWeight = initMatrix(hiddenLength, hiddenLength + inputLength, 1);
    network->candidateValueGateWeight = initMatrix(hiddenLength, hiddenLength + inputLength, 1);
    network->outputGateWeight = initMatrix(hiddenLength, hiddenLength + inputLength, 1);
    network->outputLayerWeight = initMatrix(outputLength, hiddenLength, 1);

    network->forgetGateBias = calloc(hiddenLength, sizeof(float));
    network->inputGateBias = calloc(hiddenLength, sizeof(float));
    network->candidateValueGateBias = calloc(hiddenLength, sizeof(float));
    network->outputGateBias = calloc(hiddenLength, sizeof(float));
    network->outputLayerBias = calloc(outputLength, sizeof(float));

    network->forgetGateWeightGrad = initMatrix(hiddenLength, hiddenLength + inputLength, 0);
    network->inputGateWeightGrad = initMatrix(hiddenLength, hiddenLength + inputLength, 0);
    network->candidateValueGateWeightGrad = initMatrix(hiddenLength, hiddenLength + inputLength, 0);
    network->outputGateWeightGrad = initMatrix(hiddenLength, hiddenLength + inputLength, 0);
    network->outputLayerWeightGrad = initMatrix(outputLength, hiddenLength, 0);

    network->forgetGateBiasGrad = calloc(hiddenLength, sizeof(float));
    network->inputGateBiasGrad = calloc(hiddenLength, sizeof(float));
    network->candidateValueGateBiasGrad = calloc(hiddenLength, sizeof(float));
    network->outputGateBiasGrad = calloc(hiddenLength, sizeof(float));
    network->outputLayerBiasGrad = calloc(outputLength, sizeof(float));

    network->deltaH = calloc(hiddenLength, sizeof(float));
    network->deltaC = calloc(hiddenLength, sizeof(float));
    network->deltaO = calloc(hiddenLength, sizeof(float));
    network->deltaI = calloc(hiddenLength, sizeof(float));
    network->deltaHatC = calloc(hiddenLength, sizeof(float));
    network->deltaF = calloc(hiddenLength, sizeof(float));
    network->deltaHC = calloc(hiddenLength, sizeof(float));

    return network;
}

//Free all the pointers inside the LSTM network.
void freeNetwork(LSTMNetwork* n){
    freePtrs(n->forgetGateWeight, n->hiddenLength); n->forgetGateWeight = NULL;
    freePtrs(n->inputGateWeight, n->hiddenLength); n->inputGateWeight = NULL;
    freePtrs(n->candidateValueGateWeight, n->hiddenLength); n->candidateValueGateWeight = NULL;
    freePtrs(n->outputGateWeight, n->hiddenLength); n->outputGateWeight = NULL;
    freePtrs(n->outputLayerWeight, n->outputLength); n->outputLayerWeight = NULL;

    free(n->forgetGateBias); n->forgetGateBias = NULL;
    free(n->inputGateBias); n->inputGateBias = NULL;
    free(n->candidateValueGateBias); n->candidateValueGateBias = NULL;
    free(n->outputGateBias); n->outputGateBias = NULL;
    free(n->outputLayerBias); n->outputLayerBias = NULL;

    
    freePtrs(n->forgetGateWeightGrad, n->hiddenLength); n->forgetGateWeightGrad = NULL;
    freePtrs(n->inputGateWeightGrad, n->hiddenLength); n->inputGateWeightGrad = NULL;
    freePtrs(n->candidateValueGateWeightGrad, n->hiddenLength); n->candidateValueGateWeightGrad = NULL;
    freePtrs(n->outputGateWeightGrad, n->hiddenLength); n->outputGateWeightGrad = NULL;
    freePtrs(n->outputLayerWeightGrad, n->outputLength); n->outputLayerWeightGrad = NULL;

    free(n->forgetGateBiasGrad); n->forgetGateBiasGrad = NULL;
    free(n->inputGateBiasGrad); n->inputGateBiasGrad = NULL;
    free(n->candidateValueGateBiasGrad); n->candidateValueGateBiasGrad = NULL;
    free(n->outputGateBiasGrad); n->outputGateBiasGrad = NULL;
    free(n->outputLayerBiasGrad); n->outputLayerBiasGrad = NULL;

    free(n->deltaH); n->deltaH = NULL;
    free(n->deltaO); n->deltaO = NULL;
    free(n->deltaI); n->deltaI = NULL;
    free(n->deltaHatC); n->deltaHatC = NULL;
    free(n->deltaF); n->deltaF = NULL;
    free(n->deltaHC); n->deltaHC = NULL;
    free(n->deltaC); n->deltaC = NULL;

    free(n); n = NULL;
}

//Initialize a single LSTM cell in a time step.
LSTMCell* initCell(LSTMNetwork* n, float* inputVec, int isInputLayer, int isOutputLayer){
    LSTMCell* res = (LSTMCell*)malloc(sizeof(LSTMCell));
    res->isOutputLayer = isOutputLayer;
    res->isInputLayer = isInputLayer;

    //Update to user define later
    if(isInputLayer)
        res->input = inputVec;
    else   
        res->input = calloc(n->inputLength, sizeof(float));
    res->hidden = calloc(n->hiddenLength, sizeof(float));
    res->cell = calloc(n->hiddenLength, sizeof(float));
    res->output = calloc(n->outputLength, sizeof(float));
    res->forgetGate = calloc(n->hiddenLength, sizeof(float));
    res->inputGate = calloc(n->hiddenLength, sizeof(float));
    res->candidateValueGate = calloc(n->hiddenLength, sizeof(float));
    res->outputGate = calloc(n->hiddenLength, sizeof(float));
    res->errorGrad = calloc(n->outputLength, sizeof(float));

    res->prev = NULL;
    res->next = NULL;

    return res;
}

void addCell(LSTMCell* root, LSTMNetwork* n, float* inputVec, int isOutputLayer, int isInputLayer){
    LSTMCell* ptr = root;
    while(ptr->next){
        ptr = ptr->next;
    }
    ptr->next = initCell(n,inputVec, isOutputLayer, isInputLayer);
    ptr->next->prev = ptr;
}

void freeLSTMCells(LSTMCell* root){
    LSTMCell* ptr = root;

   
    while(ptr->next){
        ptr = ptr->next;
    }

    while(ptr){
        if(ptr->next) {free(ptr->next); ptr->next = NULL;}
        if(ptr->input) { free(ptr->input); ptr->input = NULL;}
        if(ptr->hidden) { free(ptr->hidden); ptr->hidden = NULL;}
        if(ptr->cell) {free(ptr->cell); ptr->cell=NULL;}
        if(ptr->output) {free(ptr->output); ptr->output=NULL;}
        if(ptr->forgetGate) {free(ptr->forgetGate); ptr->forgetGate=NULL;}
        if(ptr->inputGate) {free(ptr->inputGate); ptr->inputGate=NULL;}
        if(ptr->candidateValueGate) {free(ptr->candidateValueGate); ptr->candidateValueGate=NULL;}
        if(ptr->outputGate) {free(ptr->outputGate); ptr->outputGate = NULL;}
        if(ptr->errorGrad){free(ptr->errorGrad); ptr->errorGrad=NULL;}

        ptr = ptr->prev;
    }
    if(root) {free(root); root=NULL;}
}

//An auxillary function that print information about the network
void printCellInformation(LSTMCell* root, LSTMNetwork* n){
    LSTMCell* ptr = root;
    int count = 1;

    printf("=====\nNetwork Information\n=====\n");
    printf("Forget Gate Weight:\n");
    printMatrix(n->forgetGateWeight, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Forget Gate Bias:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->forgetGateBias[i]);
    printf("\n\n");

    printf("Input Gate Weight:\n");
    printMatrix(n->inputGateWeight, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Input Gate Bias:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->inputGateBias[i]);
    printf("\n\n");

    printf("Candidate Value Gate Weight:\n");
    printMatrix(n->candidateValueGateWeight, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Candidate Value Gate Bias:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->candidateValueGateBias[i]);
    printf("\n\n");

    printf("Output Gate Weight:\n");
    printMatrix(n->outputGateWeight, n->hiddenLength, n->inputLength + n->hiddenLength);   
    printf("Output Gate Bias:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->outputGateBias[i]);
    printf("\n\n");

    printf("Output Layer Weight:\n");
    printMatrix(n->outputLayerWeight, n->outputLength, n->hiddenLength);  
    printf("Output Layer Bias:\n");
    for(int i = 0;i<n->outputLength;i++) printf("%.3f ",n->outputLayerBias[i]);
    printf("\n\n");

    printf("Delta H:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaH[i]);
    printf("\n\n");

     printf("Delta C:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaHC[i]);
    printf("\n\n");

     printf("Delta O:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaO[i]);
    printf("\n\n");

     printf("Delta I:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaI[i]);
    printf("\n\n");

     printf("Delta Hat C:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaHatC[i]);
    printf("\n\n");

    printf("Delta F:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ", n->deltaF[i]);
    printf("\n\n");

    printf("Forget Gate Weight Grad:\n");
    printMatrix(n->forgetGateWeightGrad, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Forget Gate Bias Grad:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->forgetGateBiasGrad[i]);
    printf("\n\n");

    printf("Input Gate Weight Grad:\n");
    printMatrix(n->inputGateWeightGrad, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Input Gate Bias Grad:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->inputGateBiasGrad[i]);
    printf("\n\n");

    printf("Candidate Value Gate Weight Grad:\n");
    printMatrix(n->candidateValueGateWeightGrad, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Candidate Value Gate Bias Grad:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->candidateValueGateBiasGrad[i]);
    printf("\n\n");

    printf("Output Gate Weight Grad:\n");
    printMatrix(n->outputGateWeightGrad, n->hiddenLength, n->inputLength + n->hiddenLength);
    printf("Output Gate Bias Grad:\n");
    for(int i = 0;i<n->hiddenLength;i++) printf("%.3f ",n->outputGateBiasGrad[i]);
    printf("\n\n");

    printf("Output Layer Weight Grad:\n");
    printMatrix(n->outputLayerWeightGrad, n->outputLength, n->inputLength);
    printf("Output Layer Bias Grad:\n");
    for(int i = 0;i<n->outputLength;i++) printf("%.3f ",n->outputLayerBiasGrad[i]);
    printf("\n\n");


    while(ptr){
        printf("=====\nCell %d \n=====\n",count);
        if(ptr->input){
            printf("Input: ");
            for(int i = 0;i<n->inputLength;i++) {printf("%.3f ",ptr->input[i]);}
            printf("\n");
        }
        
        printf("Forget Gate: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->forgetGate[i]);}
        printf("\n");
        printf("Input Gate: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->inputGate[i]);}
        printf("\n");
        printf("Candidate Value Gate: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->candidateValueGate[i]);}
        printf("\n");
        printf("Output Gate: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->outputGate[i]);}
        printf("\n");
        printf("Hidden State: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->hidden[i]);}
        printf("\n");
        printf("Cell State: ");
        for(int i = 0;i<n->hiddenLength;i++) {printf("%.3f ",ptr->cell[i]);}
        printf("\n");
        if(ptr->isOutputLayer){
            printf("Output Layer: ");
            for(int i = 0;i<n->outputLength;i++) {printf("%.3f ",ptr->output[i]);}
            printf("\n");
        }
        printf("Error Grad Weight:");
        for(int i = 0;i<n->outputLength;i++) {printf("%.3f ",ptr->errorGrad[i]);}
        printf("\n\n");
    
        
        count += 1;
        ptr = ptr->next;
    }
    printf("=====\nEND OF REPORT\n=====\n");
}

//Perform forward propagation in LSTM network
void forwardPropagation(LSTMCell* root, LSTMNetwork* n){
    //LSTM cell pointer
    LSTMCell* ptr = root;

    int isPrev = 0;
    
    while(ptr){
        //Check whether there is a previous cell
        isPrev = !!ptr->prev;

        
        //Gates Handling
        //Use matrix multiplication, addition and element-wise tanh/sigmoid to derive gates.
        float* prevHidden = (isPrev)? ptr->prev->hidden: NULL;
        
        actWeightedSumInput(ptr->forgetGate, ptr->input, prevHidden, n->forgetGateBias, n->forgetGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(ptr->inputGate, ptr->input, prevHidden, n->inputGateBias, n->inputGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(ptr->candidateValueGate, ptr->input, prevHidden, n->candidateValueGateBias, n->candidateValueGateWeight, 1,n->inputLength, n->hiddenLength, n->hiddenLength);
        actWeightedSumInput(ptr->outputGate, ptr->input, prevHidden, n->outputGateBias, n->outputGateWeight, 0, n->inputLength, n->hiddenLength, n->hiddenLength);
        
        //Hidden Layer, Cell Layer
        //Use hadamard multiplication to obtain new hidden and cell states
        if(isPrev)
            cellHadamard(ptr->cell, isPrev, ptr->prev->cell, ptr->forgetGate, ptr->inputGate, ptr->candidateValueGate, n->hiddenLength);
        else
            cellHadamard(ptr->cell, isPrev, NULL, ptr->forgetGate, ptr->inputGate, ptr->candidateValueGate, n->hiddenLength);
        hiddenHadamard(ptr->hidden, ptr->cell, ptr->outputGate, n->hiddenLength);
        
        //Output Layer
        //Use matrix multiplication, addition and element-wise tanh/sigmoid to derive the output layer, given that the cell generate an output vector.
        if(ptr->isOutputLayer){
            actWeightedSum(ptr->output, ptr->hidden, n->outputLayerBias, n->outputLayerWeight, 2, n->hiddenLength, n->outputLength);
        }
        

        ptr = ptr->next;
        
    }
}

//Calculate the error between the expected output and model's prediction
float findError(LSTMCell* cell, LSTMNetwork* n, float** expectedOutput){
    LSTMCell* ptr = cell;
    float error = 0;
    int outputIndex = 0;
    while(ptr){
        if(ptr->isOutputLayer){
            for(int i = 0;i<n->outputLength;i++){
                error += (ptr->output[i] - expectedOutput[outputIndex][i]) * (ptr->output[i] - expectedOutput[outputIndex][i]);
                
                ptr->errorGrad[i] = -2 * (expectedOutput[outputIndex][i] - ptr->output[i]);
            }
            outputIndex += 1;
        }
        
        ptr = ptr->next;
    }
    return error;
}

void findDeltaH(LSTMCell* cell, LSTMNetwork* n){
    float temp;
    float* nextDeltaH = malloc(n->hiddenLength * sizeof(float));
    if(!cell->next){
        for(int i = 0;i<n->hiddenLength;i++){
            temp = 0;
            for(int j = 0;j<n->outputLength;j++){
                temp += (1 - cell->output[j] * cell->output[j]) * n->outputLayerWeight[j][i] * cell->errorGrad[j];
            }
            nextDeltaH[i] = temp;
        }
        
    }
    else{
        for(int i = 0;i<n->hiddenLength;i++){
            temp = 0;
            for(int j = 0;j<n->hiddenLength;j++){
                temp += n->deltaO[j] * n->outputGateWeight[j][i] * n->deltaH[j] + 
                                n->deltaC[j] * (n->deltaF[j] * n->forgetGateWeight[j][i] + n->deltaI[j] * n->inputGateWeight[j][i] + n->deltaHatC[j] * n->candidateValueGateWeight[j][i]);
            }
            if(cell->isOutputLayer){
                for(int j = 0;j<n->outputLength;j++){
                    temp += (1 - cell->output[j] * cell->output[j]) * n->outputLayerWeight[j][i] * cell->errorGrad[j];
                    
                }
            }
            nextDeltaH[i] = temp;
        }
    }
    for(int i = 0;i < n->hiddenLength; i++){
        n->deltaH[i] = nextDeltaH[i];
    }
    free(nextDeltaH);
}

void findDeltaC(LSTMCell* cell, LSTMNetwork* n){
    if(!cell->next){
        for(int i = 0;i<n->hiddenLength;i++){
            n->deltaC[i] = n->deltaH[i] * n->deltaHC[i];
        }
    }
    else{
        for(int i = 0;i<n->hiddenLength;i++){
            n->deltaC[i] = n->deltaH[i] * n->deltaHC[i] + n->deltaC[i] * cell->next->forgetGate[i];
        }
    }
}

//Perform backpropagation to find the gradient for each parameter
float backpropagation(LSTMCell* cell, LSTMNetwork* n){
    /*
    1. Calculate delta^h
    2. Calculate delta^c, delta^o, delta^i, delta^hat{c} and delta^f
    3. Find the derivative
    */
   LSTMCell* ptr = cell;
   while(ptr->next) ptr = ptr->next;

   while(ptr){
        //Finding all the deltas

        //Calculate the partial derivatives at a particular time step
        
        
        findDeltaH(ptr,n);

        for(int i = 0;i<n->hiddenLength;i++){
            n->deltaHC[i] = ptr->outputGate[i] * (1 - tanh(ptr->cell[i]) * tanh(ptr->cell[i]));
            n->deltaO[i] = ptr->outputGate[i] * (1 - ptr->outputGate[i]) * tanh(ptr->cell[i]);
            n->deltaI[i] = ptr->candidateValueGate[i] * ptr->inputGate[i] * (1 - ptr->inputGate[i]);
            n->deltaHatC[i] = ptr->inputGate[i] * (1 - ptr->candidateValueGate[i] * ptr->candidateValueGate[i]);
            n->deltaF[i] = (!!ptr->prev)? ptr->prev->cell[i] * (ptr->forgetGate[i] * (1 - ptr->forgetGate[i])): 0;
        }   
        
        
        findDeltaC(ptr, n);

        //Output Layer
        if(ptr->isOutputLayer){
            //output layer weight 
            for(int i = 0;i<n->outputLength;i++){
                for(int j = 0;j<n->hiddenLength;j++){
                    n->outputLayerWeightGrad[i][j] += ptr->errorGrad[i] * ptr->hidden[j] * (1 - ptr->output[i] * ptr->output[i]); 
                }

            }
            //output layer bias
            for(int i = 0;i<n->outputLength;i++){
                n->outputLayerBiasGrad[i] += ptr->errorGrad[i] * (1 - ptr->output[i] * ptr->output[i]);
            }
        }
        
        //Output Gate
        for(int i = 0;i<n->hiddenLength;i++){
            n->outputGateBiasGrad[i] += n->deltaH[i] * n->deltaO[i];
        }
        
        for(int i = 0;i<n->hiddenLength;i++){
            //Since it involves concatenating hidden state from previous time step and input layer from current time step, a condition is required.
            for(int j = 0;j<n->hiddenLength;j++){
                n->outputGateWeightGrad[i][j] += (!!ptr->prev)? n->deltaH[i] * n->deltaO[i] * ptr->prev->hidden[j]: 0;
            }
            
            for(int j = 0;j<n->inputLength;j++){
                n->outputGateWeightGrad[i][j+n->hiddenLength] += (ptr->isInputLayer)? n->deltaH[i] * n->deltaO[i] * ptr->input[j]: 0;
            }
        }
        
        //Forget Gate
        for(int i = 0;i<n->hiddenLength;i++){
            n->forgetGateBiasGrad[i] += n->deltaC[i] * n->deltaF[i];
        }
        for(int i = 0;i<n->hiddenLength;i++){
            for(int j = 0;j<n->hiddenLength;j++){
                n->forgetGateWeightGrad[i][j] += (!!ptr->prev)? n->deltaC[i] * n->deltaF[i] * ptr->prev->hidden[j]: 0;
            }
            for(int j = 0;j<n->inputLength;j++){
                n->forgetGateWeightGrad[i][j+n->hiddenLength] += (ptr->isInputLayer)? n->deltaC[i] * n->deltaF[i] * ptr->input[j]: 0;
            }
        }

        //Input Gate
        for(int i = 0;i<n->hiddenLength;i++){
            n->inputGateBiasGrad[i] += n->deltaC[i] * n->deltaI[i];
        }
        for(int i = 0;i<n->hiddenLength;i++){
            for(int j = 0;j<n->hiddenLength;j++){
                n->inputGateWeightGrad[i][j] += (!!ptr->prev)? n->deltaC[i] * n->deltaI[i] * ptr->prev->hidden[j]: 0;
            }
            for(int j = 0;j<n->inputLength;j++){
                n->inputGateWeightGrad[i][j+n->hiddenLength] += (ptr->isInputLayer)? n->deltaC[i] * n->deltaI[i] * ptr->input[j]: 0;
            }
        }

        //Candidate Value Gate
        for(int i = 0;i<n->hiddenLength;i++){
            n->candidateValueGateBiasGrad[i] += n->deltaC[i] * n->deltaHatC[i];
        }
        for(int i = 0;i<n->hiddenLength;i++){
            for(int j = 0;j<n->hiddenLength;j++){
                n->candidateValueGateWeightGrad[i][j] += (!!ptr->prev)? n->deltaC[i] * n->deltaHatC[i] * ptr->prev->hidden[j]: 0;
            }
            for(int j = 0;j<n->inputLength;j++){
                n->candidateValueGateWeightGrad[i][j+n->hiddenLength] += (ptr->isInputLayer)? n->deltaC[i] * n->deltaHatC[i] * ptr->input[j]: 0;
            }
        }   
        ptr = ptr->prev;
   }
}

//Using Stochastic Gradient Descent to update parameters
void optimizer(LSTMNetwork* n, float learningRate){
    for(int i = 0;i<n->hiddenLength;i++){
        n->forgetGateBias[i] -= n->forgetGateBiasGrad[i] * learningRate;
        n->inputGateBias[i] -= n->inputGateBiasGrad[i] * learningRate;
        n->candidateValueGateBias[i] -= n->candidateValueGateBiasGrad[i] * learningRate;
        n->outputGateBias[i] -= n->outputGateBiasGrad[i] * learningRate;
        for(int j = 0;j<n->inputLength + n->hiddenLength;j++){
            n->forgetGateWeight[i][j] -= n->forgetGateWeightGrad[i][j] * learningRate;
            n->inputGateWeight[i][j] -= n->inputGateWeightGrad[i][j] * learningRate;
            n->candidateValueGateWeight[i][j] -= n->candidateValueGateWeightGrad[i][j] * learningRate;
            n->outputGateWeight[i][j] -= n->outputGateWeightGrad[i][j] * learningRate;
        }
    }

    for(int i = 0;i<n->outputLength;i++){
        n->outputLayerBias[i] -= n->outputLayerBiasGrad[i] * learningRate;
        for(int j = 0;j<n->hiddenLength;j++){
            n->outputLayerWeight[i][j] -= n->outputLayerWeightGrad[i][j] * learningRate;
        }
    }
}

//Insert test cases from file.
void insertTestCase(TestCaseInfo* info, LSTMCell* root, int setIndex){
    LSTMCell* ptr = root;
    for(int i = 0;i<info->inputCellNum;i++){
        ptr->input = info->input[setIndex][i];
        ptr = ptr->next;
    }
}

//Reset gradients
void resetGradients(LSTMNetwork* n){
   for(int i = 0;i<n->hiddenLength;i++){
        n->forgetGateBiasGrad[i] = n->inputGateBiasGrad[i] = n->candidateValueGateBiasGrad[i] = n->outputGateBiasGrad[i] = 0;
        for(int j = 0;j<n->inputLength + n->hiddenLength;j++){
            n->forgetGateWeightGrad[i][j] = n->inputGateWeightGrad[i][j] = n->candidateValueGateWeightGrad[i][j] = n->outputGateWeightGrad[i][j] = 0;
        }
   }
   for(int i = 0;i<n->outputLength;i++){
        n->outputLayerBiasGrad[i] = 0;
        for(int j = 0;j<n->hiddenLength;j++){
            n->outputLayerWeightGrad[i][j] = 0;
        }
   }
}

int train(char* src, int trainingDataCount, int testDataCount, int inputCellNum, int outputCellNum, int inputLength, int hiddenLength, int outputLength , int epoch, float learningRate){

    TestCaseInfo* info = getTestCases(src, 0, trainingDataCount, inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum);
    
    LSTMNetwork* n = initNetwork(inputLength, hiddenLength, outputLength, inputCellNum, outputCellNum);
    LSTMCell* c = initCell(n, NULL, 1, 0);
    
    for(int i = 0;i<inputCellNum-1;i++){
        addCell(c, n, NULL, 1, 0);
    }
    for(int i = 0;i<outputCellNum;i++){
        addCell(c,n,NULL, 0,1);
    }
    
    double error;
    int count = 1;
    double min = 20000;
    int minIteration = 0;

    for(int i = 0;i<epoch;i++){
        error = 0;
        for(int j = 0;j<info->testCases;j++){
            insertTestCase(info, c, j);
            forwardPropagation(c, n);
            error += findError(c,n,info->output[j]);
            backpropagation(c, n);
            optimizer(n, learningRate);
            resetGradients(n);
        }
        printf("[DISCREPTENCY]: %f %d\n",error,count);
        if(error<min){
            min = error;
            minIteration = count;
        }
        count+= 1;
    }
    printCellInformation(c, n);
    printParam("data/param.txt", info->inputCellNum + info->outputCellNum + info->testCases - 1, testDataCount, inputCellNum, outputCellNum, n->inputLength, n->hiddenLength, n->outputLength, 
                n->forgetGateWeight, n->inputGateWeight, n->candidateValueGateWeight, n->outputGateWeight, n->outputLayerWeight, 
                n->forgetGateBias, n->inputGateBias, n->candidateValueGateBias, n->outputGateBias, n->outputLayerBias);
    
    printf("[LEAST ERROR AT ITERATION %d WITH ERROR %f]\n",minIteration, min);

    

   
    freeNetwork(n);
    for(int i = 0;i<info->testCases-1;i++){
        for(int j = 0;j<info->inputCellNum;j++){
            if(info->input[i][j]) {free(info->input[i][j]); info->input[i][j]=NULL;}
        }
        free(info->input[i]); info->input[i] = NULL;
    }
    free(info->input[info->testCases-1]);
    free(info->input);

    for(int i = 0;i<info->testCases;i++){
        for(int j = 0;j<info->outputCellNum;j++){
            if(info->output[i][j]) {free(info->output[i][j]); info->output[i][j]=NULL;}
        }
        free(info->output[i]); info->output[i] = NULL;
    }
    free(info->output);
    free(info);

    freeLSTMCells(c);

    


    return 0;   
}
