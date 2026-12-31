#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fileUtil.h"

//Print parameters in file
void printParam(char* filepath, int nextLine, int testCase, int inputCellNum, int outputCellNum, int inputLength, int hiddenLength, int outputLength, float** forgetGateWeight, float** inputGateWeight, float **candidateValueGateWeight, float** outputGateWeight, float** outputLayerWeight, float* forgetGateBias, float* inputGateBias, float* candidateValueGateBias, float* outputGateBias, float* outputLayerBias){
    FILE* fptr = fopen(filepath, "w");
    //printf("%d\n",nextLine);
    if(!fptr){
        printf("CANT FIND FILE\n");
        exit(-1);
    }

    fprintf(fptr, "Input_Length: %d \nHidden_Length: %d\nOutput_Length: %d\nTest_Case_Start_Line: %d\nTest_Cases: %d\nNumber_of_Input_Cell: %d\nNumber_of_Output_Cell: %d\n\n", inputLength, hiddenLength, outputLength, nextLine, testCase, inputCellNum, outputCellNum);
    
    fprintf(fptr, "Forget Gate Weight (%d, %d):\n",hiddenLength, hiddenLength + inputLength);

    for(int i = 0;i<hiddenLength;i++){
        for(int j = 0;j<hiddenLength + inputLength;j++){
            fprintf(fptr, "%.5f ",forgetGateWeight[i][j]);
        }
        fprintf(fptr,"\n");
    }

    fprintf(fptr, "\nInput Gate Weight (%d, %d):\n",hiddenLength, hiddenLength + inputLength);

    for(int i = 0;i<hiddenLength;i++){
        for(int j = 0;j<hiddenLength + inputLength;j++){
            fprintf(fptr, "%.5f ",inputGateWeight[i][j]);
        }
        fprintf(fptr,"\n");
    }

    fprintf(fptr, "\nCandidate Value Gate Weight (%d, %d):\n",hiddenLength, hiddenLength + inputLength);

    for(int i = 0;i<hiddenLength;i++){
        for(int j = 0;j<hiddenLength + inputLength;j++){
            fprintf(fptr, "%.5f ",candidateValueGateWeight[i][j]);
        }
        fprintf(fptr,"\n");
    }

    fprintf(fptr, "\nOutput Gate Weight (%d, %d):\n",hiddenLength, hiddenLength + inputLength);

    for(int i = 0;i<hiddenLength;i++){
        for(int j = 0;j<hiddenLength + inputLength;j++){
            fprintf(fptr, "%.5f ",outputGateWeight[i][j]);
        }
        fprintf(fptr,"\n");
    }

    fprintf(fptr, "\nOutput Layer Weight (%d, %d):\n",outputLength, hiddenLength);

    for(int i = 0;i<outputLength;i++){
        for(int j = 0;j<hiddenLength;j++){
            fprintf(fptr, "%.5f ",outputLayerWeight[i][j]);
        }
        fprintf(fptr,"\n");
    }

    fprintf(fptr, "\nForget Gate Bias (%d):\n",hiddenLength);
    for(int i = 0;i<hiddenLength;i++){
        fprintf(fptr, "%.5f ", forgetGateBias[i]);
    }
    fprintf(fptr,"\n");

    fprintf(fptr, "\nInput Gate Bias (%d):\n",hiddenLength);
    for(int i = 0;i<hiddenLength;i++){
        fprintf(fptr, "%.5f ", inputGateBias[i]);
    }
    fprintf(fptr,"\n");

    fprintf(fptr, "\nCandidate Value Gate Bias (%d):\n",hiddenLength);
    for(int i = 0;i<hiddenLength;i++){
        fprintf(fptr, "%.5f ", candidateValueGateBias[i]);
    }
    fprintf(fptr,"\n");

    fprintf(fptr, "\nOutput Gate Bias (%d):\n",hiddenLength);
    for(int i = 0;i<hiddenLength;i++){
        fprintf(fptr, "%.5f ", outputGateBias[i]);
    }
    fprintf(fptr,"\n");

    fprintf(fptr, "\nOutput Layer Bias (%d):\n",outputLength);
    for(int i = 0;i<outputLength;i++){
        fprintf(fptr, "%.5f ", outputLayerBias[i]);
    }
    fprintf(fptr,"\n");

    fclose(fptr);
}


TestCaseInfo* getTestCases(char* filepath, int offset, int dataCount, int inputLength, int hiddenLength, int outputLength, int inputCellNum, int outputCellNum){
    FILE* fptr = fopen(filepath,"r");
    if(!fptr) exit(-1);
    char string[100];

    TestCaseInfo* res = (TestCaseInfo*)malloc(sizeof(TestCaseInfo));

    //Get test cases, input vector length, output vector length, number of input cells and number of output cells
    res->testCases = dataCount - outputCellNum - inputCellNum + 1;
    res->inputLength = inputLength;
    res->hiddenLength = hiddenLength;
    res->outputLength = outputLength;
    res->inputCellNum = inputCellNum;
    res->outputCellNum = outputCellNum;
    
    //Insert input case
    fgets(string,sizeof(string),fptr);
    for(int i = 0; i < offset; i++) fgets(string,sizeof(string),fptr);
    // //printf("[TEST] %s\n",string);

    float*** inputs = (float***)malloc(sizeof(float**) * res->testCases);
    for(int i = 0;i<res->testCases;i++){
        float** matrix = (float**)malloc(sizeof(float*) * res->inputCellNum);
        for(int j = 0;j<res->inputCellNum;j++){
            float* row = calloc(res->inputLength, sizeof(float));
            matrix[j] = row;
        }
        inputs[i] = matrix;
    }

    //Insert first test case
    char* eptr;
    
    for(int i = 0; i < res->inputCellNum;i++){
        fgets(string,sizeof(string),fptr);
        inputs[0][i][0] = strtod(strtok(string," "),&eptr);
         printf("%.3f ", inputs[0][i][0]);
        for(int j = 1; j < res->inputLength; j++){
            inputs[0][i][j] = strtod(strtok(NULL," "),&eptr);
            printf("%.3f ", inputs[0][i][j]);
        }
        printf("\n");
    }
    printf("\n");
    //Insert second to last test cases
    for(int i = 1;i < res->testCases ; i++){
        //Copy the 2nd the last data in the previous testcase.
        for(int j = 0; j < res->inputCellNum - 1 ; j++){
            for(int k = 0;k<res->inputLength;k++){
                inputs[i][j][k] = inputs[i-1][j+1][k];
                printf("%.6f ", inputs[i][j][k]);
            }
            printf("\n");
        }
        //Append the new test case at the end
        
        fgets(string,sizeof(string),fptr);
        printf("[TEST] %s\n",string);
        inputs[i][res->inputCellNum - 1][0] = strtod(strtok(string," "),&eptr);
        printf("%.3f ", inputs[i][res->inputCellNum - 1][0]);
        for(int j = 1; j < res->inputLength;j++){
            inputs[i][res->inputCellNum - 1][j] = strtod(strtok(NULL," "),&eptr); 
            printf("%.3f ", inputs[i][res->inputCellNum - 1][j]);
        }
        printf("\n\n");
    }
    
    //Ground Truth Insertion
    float*** outputs = (float***)malloc(sizeof(float**) * res->testCases);
    for(int i = 0;i<res->testCases;i++){
        float** matrix = (float**)malloc(sizeof(float*) * res->outputCellNum);
        for(int j = 0;j<res->outputCellNum;j++){
            float* row = calloc(res->outputLength, sizeof(float));
            matrix[j] = row;
        }
        outputs[i] = matrix;
    }

    //Set offset to the next data after the input.
    fseek(fptr, 0, SEEK_SET);
    for(int i = 0; i <= res->inputCellNum + offset; i++){
        fgets(string,sizeof(string),fptr);
    }
    //Insert first test case
    for(int i = 0; i < res->outputCellNum;i++){
        fgets(string,sizeof(string),fptr);
        outputs[0][i][0] = strtod(strtok(string," "),&eptr);
        //printf("%.6f ", outputs[0][i][0]);
        for(int j = 1; j < res->outputLength; j++){
            outputs[0][i][j] = strtod(strtok(NULL," "),&eptr);
            //printf("%.6f ", outputs[0][i][j]);
        }
        //printf("\n");
    }
    //printf("\n");
    //Insert second to last test cases
    for(int i = 1;i < res->testCases ; i++){
        //Copy the 2nd the last data in the previous testcase.
        for(int j = 0; j < res->outputCellNum - 1 ; j++){
            for(int k = 0;k<res->outputLength;k++){
                outputs[i][j][k] = outputs[i-1][j+1][k];
                //printf("%.6f ", outputs[i][j][k]);
            }
            //printf("\n");
        }
        //Append the new test case at the end
        fgets(string,sizeof(string),fptr);
        outputs[i][res->outputCellNum - 1][0] = strtod(strtok(string," "),&eptr);
        //printf("%.6f ", outputs[i][res->outputCellNum - 1][0]);
        for(int j = 1; j < res->outputLength;j++){
            outputs[i][res->outputCellNum - 1][j] = strtod(strtok(NULL," "),&eptr); 
            //printf("%.6f ", outputs[i][res->outputCellNum - 1][j]);
        }
        //printf("\n\n");
    }

    res->input = inputs;
    res->output = outputs;


    fclose(fptr);
    return res;
}

ParamInfo* getParam(char* filepath){
    ParamInfo* param = (ParamInfo*)malloc(sizeof(ParamInfo));
    FILE* fptr = fopen(filepath,"r");
    if(!fptr) exit(-1);

    char string[1000];
    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->inputLength = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->hiddenLength = atoi(strtok(NULL," "));
    
    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->outputLength = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->nextLine = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->testCases = atoi(strtok(NULL," "));
    
    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->inputCellNum = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    param->outputCellNum = atoi(strtok(NULL," "));

    char* eptr;
    
    //Append Forget Gate Weight
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->forgetGateWeight = (float**)malloc(sizeof(float*) * param->hiddenLength);
    for(int i = 0;i<param->hiddenLength;i++){
        param->forgetGateWeight[i] = (float*)calloc(param->hiddenLength + param->inputLength, sizeof(float));
    }
    for(int i = 0;i<param->hiddenLength;i++){
        fgets(string,sizeof(string),fptr);
        param->forgetGateWeight[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<param->hiddenLength + param->inputLength;j++){
            param->forgetGateWeight[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }
    //Append Input Gate Weight
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->inputGateWeight = (float**)malloc(sizeof(float*) * param->hiddenLength);
    for(int i = 0;i<param->hiddenLength;i++){
        param->inputGateWeight[i] = (float*)calloc(param -> hiddenLength + param->inputLength, sizeof(float));
    }
    for(int i = 0;i<param->hiddenLength;i++){
        fgets(string,sizeof(string),fptr);
        param->inputGateWeight[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<param->hiddenLength + param->inputLength;j++){
            param->inputGateWeight[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }

    //Append Candidate Value Gate Weight
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->candidateValueGateWeight = (float**)malloc(sizeof(float*) * param->hiddenLength);
    for(int i = 0;i<param->hiddenLength;i++){
        param->candidateValueGateWeight[i] = (float*)calloc(param->hiddenLength + param->inputLength, sizeof(float));
    }
    for(int i = 0;i<param->hiddenLength;i++){
        fgets(string,sizeof(string),fptr);
        param->candidateValueGateWeight[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<param->hiddenLength + param->inputLength;j++){
            param->candidateValueGateWeight[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }
    

    //Append Output Gate Weight
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->outputGateWeight = (float**)malloc(sizeof(float*) * param->hiddenLength);
    for(int i = 0;i<param->hiddenLength;i++){
        param->outputGateWeight[i] = (float*)calloc(param->hiddenLength + param->inputLength, sizeof(float));
    }
    for(int i = 0;i<param->hiddenLength;i++){
        fgets(string,sizeof(string),fptr);
        param->outputGateWeight[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<param->hiddenLength + param->inputLength;j++){
            param->outputGateWeight[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }

    //Append Output Layer Weight
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->outputLayerWeight = (float**)malloc(sizeof(float*) * param->outputLength);
    for(int i = 0;i<param->outputLength;i++){
        param->outputLayerWeight[i] = (float*)calloc(param->hiddenLength, sizeof(float));
    }
    for(int i = 0;i<param->outputLength;i++){
        fgets(string,sizeof(string),fptr);
        param->outputLayerWeight[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<param->hiddenLength;j++){
            param->outputLayerWeight[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }

    //Append Forget Gate Bias
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->forgetGateBias = (float*)malloc(sizeof(float) * param->hiddenLength);
    param->forgetGateBias[0] = strtod(strtok(string," "),&eptr);
    for(int i = 1;i<param->hiddenLength;i++){
        param->forgetGateBias[i] = strtod(strtok(NULL," "),&eptr);
    }

    //Append Input Gate Bias
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->inputGateBias = (float*)malloc(sizeof(float) * param->hiddenLength);
    param->inputGateBias[0] = strtod(strtok(string," "),&eptr);
    for(int i = 1;i<param->hiddenLength;i++){
        param->inputGateBias[i] = strtod(strtok(NULL," "),&eptr);
    }

    //Append Candidate Value Gate Bias
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->candidateValueGateBias = (float*)malloc(sizeof(float) * param->hiddenLength);
    param->candidateValueGateBias[0] = strtod(strtok(string," "),&eptr);
    for(int i = 1;i<param->hiddenLength;i++){
        param->candidateValueGateBias[i] = strtod(strtok(NULL," "),&eptr);
    }

    //Append Output Gate Bias
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->outputGateBias = (float*)malloc(sizeof(float) * param->hiddenLength);
    param->outputGateBias[0] = strtod(strtok(string," "),&eptr);
    for(int i = 1;i<param->hiddenLength;i++){
        param->outputGateBias[i] = strtod(strtok(NULL," "),&eptr);
    }

    //Append Output Layer Bias
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    param->outputLayerBias = (float*)malloc(sizeof(float) * param->outputLength);
    param->outputLayerBias[0] = strtod(strtok(string," "),&eptr);
    for(int i = 1;i<param->outputLength;i++){
        param->outputLayerBias[i] = strtod(strtok(NULL," "),&eptr);
    }

    fclose(fptr);
    return param;
}

InputInfo* getInput(char* filepath){
    FILE* fptr = fopen(filepath,"r");
    if(!fptr){
        printf("NO FILE EXISTS\n");
        exit(-1);
    }
    InputInfo* input = (InputInfo*)malloc(sizeof(InputInfo));
    char string[1000];
    char* eptr;

    
    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    input->inputLength = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    input->outputLength = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    input->inputCellNum = atoi(strtok(NULL," "));

    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    input->outputCellNum = atoi(strtok(NULL," "));
    
    
    fgets(string,sizeof(string),fptr);
    fgets(string,sizeof(string),fptr);
    
    input->inputMatrix = (float**)malloc(sizeof(float*) * input->inputCellNum);
    for(int i = 0;i<input->inputCellNum;i++){
        input->inputMatrix[i] = (float*)malloc(sizeof(float) * input->inputLength);
    }
    
    for(int i = 0;i<input->inputCellNum;i++){
        fgets(string,sizeof(string),fptr);
        input->inputMatrix[i][0] = strtod(strtok(string," "),&eptr);
        for(int j = 1;j<input->inputLength;j++){
            input->inputMatrix[i][j] = strtod(strtok(NULL," "),&eptr);
        }
    }

    fclose(fptr);
    return input;
}

//Count number of data in input.txt
int countData(char* filepath){
    FILE* fptr = fopen(filepath, "r");
    if(!fptr){
        printf("NO FILE EXISTS\n");
        exit(-1);
    }
    char string[1000];
    char* eptr;
    int count = 0;
    fgets(string,sizeof(string),fptr);
    while(fgets(string,sizeof(string),fptr) != NULL){
        count += 1;
    }
    fclose(fptr);
    return count;
}

//Count input dimension in input.txt
int findInputDim(char* filepath){
     FILE* fptr = fopen(filepath, "r");
    if(!fptr){
        printf("NO FILE EXISTS\n");
        exit(-1);
    }
    char string[1000];
    char* eptr;
    int count = 1;
    fgets(string,sizeof(string),fptr);
    strtok(string," ");
    while(strtok(NULL, " ")) count++;
    fclose(fptr);
    return count;
}