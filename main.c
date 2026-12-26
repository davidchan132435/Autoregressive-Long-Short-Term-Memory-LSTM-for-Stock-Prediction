#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "train.h"
#include "mathUtil.h"
#include "fileUtil.h"
#include "train.h"
#include "validate.h"

void printError(){
    printf("[SYNTAX ERROR]: Please follow the following syntax.\n\n");
    printf("./lstm.exe train --data [string] --seq-len [int] --pred-len [int] --outputDim [int] --hiddenDim [int] --lr [float] --epochs [int] --split [float]\n");
    printf("./lstm.exe eval --data [string] --model data/param.txt\n\n");
    printf("-=-=-=-=-=-=-=-=\n\n");
    printf("--data[string]: Filepath for training/testing dataset\n");
    printf("--seq-len[int]: Number of input cells of a model\n");
    printf("--pred-len[int]: Number of output cells of a model\n");
    printf("--outputDim[int]: Output layer dimension\n");
    printf("--hiddenDim[int]: Hidden layer dimension\n");
    printf("--lr[float]: Learning rate\n");
    printf("--epochs[int]: Training iterations\n");
    printf("--split[float]: Data partition between training and testing\n");
    printf("--model[string]: Filepath to access the parameters after training\n\n");
}

int main(int argc, char* argv[]){
    int mode, inputCellNum, outputCellNum, outputDim, hiddenDim, epoch;
    float learningRate, split;
    char* source, *paramSource;

    //Check mode
    if(argc < 2 || strcmp(argv[1], "train") != 0 && strcmp(argv[1], "eval") != 0 ){
        printError();
        return -1;
    }
    if(strcmp(argv[1], "train")==0) mode = 0;
    if(strcmp(argv[1], "eval")==0) mode = 1;

    //Check remaining arguments
    if(mode == 0 && (argc != 18 || strcmp(argv[2],"--data") || strcmp(argv[4], "--seq-len") || strcmp(argv[6], "--pred-len") || strcmp(argv[8], "--outputDim") || strcmp(argv[10], "--hiddenDim") || strcmp(argv[12], "--lr") || strcmp(argv[14], "--epochs") || strcmp(argv[16], "--split"))){
        printError();
        return -1;
    }
    
    if(mode == 1 && (argc != 6 || strcmp(argv[2],"--data") || strcmp(argv[4], "--model"))){
        printError();
        return -1;
    }

    //Check whether the file can be opened
    FILE* fptr = fopen(argv[3], "r");
    if(!fptr){
        printf("DATA FILE CANNOT BE OPENED! CHECK YOUR FILE PATH AFTER \"--data\"! \n");
        return -1;
    }
    fclose(fptr);
    
    if(mode == 1){
        FILE* fptr2 = fopen(argv[5], "r");
        if(!fptr2){
            printf("PARAM FILE CANNOT BE OPENED! CHECK YOUR FILE PATH AFTER \"--model\"! \n");
            return -1;
        }
        fclose(fptr2);
    }

    //Set up arguments
    char* eptr;
    if(mode==0){
        source = argv[3];
        inputCellNum = atoi(argv[5]);
        outputCellNum = atoi(argv[7]);
        outputDim = atoi(argv[9]);
        hiddenDim = atoi(argv[11]);
        epoch = atoi(argv[15]);
        learningRate = strtod(argv[13], &eptr);
        split = strtod(argv[17], &eptr);

        //Split data
        int numberOfData = countData(source);
        int trainingData = numberOfData * split;
        int testData = numberOfData - trainingData;
        int inputDim = findInputDim(source);

        // getTestCases(source, 0, 10, inputDim, hiddenDim, outputDim, inputCellNum, outputCellNum);
        train(source, trainingData, testData, inputCellNum, outputCellNum, inputDim, hiddenDim, outputDim, epoch, learningRate);
        // printf("%d %d %d %d\n", countData(source), trainingData, testData, inputDim);
    }
    if(mode==1){
        source = argv[3];
        paramSource = argv[5];
        // printf("TEST\n");
        test(source, paramSource);
    }

    // test();
    return 0;
}