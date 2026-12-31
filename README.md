# Autoregressive Long Short-Term Memory(LSTM) for Stock Price Prediction
Disclaimer: This project is built for RECREATIONAL and EDUCATIONAL purposes only and is NOT USED FOR PROVIDING FINANCIAL ADVICE!! (The model gets a negative R^2 on test data).

Deep learning models have always been a black box.  Mysterious as these state-of-the-art models look, I have been fascinated to uncover the first principles. Additionally, I wish to prepare for my upcoming Operating System course. Hence, what could be more interesting than building a neural network from scratch in C?



Why LSTM? It is because ANNs and standard RNNs have been implemented by many, and I craved to create something more difficult. Yet the Transformer architecture was too much for me to handle. Therefore, LSTM is the best that I can do. Moreover, because of the gates and cell states, LSTM is more robust in autoregressive tasks, which further inspired my investigation.

# Running
Please use Linux environment for running the program. If you are using Window, it is highly suggested to use Ubuntu on WSL to run Linux via Windows.

In your terminal type

```bash
git clone https://github.com/davidchan200605-dev/Autoregressive-Long-Short-Term-Memory-LSTM-for-Stock-Prediction
cd Autoregressive-Long-Short-Term-Memory-LSTM-for-Stock-Prediction
make
```

Then run the program
```bash
./lstm.exe train --data data/input.txt --seq-len 10 --pred-len 1 --outputDim 1 --hiddenDim 5 --lr 0.006 --epochs 270 --split 0.8
```
For training the model.

The terminal will display the error for each epoch and a whole list of parameters after the training is finished. You can tune your own hyperparameters or apply your own dataset.

If you want to use your own dataset, please make sure it is space-separated. Place the --outputDim target column(s) you want to predict on the **left**, followed by any extra input-only feature columns on the **right**. No separate answer-key file is needed since the command will help split the data in your data set automatically.

If you want to test your program, you can type
```bash
./lstm.exe eval --data data/input.txt --model data/param.txt
```

If you are unsure about the CLI command, just type 
```bash
./lstm.exe
```
The terminal will display a detailed list of information about the program

# Benchmarks
I have used HKEX 1299.HK as benchmark, acquired in Stooq.com. A comprehensive dashboard is created in AI-generated HTML.

You can check out the dashboard by checking out the html file at ./html/index.html

# My Struggles
- Forget cell state calculation in backpropagation through time
    - Problem: Cell State was not considered during my initial calculation for BPTT.
    - Solution: Resdesigning the whole architecture

- In-place deltaH overwrite 
    - Problem: Old and new deltaH vector values all tangled up together in each gradient passing
    - Solution: Using a separate temporary array to store the gradients first before assigning to deltaH vector.

- Using 2.5 * tanh as activation functions for the output layers.
    - Problem: Realizing the tanh will cause saturation and neuron decay.
    - Solution: Changed the activation functions for the output layer back to tanh.

- Data washing error
    - Problem: Using normalization then finding the rate of change between two days and somehow there is a 15000% increase between two normalized data, which caused gradient explosion.
    - Solution: Calculate daily increasing rate first, then perform normalization

- Troubling adding file input format
    - Problem: Initial input scheme is too complicated since it involve two separate files for testing and training.
    - Solution: Using a single file to store all the data and allow the system to do spliting. This case, only a single input file is needed. 

# Mathematics Model
This is where the daunting part is.

For forward propagation, there are a lot of resources discussing on this regard. Essentially, this involves the calculation of the gate values

<img src="img/forward.png">

The model follows the above terminologies. $Concat(\cdot)$ in here just means concatenating two vectors.

As for Backpropagation Through Time(BPTT), I cannot find any applicable documentation. Hence, I had to handwrite the partial derivatives on my own (and applied dynamic programming from my data structure course... somehow). Eventually, here are what I have got.

For hidden and cell states' gradients
<img src="img/backProp1.png">

For weights' and biases' gradients
<img src="img/backProp2.png">

Note that for the gradients of output layer's weights and biases, I have used the **sigmoid** function instead of the **tanh** one. Hence, there will be some slight deviation from the actual implementation.

The whole documentation can be accessed in doc/LSTM_Backpropagation.pdf.

P.S. I am just an undergraduate student with no research experience by the time of writing... This is all I have got. If anyone finds any calculation error, you can go to my portfolio page at https://davidchan200605-dev.github.io/myPortfolio/index.html.

# Additional Feature
I have asked Gemini to generate an HTML to document the result of my model using HKEX benchmark.

<img src="img/html.png">

It includes charts and statistics regarding on the results of my model and you can even try analyze your own output via "Day-by-Day Explorer & Paste Tool" function. You can access the file at ./html/index.html.

Enjoy and Have Fun!
Ilovecheese