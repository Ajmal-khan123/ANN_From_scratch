# Artificial Neural Network (ANN) from Scratch in NumPy

A complete implementation of a 2-layer Artificial Neural Network built entirely from scratch using **NumPy**—without high-level deep learning frameworks like PyTorch or TensorFlow. This project demonstrates the core mathematics behind neural networks, including forward propagation, binary cross-entropy loss, backpropagation, and gradient descent, tested on the logical **AND** gate.

---

## 📋 Overview

This notebook walks through every building block required to train a simple feedforward neural network:
1. **Parameter Initialization:** Random weight initialization (`* 0.01`) with a fixed seed (`np.random.seed(42)`) and zero-initialized biases.
2. **Activation Functions:** ReLU for the hidden layer and Sigmoid for the output layer, along with the ReLU derivative for backpropagation.
3. **Forward Propagation:** Linear transformations (Z = W ⋅ X + b) followed by non-linear activations.
4. **Cost Computation:** Binary Cross-Entropy loss calculation across training examples.
5. **Backpropagation:** Gradient computation (`dW1`, `db1`, `dW2`, `db2`) using the chain rule.
6. **Parameter Updates:** Vanilla gradient descent optimization.
7. **Prediction & Evaluation:** Binary classification thresholding (`A2 > 0.5`) evaluated on a 2-input AND truth table.

---

## 🧠 Network Architecture

* **Input Layer:** 2 features (`input_size = 2`)
* **Hidden Layer:** 4 neurons with **ReLU** activation (`hidden_size = 4`)
* **Output Layer:** 1 neuron with **Sigmoid** activation (`output_size = 1`)
* **Loss Function:** Binary Cross-Entropy
* **Optimizer:** Batch Gradient Descent

---

## ⚙️ Requirements

* Python 3.x
* NumPy
* Jupyter Notebook / JupyterLab

Install dependencies via pip:
```bash
pip install numpy jupyter
```

---

## 🚀 Usage

1. Clone the repository or download `ANN_without_pytorch_and_TF_WI3Dje.ipynb`.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook ANN_without_pytorch_and_TF_WI3Dje.ipynb
   ```
3. Run all cells sequentially to train the network and view the cost reduction and final predictions.

---

## 📊 Sample Output

The model is trained on the **AND** logic gate dataset (`X = [[0, 0, 1, 1], [0, 1, 0, 1]]`, `Y = [[0, 0, 0, 1]]`) for **10,000 epochs** at a learning rate of **0.1**:

```text
Epoch 0: Cost = 0.693146369355556
Epoch 100: Cost = 0.5639151894233227
Epoch 500: Cost = 0.15797766677307692
...
Epoch 9900: Cost = 0.0006161145697864043
Predictions: [[0 0 0 1]]
```

---

## 📂 Project Structure

```text
├── ANN_without_pytorch_and_TF_WI3Dje.ipynb   # Main notebook with implementation and training loop
└── README.md                                 # Project documentation
```
