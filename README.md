# 🧠 Math Network
** docs will be updated in new V 1.0.1
A neural network for **approximating mathematical functions using PyTorch**.

Math Network takes a mathematical function, generates training data from it, and trains a Multi-Layer Perceptron (MLP) to learn the relationship between `x` and `f(x)`.

The project was built to explore how neural networks can learn mathematical functions from data, while keeping the implementation understandable and avoiding high-level black-box solutions.

> **V1 focuses on building a clean, configurable function-approximation pipeline using an MLP and Fourier-feature input encoding.**

---

## ✨ Features

* 📐 Generate datasets from mathematical functions
* 🧠 MLP-based function approximation
* 🔄 Configurable hidden-layer size
* ⚡ PyTorch training pipeline
* 📊 MSE / L1 loss support
* 🚀 SGD and other PyTorch optimizers
* 📈 R² evaluation
* 📉 Training-loss tracking
* 📊 Compare the original function with the neural-network approximation
* 🌊 Fourier-feature input encoding for functions with high-frequency patterns
* 💻 Command-line based workflow

---

## 🧩 How It Works

The basic pipeline is:

```text
Mathematical Function
        ↓
   Dataset Generation
        ↓
    Train / Test Split
        ↓
  Fourier Feature Mapping
        ↓
        MLP
        ↓
      Training
        ↓
     Prediction
        ↓
   Evaluation + Graph
```

For example, given:

```text
f(x) = x³
```

the project generates samples of the function and trains the neural network to approximate:

```text
x → x³
```

The trained network can then produce an approximation of the function for previously unseen inputs.

---

# 🧠 Model Architecture

The main model is a **Multi-Layer Perceptron (MLP)**.

A simplified version of the architecture is:

```text
Input
  ↓
Fourier Feature Encoding
  ↓
Linear Layer
  ↓
Tanh
  ↓
Linear Layer
  ↓
Tanh
  ↓
Output Layer
```

The hidden layers use the `Tanh` activation function.

For the current configuration, the network contains two hidden layers followed by an output layer.

---

# 🌊 Fourier Features

One of the most important parts of Math Network is the use of **Fourier features**.

A normal MLP receives only:

```text
x
```

However, directly learning rapidly oscillating functions can be difficult for an MLP.

Math Network transforms the input into additional features such as:

```text
x
sin(πx)
cos(πx)
sin(2πx)
cos(2πx)
...
sin(kπx)
cos(kπx)
```

For `num_frequencies = 10`, the network receives:

```text
1 + 2 × 10 = 21 features
```

instead of only one input feature.

Conceptually:

```text
             x
             │
             ▼
     Fourier Features
             │
    ┌────────┼────────┐
    ↓        ↓        ↓
   sin      cos       x
    │        │        │
    └────────┼────────┘
             ↓
            MLP
             ↓
          f(x)̂
```


---

# 📊 Evaluation

The model can be evaluated using metrics such as:

Lower MSE means the predictions are closer to the target values.

### R² Score

R² measures how well the model explains the variation in the target values.

A value close to:

```text
R² = 1
```

indicates a very strong fit.

---

# 📈 Visualization

Math Network compares the original mathematical function with the neural-network approximation.

Example:

```text
True Function
      vs
Neural Network Prediction
```

This makes it possible to visually inspect whether the network actually learned the function instead of relying only on numerical metrics.

---



# 🚀 Usage

Clone the repository:

```bash
git clone https://github.com/sahandkhodayi/Math-Network.git
cd Math-Network
```

Install the required dependencies:

```bash
pip install torch numpy matplotlib scikit-learn
```

Run the main program:

```bash
python main.py
```
---

# 🧪 Example

For a simple function such as:

```text
sinx(x)/x
```

the model receives training samples generated from the function.

The training process then attempts to minimize the difference between:

```text
True f(x)
```

and

```text
Neural Network prediction
```

After training, the result can be visualized as:

```text
True Function
      ────────────────

Neural Network
      ────────────────
```

The closer the two curves are, the better the approximation.

---



# 🛠️ Technologies

* **Python**
* **PyTorch**
* **NumPy**
* **Matplotlib**
* **Scikit-learn**

---

# 📌 Version

**Math Network V1.0**

V1 provides the core function-approximation pipeline.

Future versions will focus on automatic model selection, more configurable architectures, additional optimization methods, and improved experimentation.

---

## 📜 License

This project is usfull for those who seek to learn about NN , MLP's , pytorch
special thanks for MIT Deep Learning 6.S191 to making this project possible 
