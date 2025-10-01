# Neural Network & Activation Functions Demo

This Streamlit application demonstrates the implementation and comparison of various activation functions and their impact on neural network performance, specifically on the XOR classification problem.

## Features

### 🔄 Activation Functions
- Interactive visualization of 5 different activation functions
- Function properties comparison table
- Adjustable input ranges

### 🧮 Neural Network Demo  
- Single hidden layer neural network implementation
- XOR problem classification
- Real-time training with customizable parameters
- Decision boundary visualization
- Training loss monitoring

### 📊 Comparison Analysis
- Side-by-side performance comparison of all activation functions
- Training convergence analysis
- Decision boundary comparison grid

## Installation & Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**
   ```bash
   streamlit run neural_network_demo.py
   ```

3. **Open in Browser**
   The app will automatically open in your default browser at `http://localhost:8501`

## Usage

1. **Navigation**: Use the sidebar to switch between different sections
2. **Activation Functions**: Explore individual activation functions with interactive controls
3. **Neural Network Demo**: Train a network with your choice of activation function
4. **Comparison Analysis**: Compare all activation functions on the XOR problem
5. **About**: Learn about the technical details and insights

## Neural Network Architecture

- **Input Layer**: 2 neurons (for XOR inputs)
- **Hidden Layer**: 4 neurons with selectable activation function
- **Output Layer**: 1 neuron with sigmoid activation
- **Training**: Gradient descent with MSE loss

## Key Insights

- **Tanh** typically performs best on XOR due to zero-centered output
- **ReLU** can suffer from dead neurons but trains faster when working
- **Step Function** struggles with gradient-based learning
- **Sigmoid functions** may have vanishing gradient issues
- Activation function choice significantly impacts performance

## Files

- `neural_network_demo.py` - Main Streamlit application
- `requirements.txt` - Python dependencies
- `Jethro_122_Lab2.ipynb` - Original Jupyter notebook with implementations

## Author

**Jethro Jarvis Roy Jyrwa**  
Student ID: 2447122  
Course: MCA572 – Neural Networks and Deep Learning  
Lab Assignment: 2

---
*October 2025*