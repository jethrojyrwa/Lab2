import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import pandas as pd

# Set page config
st.set_page_config(
    page_title="🧠 Neural Network & Activation Functions Demo",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 2rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #ff7f0e;
        padding-bottom: 0.5rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .accuracy-metric {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2ca02c;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🧠 Neural Networks & Activation Functions Demo</h1>', unsafe_allow_html=True)
st.markdown("**MCA572 – Neural Networks and Deep Learning | Lab 2**")
st.markdown("*Created by: Jethro Jarvis Roy Jyrwa (2447122)*")

# Sidebar for navigation
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Choose a section:",
    ["🔄 Activation Functions", "🧮 Neural Network Demo", "📊 Comparison Analysis", "ℹ️ About"]
)

# Activation Functions Implementation
def step_function(x):
    return np.where(x >= 0, 1, 0)

def binary_sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

def bipolar_sigmoid(x):
    return (2 / (1 + np.exp(-np.clip(x, -500, 500)))) - 1

def tanh_function(x):
    return np.tanh(x)

def relu_function(x):
    return np.maximum(0, x)

# Dictionary of activation functions
activations = {
    "Step": step_function,
    "Binary Sigmoid": binary_sigmoid,
    "Bipolar Sigmoid": bipolar_sigmoid,
    "Tanh": tanh_function,
    "ReLU": relu_function
}

# Neural Network Implementation
def simple_nn(X, y, activation, epochs=5000, lr=0.1, return_weights=False, return_history=False):
    np.random.seed(42)
    input_size = X.shape[1]
    hidden_size = 4
    output_size = 1

    W1 = np.random.randn(input_size, hidden_size) * 0.5
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, output_size) * 0.5
    b2 = np.zeros((1, output_size))
    
    loss_history = []

    for epoch in range(epochs):
        # Forward pass
        Z1 = np.dot(X, W1) + b1
        A1 = activation(Z1)
        Z2 = np.dot(A1, W2) + b2
        A2 = binary_sigmoid(Z2)

        # Calculate loss
        loss = np.mean((y - A2) ** 2)
        if return_history:
            loss_history.append(loss)

        # Backward pass (simplified)
        error = y - A2
        W2 += lr * np.dot(A1.T, error)
        b2 += lr * np.sum(error, axis=0, keepdims=True)
        W1 += lr * np.dot(X.T, np.dot(error, W2.T))
        b1 += lr * np.sum(np.dot(error, W2.T), axis=0, keepdims=True)

    # Final predictions
    Z1 = np.dot(X, W1) + b1
    A1 = activation(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = binary_sigmoid(Z2)
    
    predictions = (A2 > 0.5).astype(int)
    accuracy = np.mean(predictions == y)
    
    if return_weights and return_history:
        return accuracy, predictions, W1, b1, W2, b2, loss_history
    elif return_weights:
        return accuracy, predictions, W1, b1, W2, b2
    elif return_history:
        return accuracy, predictions, loss_history
    else:
        return accuracy, predictions

# Section 1: Activation Functions
if section == "🔄 Activation Functions":
    st.markdown('<h2 class="section-header">Activation Functions Visualization</h2>', unsafe_allow_html=True)
    
    # Interactive parameters
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### Controls")
        x_range = st.slider("Input Range", -20, 20, (-10, 10))
        selected_functions = st.multiselect(
            "Select Activation Functions",
            list(activations.keys()),
            default=["Binary Sigmoid", "Tanh", "ReLU"]
        )
    
    with col2:
        if selected_functions:
            # Generate input values (same as notebook)
            x = np.linspace(-10, 10, 1000)
            
            # Display plots for each selected function
            for func_name in selected_functions:
                func = activations[func_name]
                
                if func_name == "Step":
                    # Step Function - exact style from notebook
                    y = func(x)
                    fig, ax = plt.subplots(figsize=(6,4))
                    ax.plot(x, y, label="Step Function", color="blue")
                    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
                    ax.axhline(1, color='black', linewidth=0.5, linestyle='--')
                    ax.axvline(0, color='red', linewidth=0.8, linestyle='--', label="Threshold at 0")
                    ax.set_title("Step Activation Function")
                    ax.set_xlabel("Input (x)")
                    ax.set_ylabel("Output f(x)")
                    ax.legend()
                    ax.grid(True)
                    st.pyplot(fig)
                
                elif func_name == "Binary Sigmoid":
                    # Binary Sigmoid - exact style from notebook
                    y_binary = func(x)
                    fig, ax = plt.subplots(figsize=(6,4))
                    ax.plot(x, y_binary, color="blue", label="Binary Sigmoid")
                    ax.set_title("Binary Sigmoid Function")
                    ax.set_xlabel("Input (x)")
                    ax.set_ylabel("f(x)")
                    ax.grid(True)
                    ax.legend()
                    st.pyplot(fig)
                
                elif func_name == "Bipolar Sigmoid":
                    # Bipolar Sigmoid - exact style from notebook
                    y_bipolar = func(x)
                    fig, ax = plt.subplots(figsize=(6,4))
                    ax.plot(x, y_bipolar, color="green", label="Bipolar Sigmoid")
                    ax.set_title("Bipolar Sigmoid Function")
                    ax.set_xlabel("Input (x)")
                    ax.set_ylabel("f(x)")
                    ax.grid(True)
                    ax.legend()
                    st.pyplot(fig)
                
                elif func_name == "Tanh":
                    # Tanh Function - exact style from notebook
                    y = func(x)
                    fig, ax = plt.subplots(figsize=(6,4))
                    ax.plot(x, y, color="purple", label="Tanh Function")
                    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
                    ax.axhline(1, color='black', linewidth=0.5, linestyle='--')
                    ax.axhline(-1, color='black', linewidth=0.5, linestyle='--')
                    ax.set_title("Tanh Activation Function")
                    ax.set_xlabel("Input (x)")
                    ax.set_ylabel("f(x)")
                    ax.legend()
                    ax.grid(True)
                    st.pyplot(fig)
                
                elif func_name == "ReLU":
                    # ReLU Function - exact style from notebook
                    y = func(x)
                    fig, ax = plt.subplots(figsize=(6,4))
                    ax.plot(x, y, color="orange", label="ReLU Function")
                    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
                    ax.axvline(0, color='red', linewidth=0.8, linestyle='--', label="Threshold at 0")
                    ax.set_title("ReLU Activation Function")
                    ax.set_xlabel("Input (x)")
                    ax.set_ylabel("f(x)")
                    ax.legend()
                    ax.grid(True)
                    st.pyplot(fig)
            
            # Show combined Binary and Bipolar Sigmoid if both are selected
            if "Binary Sigmoid" in selected_functions and "Bipolar Sigmoid" in selected_functions:
                st.markdown("### Combined Sigmoid Functions (as in notebook)")
                y_binary = binary_sigmoid(x)
                y_bipolar = bipolar_sigmoid(x)
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
                
                # Binary Sigmoid
                ax1.plot(x, y_binary, color="blue", label="Binary Sigmoid")
                ax1.set_title("Binary Sigmoid Function")
                ax1.set_xlabel("Input (x)")
                ax1.set_ylabel("f(x)")
                ax1.grid(True)
                ax1.legend()
                
                # Bipolar Sigmoid
                ax2.plot(x, y_bipolar, color="green", label="Bipolar Sigmoid")
                ax2.set_title("Bipolar Sigmoid Function")
                ax2.set_xlabel("Input (x)")
                ax2.set_ylabel("f(x)")
                ax2.grid(True)
                ax2.legend()
                
                st.pyplot(fig)
            
            # Function properties table
            st.markdown("### Function Properties")
            properties_data = []
            for func_name in selected_functions:
                func = activations[func_name]
                test_x = np.array([-5, 0, 5])
                test_y = func(test_x)
                
                properties_data.append({
                    "Function": func_name,
                    "Range": f"[{test_y.min():.2f}, {test_y.max():.2f}]",
                    "f(-5)": f"{test_y[0]:.3f}",
                    "f(0)": f"{test_y[1]:.3f}",
                    "f(5)": f"{test_y[2]:.3f}",
                    "Continuous": "Yes" if func_name != "Step" else "No",
                    "Differentiable": "Yes" if func_name not in ["Step", "ReLU"] else "No"
                })
            
            df_properties = pd.DataFrame(properties_data)
            st.dataframe(df_properties, use_container_width=True)

# Section 2: Neural Network Demo
elif section == "🧮 Neural Network Demo":
    st.markdown('<h2 class="section-header">Neural Network Training Demo</h2>', unsafe_allow_html=True)
    
    # XOR Dataset
    X = np.array([[0,0], [0,1], [1,0], [1,1]])
    y = np.array([[0], [1], [1], [0]])
    
    st.markdown("### XOR Problem")
    st.markdown('<div class="info-box">The XOR (exclusive OR) problem is a classic benchmark for neural networks. It cannot be solved by a single perceptron but requires at least one hidden layer.</div>', unsafe_allow_html=True)
    
    # Display XOR truth table
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("**XOR Truth Table:**")
        xor_df = pd.DataFrame({
            'Input 1': [0, 0, 1, 1],
            'Input 2': [0, 1, 0, 1],
            'Output': [0, 1, 1, 0]
        })
        st.dataframe(xor_df, use_container_width=True)
    
    with col2:
        # Training controls
        st.markdown("**Training Parameters:**")
        activation_choice = st.selectbox(
            "Choose Activation Function",
            list(activations.keys()),
            index=3  # Default to Tanh
        )
        
        epochs = st.slider("Training Epochs", 1000, 10000, 5000, 500)
        learning_rate = st.slider("Learning Rate", 0.01, 1.0, 0.1, 0.01)
        
        train_button = st.button("Train Network", type="primary")
    
    if train_button:
        # Train the network
        with st.spinner(f"Training neural network with {activation_choice} activation..."):
            activation_func = activations[activation_choice]
            accuracy, predictions, W1, b1, W2, b2, loss_history = simple_nn(
                X, y, activation_func, epochs=epochs, lr=learning_rate, 
                return_weights=True, return_history=True
            )
        
        # Display results
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f'<div class="accuracy-metric">Accuracy: {accuracy*100:.1f}%</div>', unsafe_allow_html=True)
            
            # Results table
            results_df = pd.DataFrame({
                'Input 1': X[:, 0],
                'Input 2': X[:, 1],
                'Expected': y.ravel(),
                'Predicted': predictions.ravel(),
                'Correct': (predictions.ravel() == y.ravel()).astype(str)
            })
            st.dataframe(results_df, use_container_width=True)
        
        with col2:
            # Training loss plot
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(loss_history)
            ax.set_title(f"Training Loss - {activation_choice}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Mean Squared Error")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        # Decision boundary visualization
        st.markdown("### Decision Boundary Visualization")
        st.markdown("*Neural Network Decision Boundary (notebook style)*")
        
        # Create decision boundary plot - exact same style as notebook
        xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
        grid = np.c_[xx.ravel(), yy.ravel()]
        
        Z1 = np.dot(grid, W1) + b1
        A1 = activation_func(Z1)
        Z2 = np.dot(A1, W2) + b2
        A2 = binary_sigmoid(Z2)
        preds = (A2 > 0.5).astype(int).reshape(xx.shape)
        
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # Plot exactly like in notebook
        ax.contourf(xx, yy, preds, alpha=0.3, cmap=plt.cm.RdYlBu)
        ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), s=100, edgecolor='k', cmap=plt.cm.RdYlBu)
        ax.set_title(f"{activation_choice} (Accuracy: {accuracy*100:.2f}%)")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        
        st.pyplot(fig)

# Section 3: Comparison Analysis
elif section == "📊 Comparison Analysis":
    st.markdown('<h2 class="section-header">Activation Functions Comparison</h2>', unsafe_allow_html=True)
    
    # XOR Dataset
    X = np.array([[0,0], [0,1], [1,0], [1,1]])
    y = np.array([[0], [1], [1], [0]])
    
    st.markdown("### Performance Comparison on XOR Problem")
    
    # Run comparison
    if st.button("Run Comparison Analysis", type="primary"):
        with st.spinner("Training networks with different activation functions..."):
            results = {}
            
            # Train with each activation function
            for name, func in activations.items():
                try:
                    accuracy, predictions, loss_history = simple_nn(
                        X, y, func, epochs=5000, lr=0.1, return_history=True
                    )
                    results[name] = {
                        'accuracy': accuracy,
                        'predictions': predictions,
                        'final_loss': loss_history[-1],
                        'loss_history': loss_history
                    }
                except:
                    # Handle potential numerical issues
                    results[name] = {
                        'accuracy': 0.0,
                        'predictions': np.zeros_like(y),
                        'final_loss': float('inf'),
                        'loss_history': [float('inf')] * 5000
                    }
        
        # Results table
        comparison_data = []
        for name, result in results.items():
            comparison_data.append({
                'Activation Function': name,
                'Accuracy (%)': f"{result['accuracy']*100:.1f}",
                'Final Loss': f"{result['final_loss']:.4f}",
                'Converged': "Yes" if result['accuracy'] > 0.9 else "No"
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True)
        
        # Visualization of results
        col1, col2 = st.columns(2)
        
        with col1:
            # Accuracy comparison
            fig, ax = plt.subplots(figsize=(10, 6))
            accuracies = [results[name]['accuracy']*100 for name in activations.keys()]
            bars = ax.bar(activations.keys(), accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'])
            ax.set_title("Accuracy Comparison", fontweight='bold')
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 105)
            
            # Add value labels on bars
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                ax.annotate(f'{acc:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
            
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            # Loss comparison
            fig, ax = plt.subplots(figsize=(10, 6))
            for name, result in results.items():
                if result['final_loss'] != float('inf'):
                    ax.plot(result['loss_history'][::50], label=name, linewidth=2)  # Plot every 50th point for clarity
            
            ax.set_title("Training Loss Comparison", fontweight='bold')
            ax.set_xlabel("Epoch (every 50th)")
            ax.set_ylabel("Mean Squared Error")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
            st.pyplot(fig)
        
        # Decision boundaries comparison
        st.markdown("### Decision Boundaries Comparison")
        st.markdown("*Neural Network Performance on XOR Problem (matching notebook style)*")
        
        # Create the same 1x5 subplot layout as in notebook
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        
        for i, (name, func) in enumerate(activations.items()):
            ax = axes[i]
            
            # Get trained weights
            try:
                _, _, W1, b1, W2, b2 = simple_nn(X, y, func, return_weights=True)
                
                # Create decision boundary - same grid as notebook
                xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
                grid = np.c_[xx.ravel(), yy.ravel()]
                Z1 = np.dot(grid, W1) + b1
                A1 = func(Z1)
                Z2 = np.dot(A1, W2) + b2
                A2 = binary_sigmoid(Z2)
                preds = (A2 > 0.5).astype(int).reshape(xx.shape)
                
                # Plot - exact style from notebook
                ax.contourf(xx, yy, preds, alpha=0.3, cmap=plt.cm.RdYlBu)
                ax.scatter(X[:,0], X[:,1], c=y.ravel(), s=100, edgecolor='k', cmap=plt.cm.RdYlBu)
                ax.set_title(name)
                ax.set_xlabel("X1")
                ax.set_ylabel("X2")
            
            except:
                ax.text(0.5, 0.5, "Training\nFailed", ha='center', va='center', 
                       transform=ax.transAxes, fontsize=12)
                ax.set_title(f"{name}\nFailed")
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Display accuracy results in notebook style
        st.markdown("### Training Results")
        for name, result in results.items():
            acc = result['accuracy']
            pred = result['predictions']
            st.write(f"**{name} Activation** → Accuracy: {acc*100:.2f}%, Predictions: {pred.ravel()}")

# Section 4: About
elif section == "ℹ️ About":
    st.markdown('<h2 class="section-header">About This Demo</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Objective
    This interactive demonstration explores and compares different activation functions used in artificial neural networks 
    and their impact on neural network performance.
    
    ### 📋 Features
    
    #### 🔄 Activation Functions
    - **Step Function**: Binary threshold function (0 or 1)
    - **Binary Sigmoid**: Smooth S-shaped curve (0 to 1)
    - **Bipolar Sigmoid**: S-shaped curve (-1 to 1)  
    - **Tanh**: Hyperbolic tangent (-1 to 1)
    - **ReLU**: Rectified Linear Unit (0 to ∞)
    
    #### 🧮 Neural Network Demo
    - Single hidden layer neural network
    - XOR problem classification
    - Interactive parameter tuning
    - Real-time training visualization
    - Decision boundary plotting
    
    #### 📊 Comparison Analysis
    - Side-by-side performance comparison
    - Training loss visualization
    - Convergence analysis
    """)
    
    st.markdown("### 🔬 Technical Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Network Architecture:**
        - Input Layer: 2 neurons (XOR inputs)
        - Hidden Layer: 4 neurons
        - Output Layer: 1 neuron (XOR output)
        - Output Activation: Sigmoid (for all cases)
        """)
    
    with col2:
        st.markdown("""
        **Training Parameters:**
        - Loss Function: Mean Squared Error
        - Optimizer: Simple gradient descent
        - Default Learning Rate: 0.1
        - Default Epochs: 5000
        """)
    
    st.markdown("### 📚 Key Insights")
    
    st.markdown("""
    1. **Tanh Activation** typically performs best on the XOR problem due to its zero-centered output and symmetric range
    2. **ReLU** can suffer from dead neurons but trains faster when it works
    3. **Step Function** struggles with gradient-based learning due to zero gradients
    4. **Sigmoid Functions** can suffer from vanishing gradients but provide smooth outputs
    5. The choice of activation function significantly impacts network performance and convergence
    """)
    
    st.markdown("### 👨‍💻 Author")
    st.info("**Jethro Jarvis Roy Jyrwa** | 2447122 | 5 MCA A | MCA572 – Neural Networks and Deep Learning")
    
    st.markdown("### 🛠️ Built With")
    st.markdown("- **Streamlit** - Web app framework")
    st.markdown("- **NumPy** - Numerical computations") 
    st.markdown("- **Matplotlib** - Data visualization")
    st.markdown("- **Pandas** - Data manipulation")

# Footer
st.markdown("---")
st.markdown("**MCA572 – Neural Networks and Deep Learning | Lab 2 | October 2025**")