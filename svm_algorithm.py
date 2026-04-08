#!/usr/bin/env python3
"""
Support Vector Machine (SVM) Algorithm Implementation
A complete implementation of SVM from scratch with examples and visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

class SVM:
    """
    Support Vector Machine implementation from scratch
    Supports linear and RBF kernels
    """
    
    def __init__(self, kernel='linear', C=1.0, gamma='scale', max_iter=1000, tol=1e-3):
        """
        Initialize SVM parameters
        
        Parameters:
        - kernel: 'linear' or 'rbf'
        - C: Regularization parameter
        - gamma: Kernel coefficient for 'rbf'
        - max_iter: Maximum iterations for SMO algorithm
        - tol: Tolerance for stopping criterion
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.max_iter = max_iter
        self.tol = tol
        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.alphas_ = None
        self.b_ = 0
        self.X_train_ = None
        self.y_train_ = None
    
    def kernel_function(self, x1, x2):
        """Compute kernel function between two vectors"""
        if self.kernel == 'linear':
            return np.dot(x1, x2)
        elif self.kernel == 'rbf':
            if self.gamma == 'scale':
                gamma = 1.0 / (x1.shape[0] * np.var(x1))
            else:
                gamma = self.gamma
            return np.exp(-gamma * np.linalg.norm(x1 - x2)**2)
    
    def fit(self, X, y):
        """
        Train the SVM using Sequential Minimal Optimization (SMO) algorithm
        """
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        # Store training data
        self.X_train_ = X
        self.y_train_ = y
        
        # Initialize parameters
        n_samples, n_features = X.shape
        self.alphas_ = np.zeros(n_samples)
        self.b_ = 0
        
        # SMO algorithm
        for iteration in range(self.max_iter):
            num_changed_alphas = 0
            
            for i in range(n_samples):
                # Calculate prediction and error
                f_i = self.decision_function_single(X[i])
                E_i = f_i - y[i]
                
                # Check KKT conditions
                if (y[i] * E_i < -self.tol and self.alphas_[i] < self.C) or \
                   (y[i] * E_i > self.tol and self.alphas_[i] > 0):
                    
                    # Select second alpha randomly
                    j = np.random.randint(0, n_samples)
                    while j == i:
                        j = np.random.randint(0, n_samples)
                    
                    # Calculate prediction and error for j
                    f_j = self.decision_function_single(X[j])
                    E_j = f_j - y[j]
                    
                    # Save old alphas
                    alpha_i_old = self.alphas_[i]
                    alpha_j_old = self.alphas_[j]
                    
                    # Compute bounds for alpha_j
                    if y[i] != y[j]:
                        L = max(0, self.alphas_[j] - self.alphas_[i])
                        H = min(self.C, self.C + self.alphas_[j] - self.alphas_[i])
                    else:
                        L = max(0, self.alphas_[i] + self.alphas_[j] - self.C)
                        H = min(self.C, self.alphas_[i] + self.alphas_[j])
                    
                    if L == H:
                        continue
                    
                    # Compute eta
                    k_ii = self.kernel_function(X[i], X[i])
                    k_jj = self.kernel_function(X[j], X[j])
                    k_ij = self.kernel_function(X[i], X[j])
                    eta = 2 * k_ij - k_ii - k_jj
                    
                    if eta >= 0:
                        continue
                    
                    # Compute new alpha_j
                    self.alphas_[j] -= (y[j] * (E_i - E_j)) / eta
                    
                    # Clip alpha_j
                    if self.alphas_[j] > H:
                        self.alphas_[j] = H
                    elif self.alphas_[j] < L:
                        self.alphas_[j] = L
                    
                    if abs(self.alphas_[j] - alpha_j_old) < 1e-5:
                        continue
                    
                    # Compute new alpha_i
                    self.alphas_[i] += y[i] * y[j] * (alpha_j_old - self.alphas_[j])
                    
                    # Compute b
                    b1 = self.b_ - E_i - y[i] * (self.alphas_[i] - alpha_i_old) * k_ii - \
                         y[j] * (self.alphas_[j] - alpha_j_old) * k_ij
                    b2 = self.b_ - E_j - y[i] * (self.alphas_[i] - alpha_i_old) * k_ij - \
                         y[j] * (self.alphas_[j] - alpha_j_old) * k_jj
                    
                    if 0 < self.alphas_[i] < self.C:
                        self.b_ = b1
                    elif 0 < self.alphas_[j] < self.C:
                        self.b_ = b2
                    else:
                        self.b_ = (b1 + b2) / 2
                    
                    num_changed_alphas += 1
            
            if num_changed_alphas == 0:
                break
        
        # Identify support vectors
        support_vector_indices = self.alphas_ > 1e-5
        self.support_vectors_ = X[support_vector_indices]
        self.support_vector_labels_ = y[support_vector_indices]
        self.alphas_ = self.alphas_[support_vector_indices]
        
        return self
    
    def decision_function_single(self, x):
        """Compute decision function for a single sample"""
        if self.support_vectors_ is None:
            return 0
        
        decision = 0
        for i in range(len(self.alphas_)):
            decision += self.alphas_[i] * self.support_vector_labels_[i] * \
                       self.kernel_function(self.support_vectors_[i], x)
        return decision + self.b_
    
    def decision_function(self, X):
        """Compute decision function for multiple samples"""
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        decisions = []
        for x in X:
            decisions.append(self.decision_function_single(x))
        return np.array(decisions)
    
    def predict(self, X):
        """Make predictions"""
        return np.sign(self.decision_function(X))
    
    def score(self, X, y):
        """Compute accuracy"""
        predictions = self.predict(X)
        return accuracy_score(y, predictions)

def create_datasets():
    """Create sample datasets for demonstration"""
    
    # Linearly separable data
    X_linear, y_linear = make_blobs(n_samples=100, centers=2, 
                                   random_state=42, cluster_std=1.2)
    
    # Non-linear data (circles)
    X_circles, y_circles = make_circles(n_samples=200, noise=0.1, 
                                       factor=0.5, random_state=42)
    
    # Moon-shaped data
    X_moons, y_moons = make_moons(n_samples=200, noise=0.1, random_state=42)
    
    return (X_linear, y_linear), (X_circles, y_circles), (X_moons, y_moons)

def plot_decision_boundary(svm_model, X, y, title, ax):
    """Plot decision boundary and support vectors"""
    h = 0.02
    
    # Create a mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Make predictions on the mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = svm_model.decision_function(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])
    ax.contourf(xx, yy, Z, levels=50, alpha=0.3, cmap='RdYlBu')
    
    # Plot data points
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
    
    # Highlight support vectors
    if hasattr(svm_model, 'support_vectors_') and svm_model.support_vectors_ is not None:
        ax.scatter(svm_model.support_vectors_[:, 0], 
                  svm_model.support_vectors_[:, 1], 
                  s=100, facecolors='none', edgecolors='red', linewidth=2, 
                  label='Support Vectors')
    
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.legend()
    ax.grid(True, alpha=0.3)

def demonstrate_svm():
    """Demonstrate SVM on different datasets"""
    print("SUPPORT VECTOR MACHINE (SVM) ALGORITHM DEMONSTRATION")
    print("=" * 60)
    
    # Create datasets
    (X_linear, y_linear), (X_circles, y_circles), (X_moons, y_moons) = create_datasets()
    
    # Prepare datasets for training
    datasets = [
        ("Linearly Separable Data", X_linear, y_linear, 'linear'),
        ("Circular Data", X_circles, y_circles, 'rbf'),
        ("Moon-shaped Data", X_moons, y_moons, 'rbf')
    ]
    
    # Create subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (title, X, y, kernel) in enumerate(datasets):
        print(f"\nTraining SVM on {title}...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train SVM
        svm = SVM(kernel=kernel, C=1.0, max_iter=1000)
        svm.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = svm.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Number of support vectors: {len(svm.support_vectors_)}")
        
        # Plot results
        plot_decision_boundary(svm, X_train_scaled, y_train, f"{title} (Accuracy: {accuracy:.3f})", axes[i])
    
    plt.tight_layout()
    plt.savefig('svm_demonstration.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 60)
    print("SVM DEMONSTRATION COMPLETE!")
    print("Decision boundaries and support vectors have been visualized.")
    print("Support vectors are highlighted in red on the plots.")

def svm_vs_sklearn():
    """Compare our SVM implementation with sklearn's SVM"""
    print("\n" + "=" * 60)
    print("COMPARING OUR SVM WITH SKLEARN'S SVM")
    print("=" * 60)
    
    # Create a simple dataset
    X, y = make_blobs(n_samples=50, centers=2, random_state=42, cluster_std=1.0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Our SVM
    our_svm = SVM(kernel='linear', C=1.0, max_iter=1000)
    our_svm.fit(X_train_scaled, y_train)
    our_predictions = our_svm.predict(X_test_scaled)
    our_accuracy = accuracy_score(y_test, our_predictions)
    
    # Sklearn SVM
    from sklearn.svm import SVC
    sklearn_svm = SVC(kernel='linear', C=1.0, random_state=42)
    sklearn_svm.fit(X_train_scaled, y_train)
    sklearn_predictions = sklearn_svm.predict(X_test_scaled)
    sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)
    
    print(f"Our SVM Accuracy:     {our_accuracy:.4f}")
    print(f"Sklearn SVM Accuracy: {sklearn_accuracy:.4f}")
    print(f"Difference:           {abs(our_accuracy - sklearn_accuracy):.6f}")
    
    # Compare support vectors
    print(f"\nOur SVM Support Vectors:     {len(our_svm.support_vectors_)}")
    print(f"Sklearn SVM Support Vectors: {len(sklearn_svm.support_vectors_)}")

def main():
    """Main function to run SVM demonstrations"""
    
    # Demonstrate SVM on different datasets
    demonstrate_svm()
    
    # Compare with sklearn
    svm_vs_sklearn()
    
    print("\n" + "=" * 60)
    print("SVM ALGORITHM IMPLEMENTATION COMPLETE!")
    print("\nKey Features Implemented:")
    print("✓ Sequential Minimal Optimization (SMO) algorithm")
    print("✓ Linear and RBF kernels")
    print("✓ Support vector identification")
    print("✓ Decision boundary visualization")
    print("✓ Comparison with sklearn implementation")
    print("\nTo run this script:")
    print("python svm_algorithm.py")

if __name__ == "__main__":
    main()