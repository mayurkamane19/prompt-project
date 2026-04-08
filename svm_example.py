#!/usr/bin/env python3
"""
SVM Algorithm Usage Examples
Simple examples showing how to use the SVM implementation
"""

import numpy as np
from svm_algorithm import SVM
from sklearn.datasets import make_blobs, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def example_1_linear_svm():
    """Example 1: Linear SVM on linearly separable data"""
    print("EXAMPLE 1: Linear SVM")
    print("-" * 30)
    
    # Generate linearly separable data
    X, y = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=1.0)
    y = np.where(y == 0, -1, 1)  # Convert to -1, 1 labels
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM
    svm = SVM(kernel='linear', C=1.0, max_iter=1000)
    svm.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = svm.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Support vectors: {len(svm.support_vectors_)}")
    print(f"Support vectors indices: {np.where(svm.alphas_ > 1e-5)[0]}")
    print()

def example_2_rbf_svm():
    """Example 2: RBF SVM on non-linear data"""
    print("EXAMPLE 2: RBF SVM")
    print("-" * 30)
    
    # Generate circular data
    X, y = make_circles(n_samples=200, noise=0.1, factor=0.5, random_state=42)
    y = np.where(y == 0, -1, 1)  # Convert to -1, 1 labels
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM with RBF kernel
    svm = SVM(kernel='rbf', C=1.0, gamma=1.0, max_iter=1000)
    svm.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = svm.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Support vectors: {len(svm.support_vectors_)}")
    print()

def example_3_custom_data():
    """Example 3: SVM on custom data"""
    print("EXAMPLE 3: Custom Data")
    print("-" * 30)
    
    # Create custom dataset
    # Class 1: points around (2, 2)
    # Class -1: points around (-2, -2)
    np.random.seed(42)
    class1 = np.random.normal(2, 0.5, (25, 2))
    class2 = np.random.normal(-2, 0.5, (25, 2))
    
    X = np.vstack([class1, class2])
    y = np.hstack([np.ones(25), -np.ones(25)])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM
    svm = SVM(kernel='linear', C=1.0, max_iter=1000)
    svm.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = svm.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Support vectors: {len(svm.support_vectors_)}")
    
    # Show some predictions
    print("\nSample predictions:")
    for i in range(min(5, len(X_test_scaled))):
        prediction = svm.predict([X_test_scaled[i]])[0]
        actual = y_test[i]
        print(f"  Sample {i+1}: Predicted={prediction:.0f}, Actual={actual:.0f}")
    print()

def example_4_parameter_tuning():
    """Example 4: Effect of different parameters"""
    print("EXAMPLE 4: Parameter Effects")
    print("-" * 30)
    
    # Generate data
    X, y = make_blobs(n_samples=100, centers=2, random_state=42, cluster_std=1.5)
    y = np.where(y == 0, -1, 1)
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Test different C values
    C_values = [0.1, 1.0, 10.0, 100.0]
    print("Effect of C parameter (Regularization):")
    for C in C_values:
        svm = SVM(kernel='linear', C=C, max_iter=1000)
        svm.fit(X_train_scaled, y_train)
        accuracy = svm.score(X_test_scaled, y_test)
        print(f"  C={C:4.1f}: Accuracy={accuracy:.3f}, Support Vectors={len(svm.support_vectors_)}")
    
    print()
    
    # Test different gamma values for RBF kernel
    gamma_values = [0.1, 1.0, 10.0]
    print("Effect of gamma parameter (RBF kernel):")
    for gamma in gamma_values:
        svm = SVM(kernel='rbf', C=1.0, gamma=gamma, max_iter=1000)
        svm.fit(X_train_scaled, y_train)
        accuracy = svm.score(X_test_scaled, y_test)
        print(f"  gamma={gamma:4.1f}: Accuracy={accuracy:.3f}, Support Vectors={len(svm.support_vectors_)}")
    print()

def example_5_decision_function():
    """Example 5: Using decision function for confidence"""
    print("EXAMPLE 5: Decision Function")
    print("-" * 30)
    
    # Generate data
    X, y = make_blobs(n_samples=50, centers=2, random_state=42, cluster_std=1.0)
    y = np.where(y == 0, -1, 1)
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM
    svm = SVM(kernel='linear', C=1.0, max_iter=1000)
    svm.fit(X_train_scaled, y_train)
    
    # Get decision function values
    decision_values = svm.decision_function(X_test_scaled)
    predictions = svm.predict(X_test_scaled)
    
    print("Decision function values and predictions:")
    print("Index | Decision Value | Prediction | Actual")
    print("-" * 45)
    for i in range(len(X_test_scaled)):
        print(f"{i+1:5d} | {decision_values[i]:12.4f} | {predictions[i]:10.0f} | {y_test[i]:6.0f}")
    
    print(f"\nMargin (distance from hyperplane):")
    print(f"  Average distance: {np.mean(np.abs(decision_values)):.4f}")
    print(f"  Minimum distance: {np.min(np.abs(decision_values)):.4f}")
    print()

def main():
    """Run all examples"""
    print("SVM ALGORITHM - USAGE EXAMPLES")
    print("=" * 50)
    print()
    
    example_1_linear_svm()
    example_2_rbf_svm()
    example_3_custom_data()
    example_4_parameter_tuning()
    example_5_decision_function()
    
    print("=" * 50)
    print("EXAMPLES COMPLETE!")
    print("\nKey takeaways:")
    print("1. Linear kernel works well for linearly separable data")
    print("2. RBF kernel can handle non-linear decision boundaries")
    print("3. C parameter controls regularization (smaller C = more regularization)")
    print("4. Gamma parameter controls RBF kernel width")
    print("5. Decision function values indicate confidence in predictions")
    print("6. Support vectors are the critical training points")

if __name__ == "__main__":
    main()