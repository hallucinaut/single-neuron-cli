"""
Example Usage of Single Neuron
Demonstrates how to use the SingleNeuron class for various tasks.
"""

import numpy as np
from single_neuron import SingleNeuron, create_neuron


def example_binary_classification():
    """Example: Binary Classification with Sigmoid Activation"""
    print("\n=== Binary Classification Example ===")

    # Create simple XOR-like data
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])

    print(f"Input features:\n{X}")
    print(f"Labels:\n{y}")

    # Create and train neuron
    neuron = SingleNeuron(
        input_size=2,
        activation='sigmoid',
        learning_rate=0.1
    )

    print(f"\nTraining neuron...")
    loss_history = neuron.train(X, y, epochs=1000, verbose=True)

    # Make predictions
    predictions = neuron.predict(X)
    predictions_class = (predictions > 0.5).astype(int)

    print(f"\nPredictions:\n{predictions}")
    print(f"Predicted classes:\n{predictions_class}")


def example_regression():
    """Example: Linear Regression with Linear Activation"""
    print("\n=== Linear Regression Example ===")

    # Create linear data
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = 2 * X[:, 0] + 3 * X[:, 1] + np.random.randn(100) * 0.1

    print(f"Training data shape: {X.shape}")
    print(f"Label shape: {y.shape}")

    # Create and train neuron
    neuron = SingleNeuron(
        input_size=2,
        activation='linear',
        learning_rate=0.01
    )

    print(f"\nTraining neuron...")
    loss_history = neuron.train(X, y, epochs=1000, verbose=False)

    # Evaluate
    y_pred = neuron.predict(X)
    mse = np.mean((y - y_pred) ** 2)

    print(f"Training complete!")
    print(f"Final MSE: {mse:.4f}")
    print(f"Final weights: {neuron.get_weights()}")
    print(f"Final bias: {neuron.get_bias()}")


def example_custom_weights():
    """Example: Training with Custom Initial Weights"""
    print("\n=== Custom Initial Weights Example ===")

    # Create data
    X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])

    # Initialize with custom weights
    initial_weights = np.array([0.5, 0.5])
    initial_bias = 0.0

    neuron = SingleNeuron(
        input_size=2,
        weights=initial_weights,
        bias=initial_bias,
        learning_rate=0.05
    )

    print(f"Initial weights: {initial_weights}")
    print(f"Initial bias: {initial_bias}")

    # Train
    loss_history = neuron.train(X, y, epochs=500, verbose=False)

    # Check final weights
    final_weights = neuron.get_weights()
    print(f"\nFinal weights: {final_weights}")
    print(f"Final bias: {neuron.get_bias()}")


def example_different_activations():
    """Example: Comparing Different Activation Functions"""
    print("\n=== Comparison of Activation Functions ===")

    # Create simple data
    X = np.random.randn(50, 3)
    y = np.random.randn(50)

    activations = ['sigmoid', 'tanh', 'relu', 'linear']

    results = {}

    for activation in activations:
        neuron = SingleNeuron(
            input_size=3,
            activation=activation,
            learning_rate=0.05
        )

        loss_history = neuron.train(X, y, epochs=500, verbose=False)
        results[activation] = {
            'loss': loss_history[-1],
            'weights': neuron.get_weights()
        }

    # Print comparison
    print(f"\n{'Activation':<10} {'Final Loss':<15} {'Final Weights'}")
    print("-" * 50)
    for activation, data in results.items():
        print(f"{activation:<10} {data['loss']:<15.4f} {data['weights']}")


def example_factory_function():
    """Example: Using Factory Function"""
    print("\n=== Factory Function Example ===")

    # Create neuron using factory function
    neuron = create_neuron(
        activation='relu',
        learning_rate=0.1,
        input_size=4
    )

    print(f"Created neuron with:")
    print(f"  Input size: {neuron.input_size}")
    print(f"  Activation: {neuron.activation}")
    print(f"  Learning rate: {neuron.learning_rate}")


def example_monitoring():
    """Example: Monitoring Training Progress"""
    print("\n=== Training Monitoring Example ===")

    # Create data
    X = np.random.randn(100, 2)
    y = np.random.randn(100)

    # Create neuron
    neuron = SingleNeuron(
        input_size=2,
        activation='sigmoid',
        learning_rate=0.1
    )

    print(f"Training neuron with monitoring...")

    # Train with verbose output
    loss_history = neuron.train(X, y, epochs=200, verbose=True)

    # Analyze training curves
    print(f"\nTraining Analysis:")
    print(f"  Initial loss: {loss_history[0]:.4f}")
    print(f"  Final loss: {loss_history[-1]:.4f}")
    print(f"  Loss reduction: {(loss_history[0] - loss_history[-1]):.4f}")
    print(f"  Reduction percentage: {(loss_history[0] - loss_history[-1]) / loss_history[0] * 100:.2f}%")


def main():
    """Run all examples."""
    print("=" * 60)
    print("Single Neuron - Usage Examples")
    print("=" * 60)

    try:
        example_binary_classification()
        example_regression()
        example_custom_weights()
        example_different_activations()
        example_factory_function()
        example_monitoring()

        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\nError running example: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
