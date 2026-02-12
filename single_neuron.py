"""
Single Neuron Implementation for DevOps
A simple neural network layer with activation functions and training capabilities.
"""

import argparse
import numpy as np
from typing import Tuple, Callable, List, Union
import json
import sys


class SingleNeuron:
    """
    A simple single-neuron model with configurable activation functions.
    Implements basic ML operations: forward pass, loss computation, and gradient descent.
    """

    def __init__(
        self,
        input_size: int,
        activation: str = 'relu',
        learning_rate: float = 0.01,
        weights: np.ndarray = None,
        bias: float = 0.0
    ):
        """
        Initialize the single neuron.

        Args:
            input_size: Number of input features
            activation: Activation function ('sigmoid', 'tanh', 'relu', 'linear')
            learning_rate: Learning rate for gradient descent
            weights: Initial weights (optional)
            bias: Initial bias term (optional)
        """
        self.input_size = input_size
        self.activation = activation.lower()
        self.learning_rate = learning_rate

        # Initialize weights with small random values
        if weights is not None:
            self.weights = np.array(weights, dtype=np.float64)
        else:
            self.weights = np.random.randn(input_size) * 0.01

        # Initialize bias
        self.bias = bias

        # For training history
        self.loss_history: List[float] = []
        self.weights_history: List[np.ndarray] = []

    def _activation(self, z: np.ndarray) -> np.ndarray:
        """
        Apply activation function.

        Args:
            z: Weighted sum input

        Returns:
            Activated output
        """
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(z)
        elif self.activation == 'relu':
            return np.maximum(0, z)
        elif self.activation == 'linear':
            return z
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def _activation_derivative(self, a: np.ndarray) -> np.ndarray:
        """
        Compute derivative of activation function.

        Args:
            a: Activated output

        Returns:
            Derivative
        """
        if self.activation == 'sigmoid':
            return a * (1 - a)
        elif self.activation == 'tanh':
            return 1 - np.tanh(a) ** 2
        elif self.activation == 'relu':
            return (a > 0).astype(float)
        elif self.activation == 'linear':
            return np.ones_like(a)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through the neuron.

        Args:
            X: Input features

        Returns:
            Predicted output
        """
        self.X = X
        self.z = np.dot(X, self.weights) + self.bias
        self.a = self._activation(self.z)
        return self.a

    def _loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute loss (MSE).

        Args:
            y_true: True labels
            y_pred: Predicted values

        Returns:
            Mean squared error
        """
        return np.mean((y_true - y_pred) ** 2)

    def _gradient(self, X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Compute gradients for backpropagation.

        Args:
            X: Input features
            y_true: True labels
            y_pred: Predicted values

        Returns:
            Tuple of (weight_gradients, bias_gradient)
        """
        error = y_pred - y_true

        # Compute gradients
        weight_grad = np.dot(X.T, error * self._activation_derivative(y_pred))
        bias_grad = np.sum(error * self._activation_derivative(y_pred))

        return weight_grad, bias_grad

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1000,
        verbose: bool = False
    ) -> List[float]:
        """
        Train the neuron using gradient descent.

        Args:
            X: Training features (n_samples, input_size)
            y: Training labels (n_samples,)
            epochs: Number of training epochs
            verbose: Print training progress

        Returns:
            History of loss values
        """
        n_samples = X.shape[0]

        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)

            # Compute loss
            loss = self._loss(y, y_pred)
            self.loss_history.append(loss)
            self.weights_history.append(self.weights.copy())

            # Compute gradients
            weight_grad, bias_grad = self._gradient(X, y, y_pred)

            # Update weights and bias
            self.weights -= self.learning_rate * weight_grad / n_samples
            self.bias -= self.learning_rate * bias_grad / n_samples

            # Print progress
            if verbose and (epoch % 100 == 0):
                print(f"Epoch {epoch}: Loss = {loss:.4f}")

        return self.loss_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Input features

        Returns:
            Predicted values
        """
        return self.forward(X)

    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.weights.copy()

    def set_weights(self, weights: np.ndarray) -> None:
        """Set weights."""
        self.weights = np.array(weights, dtype=np.float64)

    def get_bias(self) -> float:
        """Get current bias."""
        return self.bias

    def set_bias(self, bias: float) -> None:
        """Set bias."""
        self.bias = bias

    def get_loss_history(self) -> List[float]:
        """Get training loss history."""
        return self.loss_history.copy()

    def to_dict(self) -> dict:
        """Export neuron state to dictionary."""
        return {
            'weights': self.weights.tolist(),
            'bias': self.bias,
            'input_size': self.input_size,
            'activation': self.activation,
            'learning_rate': self.learning_rate
        }

    @classmethod
    def from_dict(cls, data: dict):
        """Load neuron state from dictionary."""
        return cls(
            input_size=data['input_size'],
            activation=data['activation'],
            learning_rate=data['learning_rate'],
            weights=np.array(data['weights']),
            bias=data['bias']
        )


def create_neuron(
    activation: str = 'relu',
    learning_rate: float = 0.01,
    input_size: int = 2
) -> SingleNeuron:
    """
    Factory function to create a single neuron.

    Args:
        activation: Activation function name
        learning_rate: Learning rate
        input_size: Number of input features

    Returns:
        Configured SingleNeuron instance
    """
    return SingleNeuron(
        input_size=input_size,
        activation=activation,
        learning_rate=learning_rate
    )


def load_data_from_file(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load training data from a JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Tuple of (X, y) arrays
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    X = np.array(data['X'])
    y = np.array(data['y'])

    return X, y


def save_model(neuron: SingleNeuron, filepath: str):
    """Save neuron model to file."""
    with open(filepath, 'w') as f:
        json.dump(neuron.to_dict(), f, indent=2)


def load_model(filepath: str) -> SingleNeuron:
    """Load neuron model from file."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    return SingleNeuron.from_dict(data)


def create_training_data_file(filepath: str):
    """Create a sample training data file."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])

    data = {'X': X.tolist(), 'y': y.tolist()}

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Created training data file: {filepath}")


def main_cli():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Single Neuron - A simple neural network implementation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a neuron
  single_neuron train -i data.json -e 1000

  # Predict with existing model
  single_neuron predict -m model.json -i data.json

  # Create sample training data
  single_neuron create-data

  # Export model
  single_neuron export -m model.json -o output.json

  # Show neuron info
  single_neuron info -m model.json

  # Compare activations
  single_neuron compare-activations -i data.json -e 100
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train a single neuron')
    train_parser.add_argument('-i', '--input', required=True, help='Input training data file')
    train_parser.add_argument('-o', '--output', help='Output model file')
    train_parser.add_argument('--activation', default='relu', choices=['sigmoid', 'tanh', 'relu', 'linear'],
                            help='Activation function (default: relu)')
    train_parser.add_argument('--lr', '--learning-rate', type=float, default=0.01,
                            help='Learning rate (default: 0.01)')
    train_parser.add_argument('--epochs', type=int, default=1000,
                            help='Number of epochs (default: 1000)')
    train_parser.add_argument('--verbose', action='store_true',
                            help='Show training progress')
    train_parser.add_argument('--input-size', type=int, required=True,
                            help='Number of input features')

    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('-m', '--model', required=True, help='Model file')
    predict_parser.add_argument('-i', '--input', required=True, help='Input data file')
    predict_parser.add_argument('--output', help='Output file (optional)')

    # Create data command
    create_data_parser = subparsers.add_parser('create-data', help='Create sample training data')
    create_data_parser.add_argument('-o', '--output', default='training_data.json',
                                   help='Output file (default: training_data.json)')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export model to JSON')
    export_parser.add_argument('-m', '--model', required=True, help='Model file')
    export_parser.add_argument('-o', '--output', required=True, help='Output file')
    export_parser.add_argument('--pretty', action='store_true',
                              help='Pretty print JSON output')

    # Info command
    info_parser = subparsers.add_parser('info', help='Display model information')
    info_parser.add_argument('-m', '--model', required=True, help='Model file')

    # Compare activations command
    compare_parser = subparsers.add_parser('compare-activations', help='Compare different activations')
    compare_parser.add_argument('-i', '--input', required=True, help='Input data file')
    compare_parser.add_argument('--epochs', type=int, default=500,
                               help='Number of epochs (default: 500)')
    compare_parser.add_argument('--lr', '--learning-rate', type=float, default=0.05,
                               help='Learning rate (default: 0.05)')
    compare_parser.add_argument('--output', help='Output file for comparison results')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == 'train':
            train_model(args)
        elif args.command == 'predict':
            predict(args)
        elif args.command == 'create-data':
            create_training_data(args)
        elif args.command == 'export':
            export_model(args)
        elif args.command == 'info':
            show_info(args)
        elif args.command == 'compare-activations':
            compare_activations(args)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def train_model(args):
    """Train a single neuron."""
    print(f"Training single neuron...")
    print(f"  Input size: {args.input_size}")
    print(f"  Activation: {args.activation}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Epochs: {args.epochs}")

    # Load training data
    X, y = load_data_from_file(args.input)

    # Create and train neuron
    neuron = SingleNeuron(
        input_size=args.input_size,
        activation=args.activation,
        learning_rate=args.learning_rate
    )

    # Train
    loss_history = neuron.train(X, y, epochs=args.epochs, verbose=args.verbose)

    # Save model
    if args.output:
        save_model(neuron, args.output)
        print(f"\nModel saved to: {args.output}")

    # Print summary
    print(f"\nTraining complete!")
    print(f"  Initial loss: {loss_history[0]:.4f}")
    print(f"  Final loss: {loss_history[-1]:.4f}")
    print(f"  Loss reduction: {(loss_history[0] - loss_history[-1]):.4f}")
    print(f"  Reduction: {(loss_history[0] - loss_history[-1]) / loss_history[0] * 100:.2f}%")


def predict(args):
    """Make predictions using a trained model."""
    print(f"Making predictions...")

    # Load model
    neuron = load_model(args.model)

    # Load data
    X, y = load_data_from_file(args.input)

    # Predict
    y_pred = neuron.predict(X)

    # Output
    if args.output:
        predictions = {'predictions': y_pred.tolist()}
        with open(args.output, 'w') as f:
            json.dump(predictions, f, indent=2)
        print(f"Predictions saved to: {args.output}")

    print(f"\nPredictions:")
    print(f"  True values: {y}")
    print(f"  Predictions: {y_pred}")


def create_training_data(args):
    """Create sample training data."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])

    data = {'X': X.tolist(), 'y': y.tolist()}

    with open(args.output, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Training data created: {args.output}")
    print(f"  Features shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")


def export_model(args):
    """Export model to JSON."""
    neuron = load_model(args.model)

    with open(args.output, 'w') as f:
        if args.pretty:
            json.dump(neuron.to_dict(), f, indent=2)
        else:
            json.dump(neuron.to_dict(), f)

    print(f"Model exported to: {args.output}")


def show_info(args):
    """Display model information."""
    neuron = load_model(args.model)

    print(f"\nNeuron Information:")
    print(f"  Input size: {neuron.input_size}")
    print(f"  Activation: {neuron.activation}")
    print(f"  Learning rate: {neuron.learning_rate}")
    print(f"  Bias: {neuron.bias:.4f}")
    print(f"\nWeights:")
    for i, w in enumerate(neuron.weights):
        print(f"  w[{i}]: {w:.6f}")


def compare_activations(args):
    """Compare different activation functions."""
    print(f"\nComparing activation functions...")
    print(f"  Input file: {args.input}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")

    # Load data
    X, y = load_data_from_file(args.input)

    activations = ['sigmoid', 'tanh', 'relu', 'linear']
    results = {}

    for activation in activations:
        neuron = SingleNeuron(
            input_size=X.shape[1],
            activation=activation,
            learning_rate=args.learning_rate
        )

        loss_history = neuron.train(X, y, epochs=args.epochs, verbose=False)
        results[activation] = {
            'loss': loss_history[-1],
            'weights': neuron.weights.tolist()
        }

    # Display results
    print(f"\n{'Activation':<12} {'Final Loss':<15} {'Weights'}")
    print("-" * 70)
    for activation, data in results.items():
        weights_str = ", ".join([f"{w:.4f}" for w in data['weights']])
        print(f"{activation:<12} {data['loss']:<15.4f} [{weights_str}]")

    # Save results if output specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main_cli()
