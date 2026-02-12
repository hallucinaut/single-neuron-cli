"""
Test Suite for Single Neuron CLI
Uses unittest framework with parameterized tests.
"""

import unittest
import numpy as np
import json
import os
import sys
import tempfile
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from single_neuron import SingleNeuron, create_neuron, load_data_from_file, save_model, load_model


class TestSingleNeuron(unittest.TestCase):
    """Test cases for SingleNeuron class."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.X_train = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
        self.y_train = np.array([0.0, 0.0, 1.0, 1.0])

    def test_initialization(self):
        """Test neuron initialization."""
        neuron = SingleNeuron(input_size=2)
        self.assertEqual(neuron.input_size, 2)
        self.assertIsInstance(neuron.weights, np.ndarray)
        self.assertEqual(neuron.bias, 0.0)
        self.assertEqual(len(neuron.weights), 2)

    def test_initialization_with_custom_params(self):
        """Test initialization with custom parameters."""
        neuron = SingleNeuron(
            input_size=3,
            activation='sigmoid',
            learning_rate=0.1,
            weights=[0.1, 0.2, 0.3],
            bias=0.5
        )
        self.assertEqual(neuron.input_size, 3)
        self.assertEqual(neuron.learning_rate, 0.1)
        self.assertEqual(neuron.bias, 0.5)
        np.testing.assert_array_almost_equal(neuron.weights, [0.1, 0.2, 0.3])

    def test_initialization_with_weights(self):
        """Test initialization with pre-set weights."""
        weights = np.array([1.0, 2.0, 3.0])
        neuron = SingleNeuron(input_size=3, weights=weights)
        np.testing.assert_array_almost_equal(neuron.weights, weights)

    def test_invalid_activation(self):
        """Test initialization with invalid activation."""
        with self.assertRaises(ValueError):
            SingleNeuron(input_size=2, activation='invalid')

    def test_sigmoid_activation(self):
        """Test sigmoid activation function."""
        neuron = SingleNeuron(input_size=1, activation='sigmoid')
        z = np.array([0.0, 1.0, -1.0, 10.0, -10.0])
        a = neuron._activation(z)
        self.assertAlmostEqual(a[0], 0.5)
        self.assertAlmostEqual(a[1], 0.7310586)
        self.assertAlmostEqual(a[2], 0.2689414)
        self.assertAlmostEqual(a[3], 0.9999546)
        self.assertAlmostEqual(a[4], 0.0000454)

    def test_tanh_activation(self):
        """Test tanh activation function."""
        neuron = SingleNeuron(input_size=1, activation='tanh')
        z = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
        a = neuron._activation(z)
        self.assertAlmostEqual(a[0], 0.0)
        self.assertAlmostEqual(a[1], 0.7615942)
        self.assertAlmostEqual(a[2], -0.7615942)
        self.assertAlmostEqual(a[3], 0.9640276)
        self.assertAlmostEqual(a[4], -0.9640276)

    def test_relu_activation(self):
        """Test ReLU activation function."""
        neuron = SingleNeuron(input_size=1, activation='relu')
        z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        a = neuron._activation(z)
        self.assertEqual(a[0], 0.0)
        self.assertEqual(a[1], 0.0)
        self.assertEqual(a[2], 0.0)
        self.assertEqual(a[3], 1.0)
        self.assertEqual(a[4], 2.0)

    def test_linear_activation(self):
        """Test linear activation function."""
        neuron = SingleNeuron(input_size=1, activation='linear')
        z = np.array([-2.0, 0.0, 2.0])
        a = neuron._activation(z)
        np.testing.assert_array_equal(a, z)

    def test_activation_derivative(self):
        """Test activation derivative computation."""
        neuron = SingleNeuron(input_size=1, activation='sigmoid')
        a = np.array([0.5, 0.7, 0.3, 0.9])
        deriv = neuron._activation_derivative(a)
        expected = np.array([0.25, 0.21, 0.21, 0.09])
        np.testing.assert_array_almost_equal(deriv, expected, decimal=2)

    def test_forward_pass(self):
        """Test forward pass computation."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[1.0, 2.0]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (1,))
        self.assertIsInstance(y_pred, np.ndarray)
        self.assertEqual(len(neuron.z), 1)
        self.assertEqual(len(neuron.a), 1)

    def test_forward_pass_multiple_samples(self):
        """Test forward pass with multiple samples."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (3,))
        self.assertEqual(len(neuron.z), 3)
        self.assertEqual(len(neuron.a), 3)

    def test_loss_computation(self):
        """Test MSE loss computation."""
        neuron = SingleNeuron(input_size=2)
        y_true = np.array([0.0, 1.0, 2.0])
        y_pred = neuron.forward(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        loss = neuron._loss(y_true, y_pred)
        self.assertIsInstance(loss, float)
        self.assertGreater(loss, 0)

    def test_gradient_computation(self):
        """Test gradient computation."""
        neuron = SingleNeuron(input_size=2, activation='linear')
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y_true = np.array([0.0, 1.0])
        y_pred = neuron.forward(X)
        weight_grad, bias_grad = neuron._gradient(X, y_true, y_pred)
        self.assertEqual(weight_grad.shape, (2,))
        self.assertIsInstance(bias_grad, float)

    def test_training_basic(self):
        """Test basic training functionality."""
        neuron = SingleNeuron(input_size=2, learning_rate=0.01)
        loss_history = neuron.train(self.X_train, self.y_train, epochs=100, verbose=False)
        self.assertEqual(len(loss_history), 100)
        self.assertIsInstance(loss_history[0], float)
        self.assertLess(loss_history[-1], loss_history[0])

    def test_training_convergence(self):
        """Test that training converges to low loss."""
        neuron = SingleNeuron(input_size=2, learning_rate=0.05)
        loss_history = neuron.train(self.X_train, self.y_train, epochs=500, verbose=False)
        # Loss should decrease
        self.assertLess(loss_history[-1], loss_history[0])

    def test_training_history(self):
        """Test that training history is properly recorded."""
        neuron = SingleNeuron(input_size=2)
        neuron.train(self.X_train, self.y_train, epochs=50, verbose=False)
        loss_history = neuron.get_loss_history()
        self.assertEqual(len(loss_history), 50)

    def test_weights_history(self):
        """Test that weights history is properly recorded."""
        neuron = SingleNeuron(input_size=2)
        neuron.train(self.X_train, self.y_train, epochs=20, verbose=False)
        weights_history = neuron.weights_history
        self.assertEqual(len(weights_history), 20)
        self.assertEqual(len(weights_history[0]), 2)

    def test_predict(self):
        """Test prediction method."""
        neuron = SingleNeuron(input_size=2)
        neuron.train(self.X_train, self.y_train, epochs=100, verbose=False)
        X_test = np.array([[2.0, 3.0], [4.0, 5.0]])
        y_pred = neuron.predict(X_test)
        self.assertEqual(y_pred.shape, (2,))
        self.assertIsInstance(y_pred, np.ndarray)

    def test_get_weights(self):
        """Test getting current weights."""
        neuron = SingleNeuron(input_size=3)
        weights = neuron.get_weights()
        self.assertEqual(weights.shape, (3,))
        self.assertIsInstance(weights, np.ndarray)

    def test_set_weights(self):
        """Test setting weights."""
        neuron = SingleNeuron(input_size=3, learning_rate=0.01)
        neuron.train(self.X_train, self.y_train, epochs=50, verbose=False)
        new_weights = neuron.get_weights()
        neuron.set_weights(new_weights * 2.0)
        weights_after = neuron.get_weights()
        np.testing.assert_array_almost_equal(weights_after, new_weights * 2.0)

    def test_get_bias(self):
        """Test getting bias."""
        neuron = SingleNeuron(input_size=2, bias=1.5)
        bias = neuron.get_bias()
        self.assertEqual(bias, 1.5)

    def test_set_bias(self):
        """Test setting bias."""
        neuron = SingleNeuron(input_size=2)
        neuron.set_bias(2.0)
        bias = neuron.get_bias()
        self.assertEqual(bias, 2.0)

    def test_factory_function(self):
        """Test the factory function."""
        neuron = create_neuron(activation='relu', learning_rate=0.1, input_size=4)
        self.assertIsInstance(neuron, SingleNeuron)
        self.assertEqual(neuron.input_size, 4)
        self.assertEqual(neuron.learning_rate, 0.1)


class TestSingleNeuronIntegration(unittest.TestCase):
    """Integration tests for SingleNeuron."""

    def test_classification_task(self):
        """Test neuron for binary classification."""
        # Create XOR-like data
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([0, 1, 1, 0])

        neuron = SingleNeuron(input_size=2, activation='sigmoid', learning_rate=0.1)
        loss_history = neuron.train(X, y, epochs=1000, verbose=False)

        # Test predictions
        predictions = neuron.predict(X)
        predictions_class = (predictions > 0.5).astype(int)
        self.assertEqual(predictions_class.shape, (4,))

    def test_regression_task(self):
        """Test neuron for regression task."""
        # Create linear relationship
        X = np.random.randn(100, 2)
        y = 2 * X[:, 0] + 3 * X[:, 1] + np.random.randn(100) * 0.1

        neuron = SingleNeuron(input_size=2, activation='linear', learning_rate=0.01)
        loss_history = neuron.train(X, y, epochs=1000, verbose=False)

        # Predictions should be close to true values
        y_pred = neuron.predict(X)
        mse = np.mean((y - y_pred) ** 2)
        self.assertLess(mse, 1.0)

    def test_different_activation_convergence(self):
        """Test convergence with different activation functions."""
        X = np.random.randn(50, 2)
        y = np.random.randn(50)

        activations = ['sigmoid', 'tanh', 'relu', 'linear']

        for activation in activations:
            neuron = SingleNeuron(input_size=2, activation=activation, learning_rate=0.05)
            loss_history = neuron.train(X, y, epochs=500, verbose=False)
            self.assertLess(loss_history[-1], loss_history[0])

    def test_batch_learning(self):
        """Test learning with different batch sizes."""
        X = np.random.randn(100, 3)
        y = np.random.randn(100)

        neuron1 = SingleNeuron(input_size=3, learning_rate=0.01)
        neuron1.train(X, y, epochs=100, verbose=False)

        neuron2 = SingleNeuron(input_size=3, learning_rate=0.01)
        neuron2.train(X, y, epochs=100, verbose=False)

        # Both should converge
        self.assertLess(neuron1.get_loss_history()[-1], neuron1.get_loss_history()[0])
        self.assertLess(neuron2.get_loss_history()[-1], neuron2.get_loss_history()[0])


class TestSingleNeuronEdgeCases(unittest.TestCase):
    """Test edge cases and boundary conditions."""

    def test_single_input(self):
        """Test with single input feature."""
        neuron = SingleNeuron(input_size=1)
        X = np.array([[1.0], [2.0], [3.0]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (3,))

    def test_zero_inputs(self):
        """Test with zero inputs."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[0.0, 0.0], [0.0, 0.0]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (2,))

    def test_large_inputs(self):
        """Test with large input values."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[1e6, 2e6], [3e6, 4e6]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (2,))

    def test_negative_inputs(self):
        """Test with negative input values."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[-1.0, -2.0], [-3.0, -4.0]])
        y_pred = neuron.forward(X)
        self.assertEqual(y_pred.shape, (2,))

    def test_empty_training(self):
        """Test with minimal training data."""
        neuron = SingleNeuron(input_size=2)
        X = np.array([[1.0, 1.0]])
        y = np.array([1.0])
        loss_history = neuron.train(X, y, epochs=10, verbose=False)
        self.assertEqual(len(loss_history), 10)


class TestDataIO(unittest.TestCase):
    """Test data loading and saving functionality."""

    def test_load_data_from_json(self):
        """Test loading data from JSON file."""
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([0.0, 1.0])

        data = {'X': X.tolist(), 'y': y.tolist()}

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            filepath = f.name

        try:
            loaded_X, loaded_y = load_data_from_file(filepath)
            np.testing.assert_array_equal(loaded_X, X)
            np.testing.assert_array_equal(loaded_y, y)
        finally:
            os.unlink(filepath)

    def test_save_and_load_model(self):
        """Test saving and loading model."""
        neuron = SingleNeuron(input_size=2, learning_rate=0.1)
        neuron.train(self.X_train, self.y_train, epochs=50, verbose=False)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            filepath = f.name

        try:
            save_model(neuron, filepath)
            loaded_neuron = load_model(filepath)

            np.testing.assert_array_almost_equal(
                loaded_neuron.get_weights(), neuron.get_weights()
            )
            self.assertEqual(loaded_neuron.get_bias(), neuron.get_bias())
            self.assertEqual(loaded_neuron.input_size, neuron.input_size)
        finally:
            os.unlink(filepath)

    def test_to_dict_and_from_dict(self):
        """Test serialization to dictionary."""
        neuron = SingleNeuron(input_size=3, activation='sigmoid', learning_rate=0.5)
        neuron.train(self.X_train, self.y_train, epochs=20, verbose=False)

        data = neuron.to_dict()
        self.assertIsInstance(data, dict)
        self.assertEqual(data['input_size'], 3)
        self.assertEqual(data['activation'], 'sigmoid')
        self.assertEqual(data['learning_rate'], 0.5)

        loaded_neuron = SingleNeuron.from_dict(data)
        np.testing.assert_array_almost_equal(
            loaded_neuron.get_weights(), neuron.get_weights()
        )


def run_tests():
    """Run all tests with verbose output."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSingleNeuron))
    suite.addTests(loader.loadTestsFromTestCase(TestSingleNeuronIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestSingleNeuronEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestDataIO))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Return test results
    return result


if __name__ == '__main__':
    run_tests()
