"""
Neuron Visualization
Visualizes the structure of a single neuron and its operations.
"""

import numpy as np


def visualize_neuron_structure():
    """Prints a visual representation of a single neuron."""
    print("=" * 70)
    print("SINGLE NEURON ARCHITECTURE")
    print("=" * 70)

    print("\n[ INPUT LAYER ]")
    print("  x₁ ───►")
    print("  x₂ ───►")
    print("  x₃ ───►")
    print("  ...")

    print("\n[ NEURON STRUCTURE ]")
    print("  ┌─────────────────────────────────────┐")
    print("  │         Single Neuron               │")
    print("  │                                     │")
    print("  │    ┌─────────────────────────┐     │")
    print("  │    │      Weighted Sum (z)    │     │")
    print("  │    │  z = w₁x₁ + w₂x₂ + w₃x₃ + b│     │")
    print("  │    └─────────────────────────┘     │")
    print("  │              │                     │")
    print("  │              ▼                     │")
    print("  │  ┌─────────────────────────┐     │")
    print("  │  │   Activation Function    │     │")
    print("  │  │  a = f(z)                │     │")
    print("  │  └─────────────────────────┘     │")
    print("  │              │                     │")
    print("  │              ▼                     │")
    print("  │  ┌─────────────────────────┐     │")
    print("  │  │      Output (ŷ)         │     │")
    print("  │  └─────────────────────────┘     │")
    print("  └─────────────────────────────────────┘")

    print("\n[ EQUATIONS ]")
    print("  Weighted Sum: z = Σ(wᵢ × xᵢ) + b")
    print("  Activation:  a = f(z)")
    print("  Output:       ŷ = a")

    print("\n[ ACTIVATION FUNCTIONS ]")
    activations = {
        'sigmoid': '1 / (1 + e^(-z))',
        'tanh': 'tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))',
        'relu': 'max(0, z)',
        'linear': 'z'
    }

    for name, formula in activations.items():
        print(f"  {name.upper():<10}: {formula}")

    print("\n[ TRAINING PROCESS ]")
    print("  1. Forward Pass:  Calculate weighted sum and activation")
    print("  2. Compute Loss:  Calculate error (y - ŷ)")
    print("  3. Backward Pass: Compute gradients")
    print("  4. Update Weights: w = w - α × ∇w")
    print("  5. Update Bias:   b = b - α × ∇b")

    print("\n[ PARAMETERS ]")
    print("  • Weights (w):   Learnable parameters for each input")
    print("  • Bias (b):      Learnable parameter for offset")
    print("  • Learning Rate (α): Step size for gradient descent")
    print("  • Activation:   Non-linear function to model complex patterns")

    print("\n" + "=" * 70)


def visualize_training_process():
    """Visualizes the training process."""
    print("\n" + "=" * 70)
    print("TRAINING DYNAMICS")
    print("=" * 70)

    print("\n[ LOSS CONVERGENCE ]")
    print("""
    Loss
     │
     │              ╱╲
     │            ╱    ╲
     │          ╱        ╲
     │        ╱            ╲
     │      ╱                ╲
     │    ╱                    ╲
     │  ╱                        ╲
     │╱                            ╲─────
     └─────────────────────────────────────→ Epochs
    """)

    print("\n[ GRADIENT DESCENT ]")
    print("""
    Loss
     │
     │  ╱──────
     │╱
     │╲
     │  ╲──────
     │
     └─────────────────────────→ Weights
    """)

    print("\n" + "=" * 70)


def visualize_decision_boundary():
    """Visualizes concept of decision boundary."""
    print("\n" + "=" * 70)
    print("DECISION BOUNDARY CONCEPT")
    print("=" * 70)

    print("\n[ BINARY CLASSIFICATION ]")
    print("""
         y = 1 (positive class)
         ╱
        ╱
    ───┼────
        ╲
         ╲
         y = 0 (negative class)

    Decision boundary: The line where the neuron outputs 0.5
    """)

    print("\n[ REGRESSION ]")
    print("""
         y = 1.5
         ╱
        ╱
    ───┼────
        ╲
         ╲
         y = 0.5
    """)

    print("\n" + "=" * 70)


def main():
    """Run all visualizations."""
    visualize_neuron_structure()
    visualize_training_process()
    visualize_decision_boundary()

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)
    print("\nThis implementation demonstrates:")
    print("  • Fundamental neural network concepts")
    print("  • How a single neuron processes information")
    print("  • Training dynamics and optimization")
    print("  • Decision boundaries in ML")
    print()


if __name__ == '__main__':
    main()
