# Single Neuron CLI

A command-line tool for training and using a single neural network neuron from scratch.

## Installation

```bash
pip install numpy
```

## Architecture

```mermaid
flowchart TD
    A[Input Features X] --> B[Single Neuron]
    B --> C[Weighted Sum z]
    C --> D[Activation Function]
    D --> E[Output ŷ]
    F[Loss Function] --> G[Gradient Descent]
    G --> B
```

### Neuron Structure

```mermaid
graph LR
    subgraph InputLayer["[ Input Layer ]"]
        x1[x1]
        x2[x2]
        x3[x3]
    end

    subgraph Neuron["[ Neuron ]"]
        W1[w1]
        W2[w2]
        W3[w3]
        B[bias]
        Z[weighted sum z]
        A[activation f z]
        Y[output ŷ]
    end

    x1 --> W1
    x2 --> W2
    x3 --> W3
    W1 --> Z
    W2 --> Z
    W3 --> Z
    B --> Z
    Z --> A
    A --> Y
```

### Training Process

```mermaid
sequenceDiagram
    participant X as Input Data
    participant N as Neuron
    participant L as Loss
    participant G as Gradients

    X->>N: Forward Pass
    N->>N: Compute z = w·x + b
    N->>N: Apply activation
    N->>L: Output ŷ
    L->>L: Compute loss
    L->>N: Error
    N->>G: Backward Pass
    G->>N: Update w, b
    N->>N: w = w - α∇w
    N->>N: b = b - α∇b
```

### Activation Functions

```mermaid
flowchart LR
    A[Weighted Sum z] --> B{Select Activation}
    B --> C1[Sigmoid]
    B --> C2[Tanh]
    B --> C3[ReLU]
    B --> C4[Linear]

    C1 --> O1[1 / 1+e⁻ᶻ]
    C2 --> O2[tanh z]
    C3 --> O3[max0, z]
    C4 --> O4[z]
```

### Gradient Descent

```mermaid
flowchart LR
    A[Initialize w, b] --> B[Forward Pass]
    B --> C[Compute Loss]
    C --> D[Backward Pass]
    D --> E[Compute Gradients]
    E --> F[Update Parameters]
    F --> G{Check Convergence}
    G -- No --> B
    G -- Yes --> H[Output Model]
```

## Usage

### Available Commands

```bash
single_neuron --help
```

### Commands

#### `train` - Train a single neuron

Train a single neuron on your data.

```bash
single_neuron train -i <input_file> -o <output_model> --input-size <n>
```

**Options:**
- `-i, --input`: Input training data file (JSON)
- `-o, --output`: Output model file (optional)
- `--activation`: Activation function (sigmoid, tanh, relu, linear) [default: relu]
- `--lr, --learning-rate`: Learning rate [default: 0.01]
- `--epochs`: Number of training epochs [default: 1000]
- `--verbose`: Show training progress
- `--input-size`: Number of input features

**Example:**
```bash
single_neuron train -i data.json -o model.json --input-size 2 --epochs 1000
```

#### `predict` - Make predictions

Use a trained model to make predictions.

```bash
single_neuron predict -m <model_file> -i <input_file> [--output <output_file>]
```

**Options:**
- `-m, --model`: Model file to load
- `-i, --input`: Input data file (JSON)
- `--output`: Output file for predictions (optional)

**Example:**
```bash
single_neuron predict -m model.json -i data.json --output predictions.json
```

#### `create-data` - Create sample training data

Generate sample training data for testing.

```bash
single_neuron create-data -o <output_file>
```

**Options:**
- `-o, --output`: Output file [default: training_data.json]

**Example:**
```bash
single_neuron create-data
```

#### `export` - Export model

Export a trained model to JSON format.

```bash
single_neuron export -m <model_file> -o <output_file> [--pretty]
```

**Options:**
- `-m, --model`: Model file to export
- `-o, --output`: Output file
- `--pretty`: Pretty print JSON output

**Example:**
```bash
single_neuron export -m model.json -o exported_model.json --pretty
```

#### `info` - Display model information

Show information about a trained model.

```bash
single_neuron info -m <model_file>
```

**Options:**
- `-m, --model`: Model file to inspect

**Example:**
```bash
single_neuron info -m model.json
```

#### `compare-activations` - Compare activation functions

Compare performance of different activation functions on the same data.

```bash
single_neuron compare-activations -i <input_file> --epochs <n> --lr <lr> [--output <output_file>]
```

**Options:**
- `-i, --input`: Input data file (JSON)
- `--epochs`: Number of epochs [default: 500]
- `--lr, --learning-rate`: Learning rate [default: 0.05]
- `--output`: Output file for comparison results (optional)

**Example:**
```bash
single_neuron compare-activations -i data.json --epochs 500
```

## Data Format

Training data should be in JSON format:

```mermaid
graph LR
    data[Training Data JSON] --> format[Format]
    format --> json{Key-Value Structure}
    json --> x[Key: X]
    json --> y[Key: y]
    x --> x1["X: Array of feature vectors"]
    y --> y1["y: Array of labels"]
```

```json
{
  "X": [[0, 0], [0, 1], [1, 0], [1, 1]],
  "y": [0, 1, 1, 0]
}
```

## Examples

### Train a neuron for binary classification

```mermaid
flowchart TD
    A[Start Training] --> B[create-data]
    B --> C[Generate Training Data]
    C --> D[train]
    D --> E[Specify Input and Output]
    E --> F[Set Parameters]
    F --> G[Run Training]
    G --> H[View Results]
```

```bash
# Create sample data
single_neuron create-data

# Train with XOR data
single_neuron train -i training_data.json -o model.json --input-size 2 --epochs 1000
```

### Compare activation functions

```mermaid
flowchart TD
    A[Start Comparison] --> B[compare-activations]
    B --> C[Load Training Data]
    C --> D[Train Multiple Models]
    D --> E[Sigmoid Model]
    D --> F[Tanh Model]
    D --> G[ReLU Model]
    D --> H[Linear Model]
    E --> I[Compare Loss Values]
    F --> I
    G --> I
    H --> I
    I --> J[Display Results]
```

```bash
single_neuron compare-activations -i training_data.json
```

### Make predictions

```mermaid
flowchart TD
    A[Start Prediction] --> B[load Model]
    B --> C[predict]
    C --> D[Load Input Data]
    D --> E[Forward Pass]
    E --> F[Compute Output]
    F --> G[Display or Save]
```

```bash
single_neuron predict -m model.json -i new_data.json
```

## Development

The implementation uses pure NumPy and includes:

- Full gradient descent implementation
- Multiple activation functions (sigmoid, tanh, ReLU, linear)
- Training history tracking
- Model serialization (JSON)
- Comprehensive error handling

## License

Educational use only.
