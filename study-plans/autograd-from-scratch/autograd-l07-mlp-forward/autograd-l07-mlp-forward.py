import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    activation = inputs
    layer_outputs = []
    for weight, bias in zip(weights, biases):
        activation = torch.tanh(weight @ activation + bias)
        layer_outputs.append(activation)
    return (activation, layer_outputs)
