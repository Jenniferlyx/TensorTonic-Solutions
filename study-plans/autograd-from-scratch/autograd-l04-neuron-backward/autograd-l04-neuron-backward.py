import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    output = torch.tanh(torch.sum(inputs * weights) + bias)
    local_gradient = upstream_gradient * (1 - output.square())
    input_gradient = local_gradient * weights
    weight_gradient = local_gradient * inputs
    bias_gradient = local_gradient
    return output, input_gradient, weight_gradient, bias_gradient
