import torch

def sgd_training_step(inputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, learning_rate: float) -> tuple:
    """
    Returns old loss, new loss, updated weights, updated bias, weight gradients, and bias gradient.
    """
    predictions = torch.tanh(inputs @ weights + bias)
    errors = predictions - targets
    old_loss = errors.square().sum()

    delta = 2 * errors * (1 - predictions.square())
    grad_weights = inputs.T @ delta
    grad_bias = delta.sum()

    new_weights = weights - learning_rate * grad_weights
    new_bias = bias - learning_rate * grad_bias

    new_predictions = torch.tanh(inputs @ new_weights + new_bias)
    new_loss = (new_predictions - targets).square().sum()

    return old_loss, new_loss, new_weights, new_bias, grad_weights, grad_bias
    
