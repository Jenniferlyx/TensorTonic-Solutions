# Softmax + Cross-Entropy Gradient

A classifier assigns a score, or **logit**, to each class. Cross-entropy measures how much probability the model gives the correct class. When a model is confidently wrong, the loss can be very large while the gradient stays finite. Understanding that difference helps explain why a seemingly correct calculation sometimes fails in training.

## Relative scores determine the probabilities

Let $z$ be a vector of $K$ logits, $p$ the corresponding probabilities and $t$ the index of the correct class. Softmax gives each class a share of the total exponential weight. Adding the same constant to all logits multiplies every weight by the same factor, which cancels in the ratio.

Taking the largest logit as the reference makes the largest exponential equal to one. The remaining exponentials lie between zero and one, so none can overflow. A very small exponential can still round to zero in floating-point arithmetic. This is called **underflow**.

## A finite loss can survive a rounded probability

For a one-hot label, only the correct class contributes to the loss. Its negative log probability is the difference between the log of the total weight and the log of the correct class weight. Writing $s_i$ for each logit relative to the largest one gives

$$
L=\log\left(\sum_{i=1}^{K} e^{s_i}\right)-s_t.
$$

The sum contains at least one term equal to one. The second term retains the original score gap even when the exponential of that score is too small to store.

Suppose the correct class trails the winning class by $800$ in a two-class model. The correct probability is about $e^{-800}$, smaller than a positive double-precision number can represent. The loss is still about $800$. Replacing the probability with a small fixed floor would put an artificial ceiling on the loss.

## How one logit affects every class

The **softmax Jacobian** is a $K$ by $K$ matrix. Entry $J_{ij}$ measures how changing logit $z_j$ affects probability $p_i$. Raising a logit increases its own share and reduces the shares available to other classes. For the correct class, the row has a common factor of $p_t$.

$$
J_{tj}=p_t(\delta_{tj}-p_j)
$$

Here $\delta_{tj}$ equals one when $j=t$ and zero otherwise. The derivative of the loss with respect to $p_t$ is $-1/p_t$. In the chain rule this reciprocal cancels the common factor in the row. The cancellation holds before rounding, even when a stored probability would be zero.

## Reading the gradient

Consider predicted probabilities $(0.6,0.3,0.1)$ with the second class correct. The loss gradient with respect to the logits is $(0.6,-0.7,0.1)$. A gradient descent step raises the second score and lowers both rivals, with the largest decrease applied to the strongest rival.

The three components sum to zero. A common shift in all logits leaves the loss unchanged, so the derivative along that direction must vanish. This gives a useful check on the signs and on which class received the target label.

## Common mistakes to avoid

- **Taking a logarithm after underflow.** A rounded zero loses the finite score gap.
- **Dividing before cancelling.** Two factors that cancel on paper can produce an undefined product after rounding.
- **Ignoring the other classes.** The shared denominator makes every logit affect the target probability.
- **Reversing the gradient sign.** A descent step would then lower the correct score relative to its rivals.
