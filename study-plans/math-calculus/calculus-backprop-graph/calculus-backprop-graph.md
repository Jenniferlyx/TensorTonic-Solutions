# Backpropagation Through a Computation Graph

A computation graph records which quantities depend on which others. Backpropagation uses these dependencies to measure how a single output responds to changes in many inputs. The important case here is a quantity used in more than one place, since changing it affects every branch at once.

## A backward signal measures sensitivity

Let $o$ be the output and $u$ an intermediate value. The backward signal at $u$ is the derivative $\partial o/\partial u$. At the output itself the signal is one because a unit change in the output is a unit change in itself.

If $u$ feeds an intermediate $v$, the chain rule gives the contribution along that path as

$$
\frac{\partial o}{\partial v}
\frac{\partial v}{\partial u}.
$$

The first factor measures how much the output cares about $v$. The second measures how strongly $u$ affects $v$. A sum passes its signal to both operands unchanged, while a product scales each signal by the value of the other operand. Those values come from the forward pass.

## A shared input collects several contributions

Consider $a=3x$, $b=x+1$ and $o=ab$. At $x=2$, the forward values are $6$, $3$ and $18$. Changing $a$ by a small amount changes the product three times as much. Changing $b$ changes it six times as much.

The path through $a$ contributes $3\cdot3=9$ to the input derivative. The path through $b$ contributes $6\cdot1=6$. Both effects occur together, so the total derivative is $15$. Expanding the product gives $3x^2+3x$, whose slope at two confirms the result.

The contributions can also have opposite signs. A zero total derivative can mean that two active paths cancel.

## An activation can block every earlier path

For a ReLU applied to a sum, a positive sum leaves the incoming signal unchanged. A negative sum gives a locally constant output, so a sufficiently small change in any earlier operand has zero effect. At exactly zero the two one-sided slopes disagree. Choosing zero there specifies the backward signal at this corner.

A single reverse traversal can reuse the same downstream signal for several weights. Retaining forward intermediate values makes this possible without recomputing each branch.

## Common mistakes to avoid

- **Overwriting an earlier contribution.** The last branch visited then determines the input derivative.
- **Using the output value as its own sensitivity.** The output can be large while its derivative with respect to itself stays one.
- **Applying an activation separately to each branch.** The sign of the combined input determines which paths are active.
- **Skipping a square's local slope.** The sensitivity to a squared input still needs to pass through the squaring operation.
