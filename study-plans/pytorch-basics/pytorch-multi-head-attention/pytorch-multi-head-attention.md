# Multi-Head Attention

In “Maya lent Sam her book,” the word “book” can be related to both the person who owns it and the action involving it. One attention head produces a single distribution over positions for each query. Multiple heads give the model several distributions to work with.

## What a head sees

A projection mixes the original input features into new coordinates. Each head receives a distinct group of those projected coordinates. A single projected coordinate can depend on every original feature.

Suppose three tokens each have four features and there are two heads. Each head sees all three tokens, with two coordinates per token. Each produces its own three-by-three table of scores. A row represents one query and a column represents one key.

## Why the width matters

Each score is a sum of products. If the products are independent with comparable variance, a longer sum tends to have a larger spread. Large score differences can push nearly all the softmax weight onto a single key.

Here each dot product contains two terms, so its scale depends on the head width of two. The other head's coordinates play no part in that comparison.

## Two views of one query

Suppose a query assigns weights $(0.8,0.2)$ to two positions in the first head and $(0.1,0.9)$ in the second. Each pair sums to one independently.

If the first head's value vectors are $(5,0)$ and $(0,5)$, its result is $(4,1)$. If the second head sees $(2,0)$ and $(0,2)$, its result is $(0.2,1.8)$.

Together the two heads give that query four features.

$$
(4,\ 1,\ 0.2,\ 1.8)
$$

## Why head order matters

The output projection learns a separate role for each of these four positions. Swapping the two heads preserves the shape but sends their features to different weights. The final projection lets information from several heads contribute to each output coordinate.