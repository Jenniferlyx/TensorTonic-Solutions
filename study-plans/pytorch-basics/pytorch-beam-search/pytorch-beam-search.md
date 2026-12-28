# Beam Search Decoding

When a model generates a sentence, each choice changes the options available at the next word. A likely first word can lead to an unlikely continuation. Beam search keeps several possible beginnings in competition for a limited amount of time.

## How a path earns its score

A model assigns a conditional probability to the next token given the prefix. Multiplying those probabilities gives the probability of the entire continuation. Logarithms turn that product into a sum, which is easier to compare for long sequences.

Log probabilities are nonpositive, so a score closer to zero is better. A path with score −0.8 ranks ahead of one with score −1.3. Extending a path can only maintain or lower its cumulative score.

In this exercise, the supplied scores can also be **unnormalized**. They still add up along a path, but their exponentials need not sum to one. Normalizing each prefix separately can shift one path’s scores more than another’s and change which path wins.

## Why keeping two paths can help

Suppose the first choice gives A a score of −0.4 and B a score of −1.2. A greedy decoder keeps A. A beam of width two can retain both.

Now suppose the strongest continuation of A contributes −1.5, while the strongest continuation of B contributes −0.2.

$$
s(A\,a)=-1.9,\qquad s(B\,b)=-1.4
$$

B has taken the lead. A wider beam gave that alternative time to develop. It still cannot recover a prefix discarded in a previous round.

## What the width limits

With two unfinished paths and four vocabulary tokens, there are eight candidates in the next round. They compete for the same two places. Both winners can come from one parent.

An end token competes like any other token. If its path survives selection, the end token's score counts toward the total and the sequence is finished. Its score stays available for the final comparison while other paths continue.

## Reaching the length limit

The length limit counts generated tokens, so the initial token consumes none of the budget. A surviving sequence can reach the limit without an end token. Its last generated token is part of the answer.

A finished path can beat a longer one because every additional score is nonpositive. Other decoding methods sometimes compensate for length, but the scores in this exercise are cumulative sums.