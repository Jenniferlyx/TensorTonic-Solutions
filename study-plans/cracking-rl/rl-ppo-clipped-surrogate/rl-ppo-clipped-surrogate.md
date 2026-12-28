# <span style="font-size: 20px;">PPO Clipped Surrogate Objective</span>

Proximal Policy Optimization (Schulman et al., 2017) uses a **clipped surrogate objective** to train a policy on recent rollouts. For each sampled action, clipping limits how much the objective rewards a favorable change in probability. Several samples can affect the same parameters, so the policy can still move beyond the clipping interval.

---

## <span style="font-size: 16px;">The Problem PPO Solves</span>

<span style="font-size: 14px;">Vanilla policy gradients allow only a single, small gradient step per batch of data, because the gradient is valid only at the current policy. Taking a large step, or reusing the same data for several steps, can push the policy into a region where the old advantage estimates no longer apply, causing a catastrophic, unrecoverable drop in performance. This makes plain policy gradients sample-inefficient: each expensive batch of environment interaction yields one tiny update.</span>

<span style="font-size: 14px;">**TRPO** (Schulman et al., 2015) addressed this by enforcing a hard KL-divergence constraint between the new and old policies, solving a constrained optimization with conjugate gradients. It is stable but complex and computationally heavy. PPO asks: can the same "do not move too far" effect be achieved with a plain first-order objective optimized by ordinary stochastic gradient descent? The clipped surrogate is the answer.</span>

---

## <span style="font-size: 16px;">The Probability Ratio</span>

<span style="font-size: 14px;">PPO is **off-policy within a batch**: it collects data with a fixed policy $\pi_{\theta_{\text{old}}}$, then optimizes a new $\pi_\theta$ over several epochs on that same data. To correct for the mismatch it uses an **importance-sampling ratio**:</span>

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)} = \exp\big(\log\pi_\theta(a_t|s_t) - \log\pi_{\theta_{\text{old}}}(a_t|s_t)\big)
$$

<span style="font-size: 14px;">The ratio is computed in log-space for numerical stability and exponentiated. At the start of optimization $\pi_\theta = \pi_{\theta_{\text{old}}}$ so $r_t = 1$. As $\theta$ moves, $r_t > 1$ means the action has become more likely under the new policy and $r_t < 1$ means less likely. The unclipped surrogate objective is $r_t(\theta)\, A_t$, whose gradient at $r_t = 1$ recovers the standard policy gradient $\nabla_\theta \log \pi_\theta\, A_t$, since $\nabla_\theta r_t = r_t \nabla_\theta \log \pi_\theta$.</span>

---

## <span style="font-size: 16px;">Where the Surrogate Comes From</span>

<span style="font-size: 14px;">The surrogate $r_t(\theta) A_t$ is not arbitrary; it is the importance-sampled estimate of the policy's expected advantage under the old data distribution. The true quantity we want to improve is $\mathbb{E}_{a \sim \pi_\theta}[A_t]$, but the samples were drawn from $\pi_{\theta_{\text{old}}}$. Importance sampling rewrites the expectation:</span>

$$
\mathbb{E}_{a \sim \pi_\theta}[A_t] = \mathbb{E}_{a \sim \pi_{\theta_{\text{old}}}}\!\left[ \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A_t \right] = \mathbb{E}_{a \sim \pi_{\theta_{\text{old}}}}[\, r_t(\theta)\, A_t \,]
$$

TRPO maximizes this surrogate subject to a constraint on how far the policy can move. When the new policy assigns much more probability to an action than the old policy did, the ratio $r_t$ can be large enough for one sample to dominate the update. PPO limits the gain from moving an action’s probability in a favorable direction. A change in the harmful direction can still incur a large penalty.

---

## <span style="font-size: 16px;">The Clipped Surrogate</span>

<span style="font-size: 14px;">The problem with the unclipped objective $r_t A_t$ is that nothing stops the optimizer from driving $r_t$ to extreme values when $A_t$ is large, moving the policy arbitrarily far. PPO clips the ratio into the interval $[1-\epsilon, 1+\epsilon]$ and takes the **pessimistic minimum** of the clipped and unclipped terms:</span>

$$
L^{CLIP}(\theta) = \mathbb{E}_t\!\left[ \min\!\big( r_t(\theta)\, A_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\, A_t \big) \right]
$$

<span style="font-size: 14px;">As a minimized loss, averaged over the batch, this is:</span>

$$
L(\theta) = -\frac{1}{T}\sum_{t=0}^{T-1} \min\!\big( r_t(\theta)\, A_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\, A_t \big)
$$

A typical choice is $\epsilon=0.2$. The minimum is at most the unclipped surrogate for every sample. This comparison concerns two estimates on the same data and gives no guarantee about future returns.

---

## <span style="font-size: 16px;">How the Clip Behaves Per Sample</span>

<span style="font-size: 14px;">The behavior depends on the sign of the advantage and the value of the ratio:</span>

* <span style="font-size: 14px;">**$A_t > 0$ (good action)**: increasing $r_t$ raises the objective, so the optimizer wants to make the action more likely. The clip caps the benefit at $r_t = 1+\epsilon$. Once $r_t > 1+\epsilon$, the clipped term $(1+\epsilon)A_t$ is the smaller one, its gradient with respect to $\theta$ is zero, and there is no further incentive to push the probability up.</span>
* **Negative advantage.** Decreasing $r_t$ helps until $r_t=1-\epsilon$. Below that threshold the smaller term is $(1-\epsilon)A_t$. Only this sample's surrogate gradient vanishes.

<span style="font-size: 14px;">A crucial asymmetry: the clipping only removes the incentive to move **further** in the already-favored direction. If a step overshoots, for instance $r_t$ becomes large while $A_t < 0$ (the policy moved the wrong way), the $\min$ deliberately leaves the unclipped term active so the gradient still pulls the policy back. The objective never clips away a corrective gradient, only a runaway one.</span>

---

## Why the policy can still move

With $A_t=-1$, $\epsilon=0.2$ and $r_t=100$, the two terms are $-100$ and $-1.2$. The minimum keeps $-100$, so a large increase in the probability of a poor action still incurs a penalty.

The surrogate therefore caps the favorable contribution but has no uniform lower bound over possible ratios for negative advantages. Even a sample on the flat branch can see its probability change through parameters shared with other samples.

Reusing a rollout for several epochs saves environment interactions. As the current policy moves away from the rollout policy, the batch becomes less representative. Monitoring their KL divergence can help decide when to collect new data.

---

## Worked Example ($T = 3$, $\epsilon = 0.2$)

<span style="font-size: 14px;">Suppose ratios $r = [1.1, 0.7, 1.3]$ and advantages $A = [2.0, -1.0, 1.5]$. The clip range is $[0.8, 1.2]$.</span>

<span style="font-size: 14px;">1. **$t=0$**: $r_0 A_0 = 1.1 \times 2.0 = 2.2$; clipped $r_0 = 1.1$ (inside range) so clipped term $= 2.2$. $\min(2.2, 2.2) = 2.2$.</span>

<span style="font-size: 14px;">2. **$t=1$**: $r_1 A_1 = 0.7 \times (-1.0) = -0.7$; clipped $r_1 = 0.8$ so clipped term $= 0.8 \times (-1.0) = -0.8$. $\min(-0.7, -0.8) = -0.8$.</span>

<span style="font-size: 14px;">3. **$t=2$**: $r_2 A_2 = 1.3 \times 1.5 = 1.95$; clipped $r_2 = 1.2$ so clipped term $= 1.2 \times 1.5 = 1.8$. $\min(1.95, 1.8) = 1.8$.</span>

<span style="font-size: 14px;">4. **Average and negate**: surrogate mean $= (2.2 - 0.8 + 1.8)/3 = 1.0667$, so $L = -1.0667$.</span>

<span style="font-size: 14px;">At $t=1$ and $t=2$ the clip selected the more pessimistic value, removing the incentive to push those ratios further.</span>

---

## <span style="font-size: 16px;">The KL-Penalty Alternative</span>

<span style="font-size: 14px;">The PPO paper presents a second variant, **PPO with an adaptive KL penalty**, which adds a term $-\beta\, \text{KL}[\pi_{\theta_{\text{old}}} \| \pi_\theta]$ to the surrogate and adjusts $\beta$ up or down between updates to keep the measured KL near a target. This is closer in spirit to TRPO but uses a penalty rather than a hard constraint. The authors found the clipped objective generally performed as well or better while being simpler, so the clipped form became the default that people mean by "PPO".</span>

<span style="font-size: 14px;">In language-model fine-tuning (RLHF), the KL idea reappears in a different role: a KL penalty against a frozen reference policy is added to the reward to keep the fine-tuned model from drifting too far from the pretrained distribution. That KL is a reward-shaping term against a reference model, distinct from PPO's trust-region clipping against the data-collecting policy, though the two are often used together in the same training loop.</span>

---

## <span style="font-size: 16px;">Hyperparameters and Practical Notes</span>

* <span style="font-size: 14px;">**Clip $\epsilon$**: typically $0.1$ to $0.3$, with $0.2$ the common default. Smaller $\epsilon$ means more conservative updates and slower but steadier learning; larger $\epsilon$ allows bigger steps at the risk of instability.</span>
* <span style="font-size: 14px;">**Epochs per batch**: usually $3$ to $10$ passes over each collected batch. More epochs extract more learning per sample but push $\pi_\theta$ further from $\pi_{\theta_{\text{old}}}$, increasing how often clipping activates.</span>
* <span style="font-size: 14px;">**Early stopping on KL**: many implementations monitor the mean KL between old and new policies and stop the epoch loop if it exceeds a threshold, an extra safeguard layered on top of clipping.</span>

<span style="font-size: 14px;">A common diagnostic is the **clip fraction**, the proportion of samples whose ratio left $[1-\epsilon, 1+\epsilon]$. A very high clip fraction signals that the policy is moving too aggressively per batch, suggesting fewer epochs or a smaller learning rate.</span>

---

## <span style="font-size: 16px;">The Full PPO Objective</span>

<span style="font-size: 14px;">In practice PPO optimizes the clipped surrogate together with a value loss and an entropy bonus, exactly as in A2C:</span>

$$
L = L^{CLIP} - c_v\, L^{VF} + c_e\, \bar{H}
$$

<span style="font-size: 14px;">where $L^{VF} = (V_\phi(s_t) - G_t)^2$ trains the critic and $\bar{H}$ is the policy entropy. The advantages $A_t$ are computed with **GAE** and usually normalized to zero mean and unit variance over the batch. Many implementations also clip the value loss with a similar mechanism. The clipped policy term is the only piece unique to PPO; the rest is shared with the broader actor-critic family.</span>

<span style="font-size: 14px;">The signs in this combined form follow from the original maximization convention used in the paper, where $L^{CLIP}$ and $\bar{H}$ are maximized and $L^{VF}$ is minimized. When recast as a single minimized loss for an optimizer, the policy and entropy terms flip sign, as in the per-batch loss formula above. The two conventions describe the identical algorithm; only the overall sign of the scalar differs, which is a frequent source of confusion when comparing implementations.</span>

Multiplying all supplied advantages by ten also multiplies the surrogate and its gradient by ten. For a batch with nonzero spread, subtracting the mean and dividing by the standard deviation makes the scale more consistent across batches. Centering can change signs and therefore which samples clip. This exercise uses the supplied advantages unchanged.

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Forgetting that the ratio is recomputed each epoch.** $\pi_{\theta_{\text{old}}}$ is fixed at the start of the update phase, but $\pi_\theta$ changes every step, so $r_t$ must be recomputed from the current parameters. Caching $r_t = 1$ from the first epoch silently disables clipping after the first step.</span>
* <span style="font-size: 14px;">**Detaching the wrong policy.** Only $\log\pi_{\theta_{\text{old}}}$ is a constant; gradients must flow through $\log\pi_\theta$ inside the ratio. Detaching the new policy zeros the gradient, while leaving the old policy attached corrupts the importance correction.</span>
* **Taking the maximum.** For a negative advantage and a large ratio, the maximum selects the flat branch and hides the penalty for increasing the probability of a poor action.
* <span style="font-size: 14px;">**Clipping the loss instead of the ratio.** The clip is applied to $r_t$ before multiplying by $A_t$, and the $\min$ is taken on the resulting products. Clipping the final per-sample loss values directly produces a different, incorrect objective with the wrong gradient behavior.</span>

---