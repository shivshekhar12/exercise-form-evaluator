# CS 462 Deep Learning — Course Notes (Rutgers, Fall 2026)

Instructor: Chengzhi Mao · Fridays 12:10–3:10, LSH-A143
Source material: the 9 lecture PDFs + syllabus in this folder (lectures 01–08, through Attention/GPT and Optimization).

**Purpose of this file:** (1) make sure the final project uses methods actually taught in class (we can also use our own external knowledge including yours), and
(2) serve as an exam study sheet. Many slide equations were images, so formulas were written out from
the standard (D2L-style) forms the slides follow. Anything marked *(not yet covered)* is a
preview from the syllabus. Check it against the slides once they're posted.

---

## 0. Course logistics and grading

| Item | Detail |
|---|---|
| Grade | **Project 50 pts + Final exam 50 pts**, no midterm |
| Project presentations | **Week 12: Fri Nov 20** and **Week 13: Wed Nov 25** (Wednesday runs on a Friday schedule) |
| Project artifact due | Before *your assigned* presentation slot |
| Final exam | **Fri Dec 4, 12:10–3:10**, handwritten, closed book, no electronics. Conceptual questions, calculations, **tensor shapes**, diagrams, pseudocode |
| AI policy | AI coding tools (Claude Code/Codex) are permitted *and expected*. **Disclose material use**, verify all output, and never submit anything you can't explain. No AI on the exam |

### Project rubric (50 pts, individual)
| Criterion | Pts | What they want to see |
|---|---|---|
| Technical depth | 15 | Appropriate DL / generative methods, **implemented and explained correctly** |
| Evaluation & reproducibility | 10 | Clear setup, sensible metrics/comparisons, **runnable code**, **honest limitations** |
| Novelty & demonstration | 10 | Interesting question, extension, **failure analysis, or visualization** beyond copying a tutorial |
| Presentation & understanding | 15 | Focused live explanation and convincing answers to questions about **design and code** |

Project brief: *"Build a deep learning system or experiment with a visible demo, evidence-based
evaluation, and a concise explanation of what was learned."*

### Learning outcomes (what the project and exam test)
1. Translate a problem into **data, parameters, model, loss, evaluation plan**.
2. Trace forward/backward through linear models, MLPs, CNNs, RNNs, transformers.
3. Read and debug a compact **PyTorch training pipeline**: tensor shapes, optimization behavior.
4. Explain self-attention, causal LM, GPT structure.
5. Compare diffusion, VAE, GAN objectives, strengths, and failure modes.
6. Design, implement, evaluate, and present an individual DL project.

### Weekly schedule
| Wk | Date | Topic | In-class demo |
|---|---|---|---|
| 1 | Sep 4 | ML basics | First classifier; train/val/test splits; error sources |
| 2 | Sep 11 | Linear NNs | Vectorized linear + softmax; logits → CE → one gradient step |
| 3 | Sep 18 | MLPs | Linear → MLP; shapes and gradients; under/overfitting |
| 4 | Sep 25 | CNNs | Image classifier; visualize filters, feature maps, padding/stride/pooling |
| 5 | Oct 2 | Modern CNNs | Plain vs residual; transfer learning; diagnosing training |
| 6 | Oct 9 | RNNs | Small sequence model; unroll in time; vanishing/exploding grads |
| 7 | Oct 16 | Attention & transformers | Attention by hand and in code; transformer block + positions |
| 8 | Oct 23 | LMs & GPT | Tiny next-token model; tokens, causal attention, decoding |
| 9 | Oct 30 | Diffusion *(not yet covered)* | Small DDPM: forward noising, noise-prediction loss, sampling |
| 10 | Nov 6 | VAE & GAN *(not yet covered)* | Reconstructions vs samples; reparameterization, ELBO, GAN failure modes |
| 11 | Nov 13 | Exam review | |
| 12–13 | Nov 20 / 25 | **Project presentations** | |
| 14 | Dec 4 | **Final exam** | |

Optimization (lecture 08) is not its own week in the syllabus but was covered in the slides.

---

## 1. ML Basics (Lecture 01)

**The professor's framework, which he repeats in nearly every lecture. Organize the project around it.**
- **Data:** (x, y) pairs (supervised), x only (unsupervised), (x₁…x_T) (sequential)
- **Model:** polynomial, logistic regression, neural nets…
- **Objective:** MSE, maximum likelihood, posterior inference, MAP
- **Learning algorithm:** closed form, gradient descent/backprop, MCMC, variational inference
  - **Regularization:** L1/L2, weight decay, dropout, batch norm

Training: `learned_model ← learning_algorithm(objective, initial_model, training_data)`
Inference: `predicted_output ← learned_model(test_input)`

**AI vs ML vs DL:** search (BFS/DFS/A*) counts as AI but not ML. Decision trees, Bayes nets, and KNN count as ML but not DL.

**Datasets**
- Train / **validation** (held-out, dev set, used for hyperparameters) / **test** (touched *once*, at the end)
- *Using test data for training or hyperparameter search is a "severe violation."*
- **K-fold CV:** split the non-test data into K folds and rotate the validation fold. K = N is LOOCV, which is too costly for big data.

**Problem types:** supervised (classification: categorical y; regression: real y), unsupervised,
reinforcement (delayed reward), **self-supervised** (predict the future or masked parts), semi-supervised.

**Generalization**
- Generalization = performance on the **test** set. Memorization gives perfect train error and poor test error.
- **Overfitting:** train error ≪ test error. Caused by high capacity (more params → more flexible).
- **Underfitting:** there's still room to improve by using a bigger model or training longer.
- Diagnose by plotting **train vs validation error** over iterations.
- Fixes for overfitting: limit the number of params, limit the weight range (L2), dropout, **more data**.
- Example: polynomial curve fitting. Degree M=9 overfits on small N but is fine on large N.

**Nonparametric methods**
- **k-NN:** majority vote of the k nearest neighbors. Instance-based; k=1 gives a Voronoi diagram.
- **Curse of dimensionality:** volume grows exponentially with dimension, so k-NN needs exponentially more data.
- **Kernel density estimation:** p(x) = (1/N) Σₙ (1/hᴰ) K((x − xₙ)/h). A Gaussian kernel fixes Parzen-window discontinuities.
- **K-means:** initialize, then alternate assignment and center-update steps. The GMM version uses soft assignments.

**No Free Lunch:** averaged over all problems, all algorithms tie. You need an **inductive bias** that fits the task
(e.g., CNNs suit images but not categorical features). Occam's razor is the classic inductive bias.

---

## 2. Linear Neural Networks (Lecture 02)

### Linear regression
- Model: ŷ = **Xw** + b (X is n×d, w is d)
- Squared loss: l⁽ⁱ⁾ = ½(ŷ⁽ⁱ⁾ − y⁽ⁱ⁾)². MSE: L = (1/n) Σ l⁽ⁱ⁾
- **Closed form** (convex quadratic): **w\* = (XᵀX)⁻¹Xᵀy**
- **Gradient descent:** w ← w − η ∇L. Like a ball rolling downhill. In non-convex problems it finds only a *local* min.
- **Minibatch SGD:** w ← w − (η/|B|) Σ_{i∈B} ∇l⁽ⁱ⁾. The gradient is an **unbiased** estimate under uniform sampling, so it gives the same solution in expectation. Different runs can land in different solutions.

### Probabilistic view
- Want **p(y|x)** rather than a point prediction y = f(x), because decisions have asymmetric costs (51% vs 49% on a cancer call).
- Assume y = wᵀx + b + ε with ε ~ N(0, σ²). Then
  −log p(y|X) = Σᵢ [½ log(2πσ²) + (y⁽ⁱ⁾ − wᵀx⁽ⁱ⁾ − b)² / (2σ²)]
- **Minimizing MSE = MLE under additive Gaussian noise.** (Likely exam question.)

### Softmax classification
- Labels are **one-hot** vectors: cat=(1,0,0), chicken=(0,1,0), dog=(0,0,1)
- Logits o = Wx + b, then **ŷⱼ = exp(oⱼ) / Σₖ exp(oₖ)** (nonnegative, sums to 1). Predict argmax.
- The output is a **categorical distribution**: P(y) = Πⱼ ŷⱼ^{yⱼ}
- **Cross-entropy:** l(y, ŷ) = −Σⱼ yⱼ log ŷⱼ. This is the MLE objective for classification.
- **Gradient:** ∂l/∂oⱼ = softmax(o)ⱼ − yⱼ = **q − p** (prediction minus truth)
- NN view: linear regression is a single-layer, fully connected network.

### Why cross-entropy? (supplementary deck)
1. **Surprise** = −log p. Certain events give 0, rare events give a lot, independent surprises add.
2. **Entropy** H(p) = Σ p(x)(−log p(x)) = average surprise = shortest possible code length. A fair coin is 1 bit; p=0.99 is 0.08 bits.
3. **Cross-entropy** H(p,q) = Σ p(x)(−log q(x)) = surprise when reality is p but you believe q.
   Gibbs' inequality: H(p,q) ≥ H(p), with equality iff q = p.
4. **H(p,q) = H(p) + KL(p‖q).** H(p) is fixed by the data, so minimizing CE ⇔ minimizing KL.
- With a one-hot target: **Loss = −log q(true class)**. q=0.99 gives 0.01, q=0.5 gives 0.69, q=0.001 gives 6.9, q→0 gives ∞.
- Engineering bonus: with softmax, the gradient is q − p, which doesn't saturate (unlike MSE on probabilities).

---

## 3. Multilayer Perceptrons (Lecture 03)

- Hidden layer = linear map + **nonlinear activation**. Without the nonlinearity, stacked linear layers collapse into one linear layer.
- **Slide convention: column-major, with features as rows.** X ∈ ℝ^{d×N}.
  H = σ(W₁X + b₁), O = W₂H + b₂, Ŷ = softmax(O)
  Slide example: d=4 inputs, 5 hidden units, so W₁ is 5×4, X is 4×N, H is 5×N.
  *(PyTorch `nn.Linear` uses the row-major convention: X is N×d, Y = XWᵀ + b.)*
- Hyperparameters: depth, width, activation, optimizer, regularization.
- Terms: weights, layer, depth, hidden unit/neuron, width, activation.

### Backprop
- **Computational graph** = a DAG from the input to the loss. Example from the slides: J = (y − W₂φ(W₁x))² + λ(‖W₁‖² + ‖W₂‖²)
- Forward pass computes the loss. Backward pass applies the **chain rule** from the loss back toward the inputs. Then W ← W − η ∂J/∂W.
- **Worked example:** f = (a+b)(b+c), with a=−1, b=3, c=4. Let x = a+b = 2 and y = b+c = 7, so f = 14.
  ∂f/∂x = y = 7, ∂f/∂y = x = 2, which gives **∂f/∂a = 7, ∂f/∂b = 7+2 = 9, ∂f/∂c = 2**. (b feeds two paths, so its gradients **sum**.)

### Vanishing and exploding gradients
- The gradient is a **product of many Jacobians**. Eigenvalues > 1 make it explode; eigenvalues < 1 make it vanish.
- **Sigmoid** σ(x) = 1/(1+e⁻ˣ) has σ' = σ(1−σ) ≤ **0.25**, which is near 0 outside about [−5, 5]. That makes gradients vanish.
- **tanh** ∈ [−1, 1], tanh' = 1 − tanh², and **tanh(x) = 2σ(2x) − 1**
- **ReLU** = max(0, x). Its derivative is 0 or 1 (use 0 at x=0). It passes gradients through cleanly and is the default for MLPs/CNNs. Variants: Leaky ReLU, GELU, SiLU.

### Initialization
- **Xavier/Glorot:** W ~ U[−√(6/(n_in+n_out)), +√(6/(n_in+n_out))], which keeps activation and gradient variance stable.
  Example: n_in=200, n_out=100 gives a bound of √(6/300) ≈ 0.141.

### Regularization
- **Weight decay (L2):** L + (λ/2)‖w‖²
- **Dropout:** h' = 0 with probability p, otherwise h/(1−p), so **E[h'] = h**. This approximates averaging many sub-networks. **Only active during training** (`model.train()` vs `model.eval()`).
- In-class MNIST demo: improve an MLP with depth, activations (sigmoid/ReLU/SiLU), dropout, and BatchNorm.

---

## 4. CNNs (Lecture 04)

- **Vision principles:** translation **invariance** (the same response wherever the object is) and **locality** (look nearby).
- MLP on images: h[i,j] = Σ_{k,l} W[i,j,k,l] x[k,l], which uses different weights at every location.
  Weight sharing gives h[i,j] = Σ_{a,b} V[a,b] x[i+a, j+b], which is **convolution**.
  Locality sets V[a,b] = 0 when |a|, |b| > Δ. V is the **kernel/filter** and h is the **feature map**.
- **Inductive biases:** translation-invariant, local features. When the bias matches reality, the model is sample-efficient.
- **Receptive field:** the part of the input a unit sees. For an MLP it's the whole input.

### Shape arithmetic (exam-critical)
- **Output size = ⌊(n + 2p − k) / s⌋ + 1** for input n, kernel k, padding p per side, stride s
- **Same padding** keeps the size. **Valid** means no padding.
  Example: a 5×5 input with a 2×2 kernel at stride 1 gives 4×4 (valid). With same padding, the input becomes 6×6 and the output 5×5.
- **Multi-channel input** cᵢ: the kernel is cᵢ × k_h × k_w, and you sum over channels.
- **Multi-channel output** c_o: the kernel tensor is **c_o × cᵢ × k_h × k_w**. Params = c_o·cᵢ·k_h·k_w + c_o (bias).
  - Slide Q1: a 2×2 kernel with 2 input and 4 output channels gives V of shape **4×2×2×2** (32 weights).
  - Slide Q2: a 3×3×2 input with that kernel gives output **4×2×2**.
- **1×1 conv** = a fully connected layer applied per pixel across channels with shared weights. It changes the channel count and loses neighborhood info.
- **Pooling:** max (works better in practice, suppresses noise) or average. It shrinks feature maps, gives local translation invariance, and has **no params**.

### LeNet (recap from Lecture 05)
Input 28×28 → 6 conv 5×5 (pad 2) gives **6×28×28** → 2×2 pool (stride 2) gives **6×14×14** → 16 conv 5×5 (pad 0) gives **16×10×10**
→ 2×2 pool gives **16×5×5** → flatten to **400** → dense layers.

- Learned filters form a **hierarchy**: edges → textures → parts → objects (Distill "Circuits" on InceptionV1).
- History: Hubel & Wiesel (~1950s), Fukushima's Neocognitron (1980), LeCun with backprop (1989), AlexNet (2012, GPUs + ReLU).

---

## 5. Modern CNNs (Lecture 05)

| Net | Key idea |
|---|---|
| **AlexNet** | Deeper (5 conv + 3 dense), ReLU, large early kernels for bigger receptive fields, **dropout + data augmentation** (flip, crop, color). Learned features beat hand-designed ones on ImageNet |
| **VGG** | Repeated **blocks** (conv… → maxpool). Deep, narrow 3×3 convs beat fewer wide ones |
| **NiN** | 1×1 convs act as a per-pixel MLP. **No dense layers**: the last block has #channels = #classes, then **global average pooling** (C×H×W → C). Far fewer params |
| **GoogLeNet/Inception** | **Parallel paths** (1×1, 3×3, 5×5, pool), padded to the same size and **concatenated**. 1×1 convs reduce channels first |
| **ResNet** | **y = f(x) + x**. The layer only learns a *residual*, and the identity is easy to represent, so nested function classes mean more depth never hurts. Use a 1×1 conv on the shortcut if shapes change |
| **DenseNet** | **Concatenate** instead of adding: x → [x, f₁(x), f₂([x, f₁(x)]), …]. Small growth rate (e.g. 32). Transition layers use 1×1 conv + pool |

### Batch Normalization
- Motivation: features on different scales need different learning rates. Standardizing the input helps, so why not the hidden layers too?
- Per batch B: μ_B = mean, σ²_B = var, x̂ = (x − μ_B)/√(σ²_B + ε), **y = γx̂ + β** (γ and β are learnable)
- Placement: **after the linear/conv layer, before the nonlinearity.** In CNNs it's per-channel (statistics over N, H, W) with per-channel γ and β.
- **At test time** it uses running (moving-average) mean/var from training, so **`model.eval()` matters.**
- It speeds convergence and, together with residual connections, makes 100+ layer nets trainable. "Internal covariate shift" was the original explanation, but later analysis disputes it.

### Other ops
- **Transposed convolution** (not "deconvolution") upsamples. Output = (n−1)·s − 2p + k.
  Example: 2×2 input, 3×3 kernel, stride 2 gives **5×5**. With stride 1 it gives **4×4**. Used in decoders (autoencoders, style transfer, and later VAEs/diffusion U-Nets).
- **Dilated convolution** inserts gaps, so the effective kernel is k + (k−1)(d−1). It grows the receptive field cheaply, especially when stacked.
- **MLP-Mixer** ("CNN may be unnecessary," arXiv 2105.01601). Losses beyond CE include metric learning and self-supervision (e.g., face recognition).
- **Transfer learning** (week 5 demo): fine-tune a pretrained backbone and replace the head.

---

## 6. RNNs (Lecture 06)

### Sequence modeling
- p(x₁…x_T) = Π p(x_t | x_{t−1}, …, x₁). The variable-length history is the problem.
- **Autoregressive:** keep only the last τ inputs (**Markov condition**, first-order when τ=1). **n-gram** LM: uni-gram (τ=0), bi-gram (τ=1), tri-gram (τ=2).
- **Latent autoregressive:** a hidden state hₜ summarizes the past, so p(xₜ | hₜ₋₁) and hₜ = g(hₜ₋₁, xₜ). This is what an **RNN** does.
- **Stationarity:** the dynamics don't change over time, even though the values do.

### Vanilla RNN
- **Hₜ = φ(XₜW_xh + Hₜ₋₁W_hh + b_h)**, **Oₜ = HₜW_hq + b_q**. **Weights are shared across time steps.**
- LM training uses **teacher forcing** (feed the true previous token). Inference feeds back the model's own sample.
- **Perplexity = exp(−(1/n) Σₜ log p(xₜ | x₍<ₜ₎))**. Lower is better. It's length-normalized, so documents of different lengths are comparable. Perplexity 1 is perfect, and a uniform model over V tokens scores V.
- Tokens are one-hot encoded (vocab size N), and later learned embeddings.

### Training difficulties
- **Forward explosion:** ReLU is unbounded, so RNNs use tanh/sigmoid.
- **Backward vanishing/exploding:** ∂hₜ/∂hₖ is a product of (diag(g')·W_hh) terms. If the largest eigenvalue of W_hh exceeds 1/λ (λ = sup g'), gradients likely explode; below it, they vanish (Pascanu et al. 2013).
- **Fixes:** exploding gradients → **gradient clipping**, g ← min(1, θ/‖g‖)·g. Vanishing gradients → **gated RNNs (LSTM/GRU)**.
- **Truncated BPTT** for very long sequences.

### LSTM
- Gates (σ): **Iₜ, Fₜ, Oₜ = σ(XₜW_x· + Hₜ₋₁W_h· + b·)**
- Candidate: **C̃ₜ = tanh(XₜW_xc + Hₜ₋₁W_hc + b_c)**
- Cell: **Cₜ = Fₜ ⊙ Cₜ₋₁ + Iₜ ⊙ C̃ₜ** (an additive memory path)
- Hidden: **Hₜ = Oₜ ⊙ tanh(Cₜ)**. Only H is visible to the rest of the network.
- Inductive biases: long-term memory, skipping irrelevant inputs, resetting at boundaries.

### GRU (a simplified LSTM)
- **Rₜ, Zₜ = σ(…)** (reset and update gates)
- Candidate: **H̃ₜ = tanh(XₜW_xh + (Rₜ ⊙ Hₜ₋₁)W_hh + b_h)**
- **Hₜ = Zₜ ⊙ Hₜ₋₁ + (1 − Zₜ) ⊙ H̃ₜ**. This linear update is a **shortcut through time**, so the gradient doesn't need the long product of W_hh terms. Z controls how strong the shortcut is.

### Architectures
Bidirectional RNNs (when the full sequence is available), deep/stacked RNNs, **encoder–decoder / seq2seq**
(machine translation), and **ConvLSTM** (precipitation nowcasting, where convolutions replace matmuls).

---

## 7. Attention, Transformers, BERT, GPT (Lecture 07)

### Attention = differentiable lookup
- Memory of (kᵢ, vᵢ) pairs plus a query q. Scores aᵢ = α(q, kᵢ), then b = softmax(a), then **output = Σ bᵢvᵢ** (same shape as v).
- **Scaled dot-product:** α(q,k) = qᵀk/√d. **Attention(Q,K,V) = softmax(QKᵀ/√d)·V**
  **Shapes:** Q is n×d, K is m×d, V is m×v, so QKᵀ is **n×m** and the output is **n×v**.
  Dividing by √d keeps the dot products' variance from growing with d.
- **Additive/MLP attention** (for different dims): α(k,q) = wᵥᵀ tanh(W_k k + W_q q)
- **Seq2seq attention:** the decoder state s_{i−1} is the query and encoder states are the keys/values, giving context cᵢ. **Img2Seq** captioning attends over a 14×14×D feature map.

### Self-attention
- Comparison: CNNs parallelize but can't handle variable-length dependencies. RNNs handle long range but are sequential. **Self-attention parallelizes and handles long range.**
- Each token xₜ gives qₜ = xₜW_Q, kₜ = xₜW_K, vₜ = xₜW_V. Matrix form: **Q = XW_Q, K = XW_K, V = XW_V**.
- **Multi-head:** h heads with separate W_Q, W_K, W_V. Concatenate them, then project with W_O. Different heads can attend to different things.
- **Permutation equivariance** (slide question): with no positional encoding, shuffling the input order **shuffles the output the same way**. Attention treats its input as a set.

### Positional encoding
- X is L×D, and the layer adds P: output **X + P**.
- Sinusoidal: P[i, 2j] = sin(i·ωⱼ), P[i, 2j+1] = cos(i·ωⱼ), with **ωⱼ = 1/10000^{2j/d}**. High dims rotate slowly and low dims rotate fast, like a binary counter.
- Issues: extrapolation to longer sequences, feature confusion. Alternatives: **NoPE**, **RoPE** (rotary, which rotates q and k by position), and learnable absolute embeddings.

### Transformer
- Encoder–decoder that replaces RNNs. A block is **multi-head attention → Add & LayerNorm → FFN → Add & LayerNorm**.
- **Encoder–decoder (cross) attention:** K and V come from the top encoder layer, Q from the decoder.
- **Causal (masked) self-attention in the decoder:** set scores to **−∞ above the diagonal** before the softmax, so token t sees only ≤ t. This makes **training parallel** even though generation is sequential.

### Word embeddings
- One-hot vectors can't express similarity. Dense vectors can (cosine similarity). word2vec: **skip-gram** (predict context) and **CBOW** (predict the masked center word). king − man + woman ≈ queen.

### BERT (encoder-only, 2018)
- Pretrain on unlabeled text, then **fine-tune** on small labeled data.
- **MLM:** mask 15% of tokens and predict them (bidirectional context). **NSP:** is B the next sentence after A? Binary, predicted from **[CLS]**.
- Input = token + segment + position embeddings, using [CLS] and [SEP] tokens. Per-token features can come from any encoder layer.

### GPT (decoder-only, next-token prediction)
- GPT-2 was trained on 40 GB of text. "Efficient next-token prediction" is the biggest breakthrough in modern AI so far.
- **Training:** one forward and backward pass computes the next-token loss for **all positions at once** (causal mask).
- **Inference:** **prefill** the prompt in one pass, then **one forward pass per new token**. A **KV cache** stores past K and V so they aren't recomputed.
- **Training packing:** concatenate short sequences to fill a fixed length and avoid wasting padding.
- Efficiency papers: FlashAttention (IO-aware tiling), PagedAttention/vLLM (KV-cache paging), speculative decoding.
- **Vision Transformer (ViT):** split the image into patches, embed them as tokens, and run a transformer encoder.
- Week 8 demo: tiny next-token model covering tokenization, causal mask, and decoding (greedy, temperature, top-k).

---

## 8. Optimization (Lecture 08)

- **Expected risk** min_θ E_{x,y}[ℓ(y, f_θ(x))] is the real goal, but we can only compute the **empirical risk** (1/N) Σ ℓ(yᵢ, f_θ(xᵢ)).
- Challenges: **local minima, saddle points, flat regions (vanishing gradients), cliffs (exploding gradients), ill-conditioning**.
- Learning rate: too small is slow, too large diverges or oscillates.

| Method | Update | Notes |
|---|---|---|
| SGD | θ ← θ − ε g | |
| **Momentum** | v ← αv − εg; θ ← θ + v | Exponentially decaying average of past gradients. α ∈ {0.5, 0.9, 0.99}. Fixes poor Hessian conditioning and gradient noise |
| **AdaGrad** | r ← r + g⊙g; θ ← θ − ε/(δ + √r) ⊙ g | Per-coordinate learning rates. r only grows, so the LR decays too early. Good for convex problems, bad for non-convex |
| **RMSProp** | r ← ρr + (1−ρ)g⊙g; θ ← θ − ε/√(δ + r) ⊙ g | Leaky average. A go-to choice for NNs |
| **Adam** | s ← ρ₁s + (1−ρ₁)g; r ← ρ₂r + (1−ρ₂)g⊙g; ŝ = s/(1−ρ₁ᵗ), r̂ = r/(1−ρ₂ᵗ); θ ← θ − ε ŝ/(√r̂ + δ) | RMSProp + momentum + **bias correction**. Defaults ρ₁=0.9, ρ₂=0.999 |

Summary table from the slides (coordinate-wise adaptivity / moving average / momentum):
SGD ✗✗✗ · Momentum ✗✗✓ · AdaGrad ✓✗✗ · RMSProp ✓✓✗ · **Adam ✓✓✓**

**LR schedules:** the schedule matters about as much as the optimizer.
- Factor: η ← max(η_min, η·α)
- Multi-factor (step): piecewise constant, decayed every few epochs
- **Cosine:** ηₜ = η_T + (η₀ − η_T)/2 · (1 + cos(πt/T)). Gentle early on, so the optimizer can keep exploring.
- Cyclical LR, plus warmup

---

## 9. Diffusion (Week 9) *(not yet covered; preview to check against the slides)*
- **Forward process:** gradually add Gaussian noise. q(xₜ | x₀) = N(√ᾱₜ x₀, (1−ᾱₜ)I), so **xₜ = √ᾱₜ x₀ + √(1−ᾱₜ) ε**
- **Objective (DDPM):** predict the noise, **L = E‖ε − ε_θ(xₜ, t)‖²**. The network is usually a small U-Net with a time embedding.
- **Sampling:** start from x_T ~ N(0, I) and iteratively denoise for t = T…1.

## 10. VAE & GAN (Week 10) *(not yet covered; preview to check against the slides)*
- **VAE:** encoder q(z|x) = N(μ, σ²), decoder p(x|z).
  **ELBO = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))**. **Reparameterization:** z = μ + σ ⊙ ε with ε ~ N(0, I), so gradients can flow through the sampling step. Samples tend to be blurry.
- **GAN:** min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]. Samples are sharp, but training is unstable and prone to **mode collapse**.
- **Comparison:** diffusion gives high quality but samples slowly. VAEs are fast with a meaningful latent space but blurry. GANs are sharp and fast but hard to train.

---

## 11. Project alignment checklist

Use this to keep the project inside what the course actually covers:

- [ ] Frame it explicitly as **Data / Model / Objective / Algorithm** (the professor's framework)
- [ ] **Train / val / test split**. Choose hyperparameters on val only; test once.
- [ ] Plot **train vs val curves** and explicitly diagnose under/overfitting
- [ ] Model built from course components: MLP, CNN (conv/pool/BN/residual), RNN/LSTM/GRU, attention/transformer, and diffusion/VAE/GAN once covered
- [ ] Use a loss we derived in class (CE = MLE for classification, MSE = Gaussian MLE, noise-prediction MSE for diffusion, ELBO for a VAE)
- [ ] Use an optimizer we covered (SGD + momentum or Adam) and a schedule (cosine/step)
- [ ] Regularization we covered: weight decay, dropout, BN, data augmentation
- [ ] **A comparison or ablation**, e.g., plain vs residual, with vs without BN/dropout, RNN vs LSTM vs transformer, sinusoidal vs learned vs RoPE positions
- [ ] **Failure analysis or visualization** (worth 10 rubric points): filters/feature maps, attention maps, gradient norms over depth/time, confusion matrix, generated samples
- [ ] **Tensor shapes documented** at every layer (also exam practice)
- [ ] Runnable code with fixed seeds, **honest limitations**, and an AI-use disclosure
- [ ] Be ready to explain *every* line live (15 rubric points for presentation and Q&A)

---

## 12. Project map: Exercise form evaluator → lectures

Project: classify 7 exercises (push-up, squat, bicep curl, tricep extension, bent-over row, standing side bend ("abs"), shoulder press) from pose keypoints across unseen people and views, and check squat form with feedback on EC3D (scope set 2026-11-09: exercise recognition is the main result; Mendeley's good/bad labels are the failure-analysis contrast; details in `CLAUDE.md` and `plan.md`).

| Project piece | Lecture / section | Be able to explain |
|---|---|---|
| Data / Model / Objective / Algorithm framing | §1 | The four-part structure, applied to our task |
| Subject-wise train/val/test split | §1 | Why a random split leaks; why test is used once |
| Baselines and ablations | §1 (No Free Lunch, inductive bias) | Why different architectures suit different data |
| Softmax + cross-entropy loss | §2 | CE = MLE; gradient = q − p; why −log q(true class) |
| Logistic regression on angle statistics (baseline) | §2 | Softmax regression = a linear layer + CE; why standardize features with train statistics |
| MLP baseline on pooled keypoints | §3 | Shapes, ReLU, dropout, weight decay, Xavier init |
| GRU / LSTM over the keypoint sequence | §6 | Hidden state, gates, why gating helps vanishing gradients, gradient clipping |
| Transformer encoder + positional encoding | §7 | Q/K/V, softmax(QKᵀ/√d)V shapes, multi-head, why position info must be added |
| Optimizer and LR schedule | §8 | Adam = RMSProp + momentum + bias correction; cosine schedule |
| Augmentation (mirror, jitter, time-stretch) | §3, §5 (regularization, data augmentation) | Why it reduces overfitting on small data |
| Overfitting diagnosis (train vs val curves) | §1 | Reading the curves, what to change |

Things **outside** the lectures. Label as extensions and don't over-claim:
- MediaPipe Pose (a pretrained CNN-based estimator we use as a fixed tool; we do not train it)
- Joint-angle rule baseline (hand-written geometry, not learned)
- Per-view / cross-view evaluation design
- Rep counter in the demo (a state machine on one joint angle, not learned)
- Leave-one-person-out evaluation on EC3D (cross-validation by person; lecture 1 covers k-fold CV)
- Feedback sentences from a predicted label + a measured angle (rule-based text, not learned)
- Pre-registered decision rule for Task B (val macro-F1 ≥ 0.70 over 3 seeds), standard experimental practice rather than lecture material

Exam angle: the same pieces are exam material (shapes, gradients, LSTM/attention calculations). Practice tracing
`(B, T, 33×3)` through the GRU and transformer by hand.
