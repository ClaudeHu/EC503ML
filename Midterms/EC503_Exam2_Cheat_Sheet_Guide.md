# EC 503 Exam 2 — How to Write Your 4 Sheets of Notes

**Allowed:** 4 letter-size sheets, both sides, **handwritten**. That is 8 sides of 8.5 × 11 in.
**Companion file:** `EC503_Exam2_Review_Notes.md`. References like "§4.4" point to sections there.

---

## 1. What the sheets are for

The exam will look like the analytic parts of HW 5–9: compute PCA by hand, decide whether a function is convex, take a gradient step, find the SVM for a few points, pick a kernel, run backprop on a small network, build a function out of ReLUs. The sheets should help you **carry out those procedures quickly and correctly**. You won't have time to learn anything from them during the exam.

Each topic on a sheet should have:
1. **Exact formulas**, including conditions, factors, and signs.
2. **Procedures**: 3–6 short steps that you can follow mechanically.
3. **One compressed worked example** from the HW for each procedure. This is your template.
4. **Common mistakes**, written in red.

**What earns its space**

| Priority | Put on the sheet | Examples |
|---|---|---|
| **A: must have** | formulas you'll plug numbers into; pseudocode; theorem hypotheses; conventions | the PCA solution, the softmax gradient, the SVM formula from the closest pair, KKT, backprop rules, the kernel-building rules |
| **B: compact** | worked templates; comparison tables; small sketches | the HW7.1 recipe, the HW9.1 numbers, OVR vs. AP, loss-vs-margin plot |
| **C: leave off** | full derivations (keep only the one-line key trick); dataset details from the computer problems; anything you already know cold | the eigenfaces figures, Iris numbers, plotting instructions |

---

## 2. How to split the 8 sides

New material gets about 85% of the space, matching the exam's emphasis.

| Side | Content | Review-note sections | Why this much space |
|---|---|---|---|
| **1** | Notation key, **PCA** | §0.3, §1 | HW5; easy to examine by hand |
| **2** | **Convexity and optimization** (GD, SGD, KKT) | §2 | HW6.1; also the theory behind §3, §4, and §7 |
| **3** | **Logistic-loss classification** | §3 | HW6.2 and HW6.3 |
| **4** | **SVM** (hard margin, soft margin, subgradients, SSGD) | §4 | HW7.1 geometry is very likely on the exam |
| **5** | **Multiclass** (OVR/AP) and **Kernels I** (the kernel trick, kernel rules) | §5, §6.1–6.4, §6.6 | HW7.2, HW8.1 |
| **6** | **Kernels II** (kernelized algorithms) and the per-sample update table | §6.5, §8.3 | HW8.2, HW8.3 |
| **7** | **Neural networks** (universal approximation, ReLU constructions, backprop, CNNs, training) | §7 | HW9.1 and HW9.2; arithmetic-heavy |
| **8** | **Exam 1 essentials**, method comparison, loss sketch, **list of common mistakes** | §8, §9, §10 | the syllabus is cumulative; this is your final check |

---

## 3. Layout (same on every side)

```text
┌──────────────────────────────────────────────────────────┐
│ S4 · SVM                              [index: A B C D E F] │  ← header strip: side number + topic
├─────────────────────────────┬────────────────────────────┤
│ A  Hyperplane facts         │ D  HW7.1 recipe            │
│    proj, dist, scaling      │    1 sketch hulls          │
├─────────────────────────────┤    2 closest pair          │
│ B  Margin / canonical form  │    3 w = 2(x+ − x−)/‖·‖²   │
│    1/‖w‖ vs 2/‖w‖           │    4 verify y f ≥ 1        │
├─────────────────────────────┼────────────────────────────┤
│ C  Hard-margin QP + geometry│ E  Soft margin + slack tbl │
│    + α / SV properties      │                            │
├─────────────────────────────┼────────────────────────────┤
│ F  Subgradients + SSGD      │ [sketch]   ┊ ⚠ mistakes    │
│                             │            ┊  (red)        │
└─────────────────────────────┴────────────────────────────┘
```

- **Two columns** with a light ruled line down the middle. Put every topic in a **lettered box with a title**.
- A **header strip** on each side (side number and topic, top right), so you can find a page by flipping.
- **Color code**, if you use colored pens:
  - **black**: formulas;
  - **blue**: conditions and assumptions ("if $\hat{S}$ invertible", "$s\le 1/L$", "separable");
  - **red**: common mistakes;
  - **green**: worked numbers.
- A **notation key** in the top corner of side 1 ($\hat{S}$ uses $1/n$; $\mathbf{x}^{\text{ext}}$; $C_n$; $\mathbb{K}$ is $n\times n$; $\boldsymbol{\Theta}$ is $(d+1)\times m$).
- **Handwriting size:** the smallest you can read **at arm's length without squinting**. Microscopic writing costs more time to decode than it saves.
- Leave about **5% blank** on every side for additions after practice runs.
- Write procedures as **arrows and numbered steps**, not sentences.
- Write a **matrix dimension** next to every matrix the first time it appears.

---

## 4. Side-by-side plan

Each side lists the **boxes** to write (with the compressed formula to copy), the **sketches** to draw, and what to **leave off**.

### Side 1 — Notation key and PCA (§0.3, §1)

| Box | What to write |
|---|---|
| A. Notation key | $\hat{\boldsymbol{\mu}}=\frac{1}{n}\mathbb{X}\mathbf{1}_n$; $\hat{S}=\frac{1}{n}\sum\mathbf{x}\mathbf{x}^\top-\hat{\boldsymbol{\mu}}\hat{\boldsymbol{\mu}}^\top$ (divide by $n$); $C_n=I-\frac{1}{n}\mathbf{1}\mathbf{1}^\top$; $\tilde{\mathbb{X}}=\mathbb{X}C_n$; $\mathbf{x}^{\text{ext}}=[\mathbf{x};1]$ |
| B. Solution | $W=V=U_k$, $\mathbf{a}=\hat{\boldsymbol{\mu}}$, $\mathbf{b}=-U_k^\top\hat{\boldsymbol{\mu}}$; encode $\hat{\mathbf{y}}=U_k^\top(\mathbf{x}-\hat{\boldsymbol{\mu}})$ with the **training** mean; decode $\hat{\boldsymbol{\mu}}+U_k\hat{\mathbf{y}}$ |
| C. Error and choosing $k$ | MSE $=\sum_{i\gt k}\lambda_i$; $\rho_k=\sum_{i\le k}\lambda_i/\sum_i\lambda_i$; scree elbow; $\tau\in\lbrace 0.90,0.95,0.99\rbrace$ |
| D. Properties | maximum variance / best subspace / decorrelated codes $\operatorname{diag}(\lambda)$; not unique ($Q$, $\mathbf{s}$, $\pm\mathbf{u}$, ties); rank $\le\min(n,d)$, really $n-1$ after centering |
| E. SVD, dual, uncentered | $\lambda_i=\sigma_i^2$ of $\tilde{\mathbb{X}}/\sqrt{n}$; dual: $\mathbf{u}_i=\tilde{\mathbb{X}}\mathbf{v}_i/\sqrt{\lambda_i}$ where $\lambda_i$ is an eigenvalue of $\tilde{\mathbb{X}}^\top\tilde{\mathbb{X}}$; eigenvalues of $\hat{S}$ are $\lambda_i/n$; uncentered PCA uses $\hat{R}$ |
| F. Hand-computation tools | the 2×2 eigen formula (§1.8); the orthogonal-outer-products trick $\alpha\mathbf{r}\mathbf{r}^\top+\beta\mathbf{s}\mathbf{s}^\top$ gives eigenvalues $\alpha\lVert\mathbf{r}\rVert^2$ and $\beta\lVert\mathbf{s}\rVert^2$; threshold-CCR: sort the projections, try every gap, try both orientations |
| G. Derivation key steps | best $\mathbf{a}$ centers the data → best $W=V$ (projection) → maximize $\operatorname{tr}(V^\top\hat{S}V)$ → fractional knapsack |

- **Sketch:** a scree plot with the elbow marked.
- **Leave off:** eigenfaces, the MNIST percentile grid, and the HW5 numbers beyond one line ("$k=105$ for 90%").

### Side 2 — Convexity and optimization (§2)

| Box | What to write |
|---|---|
| A. Definitions | the chord inequality; strict convexity; epigraph; convex hull as convex combinations; affine functions are convex but not strict |
| B. Tests | first order: $f(\mathbf{x})\ge f(\mathbf{c})+(\mathbf{x}-\mathbf{c})^\top\nabla f(\mathbf{c})$; Hessian $\succeq 0$; Hessian $\succ 0$ implies strict, but not conversely ($t^4$) |
| C. Rules + HW6.1 | $\alpha f$ with $\alpha\ge 0$; sums; max; nondecreasing convex ∘ convex; convex ∘ affine. Copy the HW6.1 six-row table: verdict plus a 3-word reason. Red note: "$g(\mathbf{a}^\top\mathbf{w})$ is never strict for $d\ge 2$" |
| D. Jensen | $f(E\mathbf{X})\le Ef(\mathbf{X})$; consequences $\ln x\le x-1$, AM–GM, KL $\ge 0$ |
| E. GD | update rule; fixed step too small or too large; line search zig-zags; bound $\lVert\boldsymbol{\Theta}^{(0)}-\boldsymbol{\Theta}^{\star}\rVert^2/(2st)$ when $s\le 1/L$ |
| F. SGD | $\nabla f_0+n\nabla f_J$ (**red: the factor $n$**); Robbins–Monro $\sum s_t=\infty$ and $\sum s_t^2\lt\infty$; $s_t=\alpha/(\beta+t)^{\gamma}$ with $\gamma\in(0.5,1]$; mini-batch has variance $\div b$ and cost $\times b$ |
| G. Constrained and KKT | Lagrangian; the dual function is always concave; weak duality (gap $\ge 0$); Slater; the four KKT conditions; mini example $\min x^2$ s.t. $x\ge 1$ gives $x=1$, $\lambda=2$ |

- **Sketches:** a chord above a convex graph and a tangent below it; GD zig-zagging on elliptical contours.
- **Leave off:** the proof of the convergence theorem.

### Side 3 — Logistic-loss classification (§3)

| Box | What to write |
|---|---|
| A. Model | $\hat{y}=\arg\max_\ell\boldsymbol{\theta}_\ell^\top\mathbf{x}^{\text{ext}}$; $\boldsymbol{\Theta}$ is $(d+1)\times m$; one line on criteria: CCR (ideal, hard) / LDA = SNR / logistic = NLL / SVM = margin |
| B. Softmax | $p(\ell\mid\mathbf{x})=e^{\eta_\ell}/\sum_k e^{\eta_k}$; Gaussian link $\mathbf{w}_y=S^{-1}\boldsymbol{\mu}_y$, $b_y=\ln p_y-\frac{1}{2}\boldsymbol{\mu}_y^\top S^{-1}\boldsymbol{\mu}_y$; temperature: $T\to 0$ gives argmax, $T\to\infty$ gives uniform |
| C. NLL | $\sum_j[\ln\sum_\ell e^{\boldsymbol{\theta}_\ell^\top\mathbf{x}_j}-\boldsymbol{\theta}_{y_j}^\top\mathbf{x}_j]$; **gradient** $\sum_j(p_\ell-\mathbf{1}(\ell=y_j))\mathbf{x}_j^{\text{ext}}$; NLL$/\ln 2\ge$ number of errors; convex (Hessian $\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$); not unique under a common shift $\boldsymbol{\theta}_\ell-\mathbf{a}$ |
| D. Binary form | $p(y\mid\mathbf{x})=1/(1+e^{-y\boldsymbol{\theta}^\top\mathbf{x}})$; loss $\ln(1+e^{-t})$; gradient $\sum-y_j\mathbf{x}_j/(1+e^{y_j\boldsymbol{\theta}^\top\mathbf{x}_j})$ |
| E. HW6.2 template | $\mathrm{NLL}(w)=\ln(1+e^{-5w})+\ln(1+e^{-3w})$; $w_1=4s$; $\hat{w}_{ML}=+\infty$ because the data are separable, hence regularize |
| F. Regularization | $g=\lambda\sum\lVert\boldsymbol{\theta}_\ell\rVert^2+\mathrm{NLL}$; gradient $2\lambda\boldsymbol{\theta}_\ell+\dots$; strictly convex, so a unique minimum; $b$ **is** regularized here |
| G. SGD loop | 4-line pseudocode with $v_k=2\lambda\boldsymbol{\theta}_k+n(p_k-\mathbf{1}(k=y_j))\mathbf{x}_j^{\text{ext}}$; CCR starts at $1/m$ when $\boldsymbol{\Theta}=0$ (all classes tie); clip $p$ at $10^{-10}$ |
| H. Zero-sum columns | $\mathbf{u}_t=(1-2\lambda s_t)\mathbf{u}_{t-1}$ because $\sum_k(p_k-\mathbf{1}_k)=0$ |

- **Red note:** NLL $\ge 0$. On separable data it only approaches 0, and $\lVert\boldsymbol{\theta}\rVert\to\infty$.

### Side 4 — SVM (§4)

| Box | What to write |
|---|---|
| A. Hyperplane | $\mathrm{Proj}=\mathbf{x}-\frac{\mathbf{w}^\top\mathbf{x}+b}{\lVert\mathbf{w}\rVert^2}\mathbf{w}$; distance $\lvert\mathbf{w}^\top\mathbf{x}+b\rvert/\lVert\mathbf{w}\rVert$; $(\mathbf{w},b)$ is the same hyperplane as $(\mathbf{w},b)/\gamma$; $\operatorname{sign}(0)=-1$ |
| B. Margin | canonical form $\min_j\lvert\mathbf{w}^\top\mathbf{x}_j+b\rvert=1$; margin $1/\lVert\mathbf{w}\rVert$; **the marginal hyperplanes are $2/\lVert\mathbf{w}\rVert$ apart** |
| C. Hard margin | $\min\frac{1}{2}\lVert\mathbf{w}\rVert^2$ s.t. $y_j(\mathbf{w}^\top\mathbf{x}_j+b)\ge 1$; $\mathbf{w}=2(\mathbf{x}_+-\mathbf{x}_-)/\lVert\mathbf{x}_+-\mathbf{x}_-\rVert^2$; $b=-\mathbf{w}^\top(\mathbf{x}_++\mathbf{x}_-)/2$; $\mathbf{w}=\sum\alpha_jy_j\mathbf{x}_j$ with $\alpha_j\ge 0$ and $\sum\alpha_jy_j=0$; SVs lie on the marginal hyperplanes; $\mathbf{w}$ is unique but the SVs may not be |
| D. HW7.1 recipe | sketch the hulls → project each vertex onto the other hull's segment (**clamp** to the segment) → closest pair → formula → verify $yf\ge 1$. Numbers: $\mathbf{x}_+=(1.5,1.5)$, $\mathbf{x}_-=(1,2)$, $\mathbf{w}=(2,-2)$, $b=1$, marginal hyperplanes $1/\sqrt{2}$ apart |
| E. Soft margin | the constrained form with $\xi_j$; the hinge form $\frac{1}{2}\lVert\mathbf{w}\rVert^2+C\sum\max(0,1-y_jf_j)$; penalty options ($C_+n_+=C_-n_-=nC/2$); the 4-row slack table (§4.5); large $C$ approaches the hard margin; $b$ may be non-unique; every outlier is an SV |
| F. Subgradient + SSGD | $\partial\mathrm{hinge}$ = $\lbrace -1\rbrace$, $[-1,0]$, $\lbrace 0\rbrace$; pseudocode $\mathbf{v}=[\mathbf{w};0]-nCy_j\mathbf{x}_j^{\text{ext}}\mathbf{1}(y_j\boldsymbol{\theta}^\top\mathbf{x}_j^{\text{ext}}\lt 1)$; **$b$ not regularized**; a subgradient step can increase the cost |
| G. Multiclass SVM | constraints $(\boldsymbol{\theta}_{y_j}-\boldsymbol{\theta}_\ell)^\top\mathbf{x}_j^{\text{ext}}\ge 1-\xi_j$ for all $\ell\neq y_j$ |

- **Sketch:** the decision line, the two dashed marginal lines, SVs circled, and one outlier with its slack $\xi_j/\lVert\mathbf{w}\rVert$ marked.

### Side 5 — Multiclass and Kernels I (§5, §6.1–6.4, §6.6)

| Box | What to write |
|---|---|
| A. OVR vs. AP | compact table: number of classifiers $m$ vs. $m(m-1)/2$; training data; scores vs. votes; imbalance and calibration vs. ties; training cost $O(mn^{\gamma})$ vs. $O(m^{2-\gamma}n^{\gamma})$; test cost $O(mc)$ vs. $O(m^2c)$; "AP is cheaper for SVMs ($\gamma\ge 2$)" |
| B. Why kernels | the circle example, linear in $\boldsymbol{\phi}=(x_1^2,x_2^2,x_1,x_2)$; three problems (choosing $\boldsymbol{\phi}$, computation, statistics) and the fix (parameters go from $d'$ to $n$, no explicit $\boldsymbol{\phi}$, works even for $d'=\infty$) |
| C. Representer theorem | the cost $\rho(\lVert\mathbf{w}\rVert^2)+\psi(\langle\mathbf{x}_j,\mathbf{w}\rangle)$ with $\rho$ nondecreasing implies $\mathbf{w}=\mathbb{X}\boldsymbol{\alpha}$; substitutions $\mathbb{X}^\top\mathbb{X}\to\mathbb{K}$ and $\mathbb{X}^\top\mathbf{x}\to\mathbb{K}_{\mathbf{x}}$; key trick: removing the component orthogonal to the span lowers $\rho$ and leaves $\psi$ unchanged |
| D. Kernels and validity | linear, polynomial, exponential, RBF; **valid ⇔ symmetric and every Gram matrix PSD**; quick invalidity tests: $K(\mathbf{u},\mathbf{u})\lt 0$, or a 2×2 Gram matrix with negative determinant |
| E. Building kernels | the 6-row table: $cK\to\sqrt{c}\boldsymbol{\phi}$; $g(\mathbf{u})g(\mathbf{v})K$; sum (stack); product (dimensions multiply); power series with $a_i\ge 0$; normalization. One line: RBF is the normalized exponential kernel |
| F. Explicit feature maps | quadratic for $d=2$: $(x_1^2,x_2^2,\sqrt{2}x_1x_2,\sqrt{2}x_1,\sqrt{2}x_2,1)$; product kernel: $x_1x_2$; dimension $\binom{d+L}{L}$ |
| G. HW8.1 table | 4 kernels × 2 datasets with ✓/✗; how to reason: write the ideal boundary as a polynomial and ask whether it is linear in $\boldsymbol{\phi}$ |

### Side 6 — Kernels II, the kernelized algorithms (§6.5, §8.3)

| Box | What to write |
|---|---|
| A. Kernel kNN | $K_{jj}-2K(\mathbf{x}_j,\mathbf{x})+K(\mathbf{x},\mathbf{x})$. Red note: with RBF it picks the same neighbors as Euclidean kNN |
| B. Kernel SVM | $\boldsymbol{\psi}=[\boldsymbol{\alpha};b]$; $g=\frac{1}{2}\boldsymbol{\psi}^\top\operatorname{blkdiag}(\mathbb{K},0)\boldsymbol{\psi}+\sum C\mathrm{hinge}(y_j\boldsymbol{\psi}^\top\mathbb{K}_j^{\text{ext}})$; predict $\operatorname{sign}(\sum_i\alpha_iK(\mathbf{x}_i,\mathbf{x})+b)$; the SSGD lines; HW8 settings in one line |
| C. Kernel k-means | distance $\mathbb{K}_{jj}-2(\mathbb{K}\mathbf{u}_\ell)_j+\mathbf{u}_\ell^\top\mathbb{K}\mathbf{u}_\ell$; update $\mathbf{u}_\ell=\frac{1}{n_\ell}\sum_{j\in\ell}\mathbf{e}_j$; test point $\arg\min\mathbf{u}^\top\mathbb{K}\mathbf{u}-2\mathbf{u}^\top\mathbb{K}_{\mathbf{x}}$; RBF separates the two rings |
| D. Kernel ridge | the identity $A^\top(\lambda I+AA^\top)^{-1}=(\lambda I+A^\top A)^{-1}A^\top$ and the final formula (§6.5d) |
| E. Kernel PCA | eigen-decompose $\frac{1}{n}C_n\mathbb{K}C_n$; encode with $\operatorname{diag}(1/\sqrt{n\lambda_\ell})V^\top C_n(\mathbb{K}_{\mathbf{x}}-\frac{1}{n}\mathbb{K}\mathbf{1})$ |
| F. Effect of $\sigma$ | small $\sigma$ gives wiggly boundaries and overfitting; large $\sigma$ gives smooth boundaries; RBF acts like an infinite-degree polynomial or a weighted-neighbor (kernel density) classifier |
| G. Per-sample updates | the 4-row table from §8.3 (logistic, SVM, kernel SVM, neural net) side by side, so the factors $n$ and $2\lambda$ and the indicators are easy to compare |

### Side 7 — Neural networks (§7)

| Box | What to write |
|---|---|
| A. Basics | neuron $\sigma(\mathbf{w}^\top\mathbf{x}+b)$; activations with their derivatives (ReLU' $=\mathbf{1}(u\gt 0)$; logistic $\sigma'=\sigma(1-\sigma)$); FFNN depth = number of weight layers, width = largest layer, size = all nodes including inputs and the constant 1 (slide example: 3 / 5 / 13); MLP vs. deep |
| B. Universal approximation | Boolean: $f=-1+\sum 2\mathbf{1}(\mathbf{w}_i^\top\mathbf{x}-d+1\ge 0)$ with $\mathbf{w}_i$ ranging over the points where $f=1$; worst case needs $2^d$ neurons. Continuous: $c_0+\sum c_i\sigma(\mathbf{w}_i^\top\mathbf{x}+b_i)$ with one hidden layer |
| C. ReLU constructions | at each knot add $(\Delta\text{slope})\cdot\mathrm{ReLU}(x-k)$; the slide example $2R(x)-5R(x-1)+2.5R(x-2)+0.5R(x-4)$; HW9.2 $\max\lbrace 2,\lvert x\rvert+1\rbrace=R(x+1)+R(1-x)$; the identities for $x$, $\lvert x\rvert$, max, and min |
| D. Training | the objective; non-convex; why SGD works (5 keywords: cheap, early progress, redundancy, implicit regularization, escapes saddles); initialization $\mathrm{Unif}[-c,c]$ with $c=\sqrt{3/\text{in-degree}}$ |
| E. Backprop rules | $\nabla_{\mathbf{u}}=\operatorname{diag}(\sigma')\nabla_{\mathbf{v}}$; $\nabla_{\mathbf{s}}=W^\top\nabla_{\mathbf{u}}$; $\nabla_W=\nabla_{\mathbf{u}}\mathbf{s}^\top$; **shared weights: add the contributions**; store pre-activations on the forward pass |
| F. Slides example | a mini graph with forward values in black and backward values in red: $u=(1,-1)$, $s=(1,0)$, $\hat{y}=1$; $\partial w_{1..4}=(4,2,2,0)$ |
| G. HW9.1 autoencoder | the network drawing with forward values $y=(1,3)$, $\hat{\mathbf{x}}=(2,0,4)$ and the red gradients $\partial u_{3..5}=(2,0,6)$, $\partial w_{7..12}=(2,0,6,6,0,18)$, $\partial y=(4,8)$. **Draw it the way the HW asks for: the network re-sketched with gradients in red** |
| H. CNNs and deep training | conv = filter + stride; output length $\lfloor(N+2P-F)/S\rfloor+1$; receptive fields; max-pooling; the centered convolution is **not causal**; exploding gradients → clipping or weight penalty; vanishing gradients → Leaky ReLU or residual connections; momentum $\mathbf{v}\leftarrow\gamma\mathbf{v}+\eta\nabla g$; Adam; dropout, early stopping, batch norm, data augmentation |

- **Leave off:** the history (Mark I perceptron) and the brain-neuron picture.

### Side 8 — Exam 1 essentials, comparison, common mistakes (§8–§10)

| Box | What to write |
|---|---|
| A. Exam 1 formula strip | OLS $\mathbf{w}=\hat{S}_x^{-1}\hat{S}_{xy}$, $b=\hat{\mu}_y-\mathbf{w}^\top\hat{\boldsymbol{\mu}}_x$; ridge $(\frac{\lambda}{n}I+\hat{S}_x)^{-1}\hat{S}_{xy}$; LDA SNR and $\hat{S}_{\text{avg}}^{-1}(\hat{\boldsymbol{\mu}}_2-\hat{\boldsymbol{\mu}}_1)$, with the CCR search for $b$ over midpoints; k-means steps and properties; kNN; P, R, F1 |
| B. Confusion matrix | **the lecture uses rows = decision, columns = truth; the HW solutions use rows = truth.** CCR = trace / $n$ |
| C. Comparison table | the 6 methods × (criterion, convex?, solver, unique?) from §8.1 |
| D. Loss sketch | 0-1, hinge, logistic (base 2), and squared loss on one set of axes in $t=yf(\mathbf{x})$; all equal 1 at $t=0$ |
| E. Common mistakes | the 17 items from §10, in red, one line each |
| F. Index | which side and box answers which question type (see §5 below) |

---

## 5. Index: question type → where on your sheets

Write a compact version of this in **Box F of Side 8**, and also as a tiny strip at the top of Side 1.

| If the question asks you to... | Look at |
|---|---|
| compute PCA, eigenvalues, or components by hand | S1-F, S1-B |
| explain why the eigenvalues are zero past a certain $k$, or choose $k$ | S1-C, S1-D |
| say whether a function is convex or strictly convex | S2-B, S2-C |
| use KKT or the dual | S2-G |
| take one GD or SGD step, or set step sizes | S2-E, S2-F, S3-E, S3-G |
| derive the logistic gradient or explain why to regularize | S3-C, S3-F |
| find the SVM for a few points, the margin, or the SVs | S4-C, S4-D |
| classify points as outlier, misclassified, or SV | S4-E |
| compare OVR and AP, or count classifiers | S5-A |
| pick a kernel, give $\boldsymbol{\phi}$, or prove a kernel valid or invalid | S5-D, S5-E, S5-F, S5-G |
| kernelize an algorithm | S5-C, S6-A to S6-E |
| run backprop on a small network | S7-E, S7-F, S7-G |
| write a function as ReLUs, or apply universal approximation | S7-B, S7-C |
| answer CNN or deep-training questions | S7-H |
| answer OLS, ridge, LDA, k-means, or metrics questions | S8-A, S8-B |

---

## 6. Writing formulas so you can use them under pressure

1. **Write the conditions next to every formula** (in blue): "if $\hat{S}$ invertible", "$c\ge 0$", "separable", "$s\le 1/L$", "convex + Slater".
2. **Mark the easy-to-drop factors:** the $n$ in SGD, the $\frac{1}{2}$ in the SVM objective, the $\sqrt{\lambda}$ in dual PCA, the $2\lambda$ in the regularized gradient, the $\sqrt{c}$ in kernel scaling, the $2/\lVert\mathbf{w}\rVert$ distance between marginal hyperplanes.
3. **Use the slides' notation** ($\hat{S}_x$, $\boldsymbol{\Theta}$, $\mathbf{x}^{\text{ext}}$, $\mathbb{K}_j^{\text{ext}}$) so that exam wording maps directly onto your sheet.
4. **Skip proofs, but keep each key trick on one line.** "Show that" questions usually need just the trick:

| Result | Key trick |
|---|---|
| LDA maximizes SNR; log-sum-exp is convex | Cauchy–Schwarz |
| PCA = top $k$ eigenvectors | the trace becomes a fractional knapsack |
| representer theorem / $\mathbf{w}_{SVM}$ lies in the span | split $\mathbf{w}$ into a part in the span and a part orthogonal to it |
| hard-margin SVM is a QP | canonical form, then square and invert |
| soft-margin SVM in hinge form | the penalty is nondecreasing, so set $\xi_j=\mathrm{hinge}$ |
| RBF is a valid kernel | normalize the exponential kernel |
| $\ln x\le x-1$ | tangent line of $-\ln x$ at 1 |
| NLL/ln 2 bounds the error count | a misclassified point gives $1+\sum\ge 2$ |
| Boolean universal approximation | $\mathbf{u}^\top\mathbf{x}=d$ exactly when $\mathbf{x}=\mathbf{u}$ |
| zero-sum columns of $\boldsymbol{\Theta}$ | $\sum_k(p_k-\mathbf{1}_k)=0$ |

5. **One worked template per procedure.** Strip it to the numbers that matter. You don't need the wording of the HW problem; you need the steps.

---

## 7. Process and timeline

Count back from the exam date.

| When | Task | Output |
|---|---|---|
| **Day −4** | Read the review notes once and mark every line as priority A, B, or C (§1 of this guide) | annotated notes |
| **Day −4 / −3** | **Redo the analytic HW problems without notes:** 5.1, 6.1, 6.2, 6.3(h), 7.1, 8.1, 9.1, 9.2, plus 4.1 and 4.2 for Exam 1. Write down **everything you had to look up**; those items must go on the sheets | the "had to look up" list |
| **Day −3** | **Draft** all 8 sides on scrap paper of the same size, following §4. Expect them to be too dense or to overflow; that's what the draft is for | draft sheets |
| **Day −2** | **Practice exam with only the drafts:** the self-test questions in §11 of the notes plus reworked HW parts. Any time you search for something for more than about 20 seconds, fix the layout or the index | revision list |
| **Day −2 / −1** | Write the **final copy** in pen, slowly. Legibility beats density | final 4 sheets |
| **Day −1** | **Check every formula against the review notes**: signs, factors of $n$, $\frac{1}{2}$, $\sqrt{\cdot}$, matrix transposes. Then do one last timed run | ready |

Budget about 3–4 hours for the draft and 3–4 hours for the final copy. Writing the sheets by hand is itself one of the best ways to study.

---

## 8. Final checklist: can you do these using only your sheets?

- [ ] Compute $\hat{\boldsymbol{\mu}}$, $\hat{S}$, the first principal direction, and the principal components for 4 points in 2-D in under 8 minutes.
- [ ] Find the eigenvalues of $\alpha\mathbf{r}\mathbf{r}^\top+\beta\mathbf{s}\mathbf{s}^\top$ when $\mathbf{r}\perp\mathbf{s}$.
- [ ] Find the best threshold CCR along a principal component, checking both orientations.
- [ ] Classify six functions as convex, strictly convex, or neither, with one-line reasons.
- [ ] Write the KKT conditions for a small problem and solve it.
- [ ] Write the softmax gradient and do one GD step from $\boldsymbol{\Theta}=0$.
- [ ] Explain why unregularized logistic regression diverges on separable data.
- [ ] Find the hard-margin SVM from 4–6 points via the convex hulls, verify the support vectors, and give the margin.
- [ ] Decide whether a soft-margin point is an outlier, misclassified, or a support vector from $t_j$.
- [ ] Write the SSGD update for the soft-margin SVM and for the kernel SVM.
- [ ] Count OVR and AP classifiers and compare their training costs for a given $\gamma$.
- [ ] Give $\boldsymbol{\phi}$ for $(1+\mathbf{u}^\top\mathbf{v})^2$ and $u_1u_2v_1v_2$; say which kernels fit rings and which fit XOR.
- [ ] Show that a kernel is valid using the building rules, or invalid using a Gram matrix.
- [ ] Kernelize kNN, k-means, the SVM, ridge regression, and PCA, writing what replaces $\mathbb{X}^\top\mathbb{X}$ and $\mathbb{X}^\top\mathbf{x}$.
- [ ] Run a full forward and backward pass on a 3–2–3 ReLU network.
- [ ] Write a continuous piecewise-linear function as a sum of ReLUs.
- [ ] Compute a 1-D convolution layer's output length and receptive fields.
- [ ] Recall the OLS, ridge, and LDA formulas and the confusion-matrix orientation.

---

## 9. Example: one finished box

Here is roughly how dense one box should be (Side 4, Box D):

```text
D  SVM FROM POINTS (HW7.1)                          [green = numbers]
 1. sketch C+ = conv(+pts), C− = conv(−pts)
 2. closest pair (x+, x−): project each vertex onto the other hull's segments,
    CLAMP to the segment; also check vertex–vertex
 3. w = 2(x+ − x−)/‖x+ − x−‖²     b = −wᵀ(x+ + x−)/2
 4. verify y·f(x) ≥ 1 for all points; "= 1" ⇒ on a marginal hyperplane (SV)
 ex: A(2,2)+ B(1,1)+ C(1,2)− D(2,4)−
     Proj_C onto AB = (1.5,1.5) → w = (2,−2), b = 1
     f(A)=f(B)=1, f(C)=−1, f(D)=−3;  gap 2/‖w‖ = 1/√2
```

The procedure is on top, the numbers underneath, and there are no full sentences. Every box should read like this.
