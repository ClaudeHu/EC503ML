# EC 503 — Exam 2 Review Notes

**Syllabus:** Lectures 1–19 and HW 1–9. **Focus:** the material that came after Exam 1 (Lectures 10–19, HW 5–9).
**Sources:** the course slide decks and HW solutions in this project. Notation follows the slides.

> Math is written for GitHub Markdown: inline dollar-sign math and display blocks fenced as `math`. Norms are written as `\lVert \cdot \rVert` and inequalities as `\lt`/`\gt` so they render correctly.

---

## Table of contents

0. [Map of the course and notation](#0-map-of-the-course-and-notation)
1. [Principal Component Analysis (PCA)](#1-principal-component-analysis-pca)
2. [Convex sets, functions, and optimization](#2-convex-sets-functions-and-optimization)
3. [Logistic-loss classification (logistic regression)](#3-logistic-loss-classification)
4. [Binary Support Vector Machine (SVM)](#4-binary-support-vector-machine-svm)
5. [Multiclass classifiers from binary classifiers](#5-multiclass-classifiers-from-binary-classifiers)
6. [Kernel methods](#6-kernel-methods)
7. [Neural networks](#7-neural-networks)
8. [Comparing the methods](#8-comparing-the-methods)
9. [Exam 1 essentials (compressed)](#9-exam-1-essentials-compressed)
10. [Common mistakes](#10-common-mistakes)
11. [Self-test questions](#11-self-test-questions)

---

## 0. Map of the course and notation

### 0.1 What's new since Exam 1

| Topic | Lectures | Slide deck | HW |
|---|---|---|---|
| PCA | 10, 11 | *Principal Component Analysis* | HW5 |
| Logistic-loss classification | 12, 13 | *Logistic-loss based Classification* | HW6 |
| Convex sets, functions, and optimization | 13, 14 | *Convex Sets Functions Optimization* | HW6 |
| Binary SVM | 14, 15 | *SVM* | HW7 |
| Multiclass classifiers from binary ones | 15 | *Multiclass Classifiers via Binary Classifiers* | HW7 |
| Kernel methods | 16, 17 | *Kernel Methods* | HW8 |
| Neural networks | 18, 19 | *Artificial Neural Networks* | HW9 |

### 0.2 The course's "four passes" over four problems

| Problem | Nearest-neighbor / nearest-center | Linear | Kernel (fixed nonlinearity) | Neural net (learned nonlinearity) |
|---|---|---|---|---|
| Classification | kNN | LDA, logistic, SVM | kernel SVM, kernel kNN, kernel logistic | MLP or CNN classifier |
| Regression | kNN regression | OLS, ridge | kernel ridge | MLP regressor |
| Clustering | k-means (k-centers), DP-means | — | kernel k-means | — |
| Dimensionality reduction | VQ (cluster index) | PCA | kernel PCA | autoencoder (HW9.1) |

### 0.3 Notation

- Training set $\mathcal{D}=\lbrace(\mathbf{x}_1,y_1),\dots,(\mathbf{x}_n,y_n)\rbrace$ with $\mathbf{x}_j\in\mathbb{R}^d$.
- Data matrix $\mathbb{X}=[\mathbf{x}_1\ \cdots\ \mathbf{x}_n]$ ($d\times n$). Label row $\mathbb{Y}=[y_1\ \cdots\ y_n]$.
- Centering matrix $C_n=I_n-\frac{1}{n}\mathbf{1}_n\mathbf{1}_n^\top$. Centered data $\tilde{\mathbb{X}}=\mathbb{X}C_n$, with columns $\tilde{\mathbf{x}}_j=\mathbf{x}_j-\hat{\boldsymbol{\mu}}_x$.
- Empirical mean and covariance (this course always divides by $n$):

```math
\hat{\boldsymbol{\mu}}_x=\frac{1}{n}\sum_{j=1}^{n}\mathbf{x}_j=\frac{1}{n}\mathbb{X}\mathbf{1}_n,\qquad
\hat{S}_x=\frac{1}{n}\sum_{j=1}^{n}\tilde{\mathbf{x}}_j\tilde{\mathbf{x}}_j^\top=\frac{1}{n}\tilde{\mathbb{X}}\tilde{\mathbb{X}}^\top=\frac{1}{n}\sum_{j=1}^{n}\mathbf{x}_j\mathbf{x}_j^\top-\hat{\boldsymbol{\mu}}_x\hat{\boldsymbol{\mu}}_x^\top
```

- Extended vectors: $\mathbf{x}^{\text{ext}}=[\mathbf{x}^\top\ \ 1]^\top$ and $\boldsymbol{\theta}=[\mathbf{w}^\top\ \ b]^\top$, so $\mathbf{w}^\top\mathbf{x}+b=\boldsymbol{\theta}^\top\mathbf{x}^{\text{ext}}$.
- Indicator: $\mathbf{1}(\text{event})$ equals 1 if the event is true and 0 otherwise.
- CCR (correct classification rate) $=\frac{1}{n}\sum_j\mathbf{1}(\hat{y}_j=y_j)$.

---

## 1. Principal Component Analysis (PCA)

*Lectures 10–11 · HW5*

### 1.1 Setup

Linear **encoder** from $\mathbb{R}^d$ to $\mathbb{R}^k$ (with $k\le d$) and linear **decoder** back to $\mathbb{R}^d$:

```math
\hat{\mathbf{y}}=\mathbf{b}+W^\top\mathbf{x}\quad (W\ \text{is}\ d\times k),\qquad
\hat{\mathbf{x}}=\mathbf{a}+V\hat{\mathbf{y}}\quad (V\ \text{is}\ d\times k)
```

PCA chooses all four to minimize the reconstruction mean squared error (MSE):

```math
(\mathbf{b},W,\mathbf{a},V)_{PCA}=\arg\min\ \frac{1}{n}\sum_{j=1}^{n}\lVert\mathbf{x}_j-\hat{\mathbf{x}}_j\rVert^2
```

### 1.2 Solution

Let $\lambda_1\ge\lambda_2\ge\cdots\ge\lambda_d\ge 0$ be the eigenvalues of $\hat{S}_x$, with orthonormal eigenvectors $\mathbf{u}_1,\dots,\mathbf{u}_d$. Then:

```math
W_{PCA}=V_{PCA}=U_k=[\mathbf{u}_1\ \cdots\ \mathbf{u}_k],\qquad \mathbf{a}_{PCA}=\hat{\boldsymbol{\mu}}_x,\qquad \mathbf{b}_{PCA}=-U_k^\top\hat{\boldsymbol{\mu}}_x
```

- The best encoder and decoder matrices are the same: the top $k$ eigenvectors of the covariance matrix.
- The decoder offset is the mean. The encoder offset is minus the encoded mean.

**Terminology**
- **Principal directions:** $\mathbf{u}_1,\dots,\mathbf{u}_k$.
- **Principal components:** the coordinates $\hat{y}_i=\mathbf{u}_i^\top(\mathbf{x}-\hat{\boldsymbol{\mu}}_x)$. The slides also use the term for the scaled directions $\hat{y}_i\mathbf{u}_i$.
- **Principal subspace:** $\mathrm{Span}(\mathbf{u}_1,\dots,\mathbf{u}_k)$.

### 1.3 Algorithm

1. Compute the mean $\hat{\boldsymbol{\mu}}_x$.
2. Compute the covariance $\hat{S}_x$.
3. Eigen-decompose $\hat{S}_x$, sort the eigenvalues from largest to smallest, and set $W_{PCA}=[\mathbf{u}_1\cdots\mathbf{u}_k]$.
4. **Encode** any $\mathbf{x}$, training or test: $\hat{\mathbf{y}}=W_{PCA}^\top(\mathbf{x}-\hat{\boldsymbol{\mu}}_x)$. Test data always uses the **training** mean.
5. **Decode:** $\hat{\mathbf{x}}=\hat{\boldsymbol{\mu}}_x+W_{PCA}\hat{\mathbf{y}}=\hat{\boldsymbol{\mu}}_x+\sum_{i=1}^{k}\hat{y}_i\mathbf{u}_i$.

### 1.4 Facts that come up in problems

- **Reconstruction error is the sum of the discarded eigenvalues:**

```math
\frac{1}{n}\sum_{j=1}^{n}\lVert\mathbf{x}_j-\hat{\mathbf{x}}_{j,PCA}\rVert^2=\sum_{i=k+1}^{d}\lambda_i,\qquad \text{total variance}=\operatorname{tr}(\hat{S}_x)=\sum_{i=1}^{d}\lambda_i=\frac{1}{n}\sum_{j}\lVert\tilde{\mathbf{x}}_j\rVert^2
```

- $\lambda_i$ is the empirical variance of the data projected onto $\mathbf{u}_i$.
- **Best subspace:** $\mathrm{Span}(\mathbf{u}_1..\mathbf{u}_k)$ is the $k$-dimensional subspace that minimizes the squared projection error of the centered data.
- **Maximum variance:** $\mathbf{u}_1$ is the direction of largest projected variance. Each later $\mathbf{u}_k$ is the direction of largest variance that is orthogonal to the earlier ones.
- **Decorrelation:** the encoded data have a diagonal covariance, $\operatorname{diag}(\lambda_1,\dots,\lambda_k)$.
- **The solution is not unique.** For any invertible $Q$ ($k\times k$) and any $\mathbf{s}$, the four parameters $(Q^{-1}(\mathbf{b}+\mathbf{s}),\ WQ^{-\top},\ \mathbf{a}-V\mathbf{s},\ VQ)$ give the same MSE. Eigenvectors are also only defined up to sign, so $\pm\mathbf{u}_i$ are both valid and the principal components flip sign with them. Ties $\lambda_i=\lambda_{i+1}$ make the directions non-unique.
- **Rank:** $\operatorname{rank}(\hat{S}_x)\le\min(n,d)$, and in fact at most $n-1$ because the centered vectors sum to zero. All eigenvalues beyond the rank are 0. (HW5: 400 face images in $d=10304$ dimensions, so $\lambda_k=0$ for $k\gt 400$.)

### 1.5 Choosing $k$

- **Scree plot (heuristic):** plot $\lambda_i$ against $i$ and pick the elbow.
- **Fraction of variance explained (principled):** choose the smallest $k$ with $\rho_k\ge\tau$, typically $\tau\in\lbrace 0.90,0.95,0.99\rbrace$:

```math
\rho_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{i=1}^{d}\lambda_i}
```

  HW5 faces: $\rho_k\ge 0.51,\ 0.75,\ 0.90,\ 0.95,\ 0.99$ first at $k=6,\ 29,\ 105,\ 179,\ 300$.

### 1.6 PCA via SVD, dual PCA, uncentered PCA

- **SVD:** if $\frac{1}{\sqrt{n}}\tilde{\mathbb{X}}=P\Sigma Q^\top$, then the left singular vectors (columns of $P$) are the $\mathbf{u}_i$, and $\lambda_i=\sigma_i^2$.
- **Dual PCA** (use when $d\gg n$): eigen-decompose the small $n\times n$ Gram matrix $\tilde{\mathbb{X}}^\top\tilde{\mathbb{X}}$ instead of the $d\times d$ matrix $\tilde{\mathbb{X}}\tilde{\mathbb{X}}^\top$.
  - Both matrices have the same nonzero eigenvalues and the same rank $r$.
  - If $\tilde{\mathbb{X}}^\top\tilde{\mathbb{X}}\mathbf{v}_i=\lambda_i\mathbf{v}_i$ with orthonormal $\mathbf{v}_i$, then the following are orthonormal eigenvectors of $\tilde{\mathbb{X}}\tilde{\mathbb{X}}^\top$:

```math
\mathbf{u}_i=\frac{1}{\sqrt{\lambda_i}}\tilde{\mathbb{X}}\mathbf{v}_i\qquad\left(\text{and conversely}\ \mathbf{v}_i=\frac{1}{\sqrt{\lambda_i}}\tilde{\mathbb{X}}^\top\mathbf{u}_i\right)
```

  - Why the $\sqrt{\lambda_i}$: $\lVert\tilde{\mathbb{X}}\mathbf{v}_i\rVert^2=\mathbf{v}_i^\top\tilde{\mathbb{X}}^\top\tilde{\mathbb{X}}\mathbf{v}_i=\lambda_i$.
  - The eigenvalues of $\hat{S}_x$ are $\lambda_i/n$.
- **Uncentered PCA:** set $\mathbf{a}=\mathbf{0}$ and $\mathbf{b}=\mathbf{0}$, and use the correlation matrix $\hat{R}_x=\frac{1}{n}\sum_j\mathbf{x}_j\mathbf{x}_j^\top$ in place of $\hat{S}_x$.

### 1.7 Derivation outline (know the key steps)

1. For fixed $(\mathbf{b},W,V)$, the best $\mathbf{a}$ makes the residuals zero-mean. After substituting it, the cost becomes $\frac{1}{n}\sum_j\lVert\tilde{\mathbf{x}}_j-VW^\top\tilde{\mathbf{x}}_j\rVert^2$, which does not depend on $\mathbf{b}$.
2. Take the columns of $V$ to be orthonormal. By the orthogonality principle the best code is $V^\top\tilde{\mathbf{x}}$, so $W^{\star}=V$.
3. The cost becomes $\text{const}-\operatorname{tr}(V^\top\hat{S}_xV)$, so we maximize $\operatorname{tr}(V^\top\hat{S}_xV)=\sum_i\lambda_i\lVert V^\top\mathbf{u}_i\rVert^2$.
4. Each $\alpha_i=\lVert V^\top\mathbf{u}_i\rVert^2$ lies in $[0,1]$ and $\sum_i\alpha_i=k$. This is a fractional knapsack problem, so the maximum is $\sum_{i\le k}\lambda_i$, reached at $V=U_k$.

### 1.8 Worked patterns from HW5.1

**(a) A 2-D example by hand.** Data $(1,3),(1,7),(0,5),(2,5)$.
- Mean: $(1,5)$.
- Covariance, using the shortcut $\frac{1}{n}\sum\mathbf{x}\mathbf{x}^\top-\hat{\boldsymbol{\mu}}\hat{\boldsymbol{\mu}}^\top$: $\hat{S}_x=\operatorname{diag}(1/2,\ 2)$.
- So $\mathbf{u}_1=(0,1)^\top$, and the principal components are $\lbrace -2,\ 2,\ 0,\ 0\rbrace$.

General $2\times 2$ symmetric eigen-solution, handy for hand computation:

```math
\begin{bmatrix}a&c\\ c&e\end{bmatrix}:\qquad \lambda_{\pm}=\frac{a+e}{2}\pm\sqrt{\left(\frac{a-e}{2}\right)^2+c^2},\qquad \mathbf{u}_{\pm}\propto\begin{bmatrix}c\\ \lambda_{\pm}-a\end{bmatrix}\quad(c\neq 0)
```

**(b) Sum of orthogonal outer products.** If the data are multiples of orthogonal vectors $\mathbf{r}\perp\mathbf{s}$ and have zero mean, then $\hat{S}_x=\alpha\mathbf{r}\mathbf{r}^\top+\beta\mathbf{s}\mathbf{s}^\top$. Its eigenvalues are $\alpha\lVert\mathbf{r}\rVert^2$ and $\beta\lVert\mathbf{s}\rVert^2$ with eigenvectors $\mathbf{r}/\lVert\mathbf{r}\rVert$ and $\mathbf{s}/\lVert\mathbf{s}\rVert$; all other eigenvalues are 0.
- HW5.1(b): $\alpha=\frac{9+1+1+9}{8}$ and $\lVert\mathbf{r}\rVert^2=10$, so the eigenvalue along $\mathbf{r}$ is $25$.
- $\beta=\frac{9+4+1+36}{8}$ and $\lVert\mathbf{s}\rVert^2=5$, so the eigenvalue along $\mathbf{s}$ is $31.25$.
- Therefore $\mathbf{u}_1=\mathbf{s}/\sqrt{5}$, $\mathbf{u}_2=\mathbf{r}/\sqrt{10}$, and $\lambda_3=\lambda_4=\lambda_5=0$.

**(c) Classifying by thresholding one principal component.** Project the points, sort them on the line, and slide the threshold through every gap. Check both orientations ("$+1$ if below" and "$+1$ if above").
- HW5: CCR $7/8$ along $\mathbf{u}_1$ and $6/8$ along $\mathbf{u}_2$.
- **Lesson:** PCA ignores labels, so the top principal direction need not be the best direction for classification. LDA uses the labels.

**From the computer parts of HW5:** the mean face is a blurry face. Reconstructions sharpen as $k$ grows. For the MNIST "3" images, the first principal component tracks the length of the upper curve and the second tracks stroke thickness.

> **Intuition (F1 telemetry):** over a lap, speed, RPM, and throttle rise and fall together. The first principal component is roughly "how hard the car is being pushed" and accounts for most of the variance. Later components pick up the smaller, uncorrelated effects, and discarding them costs exactly their eigenvalues in MSE.

---

## 2. Convex sets, functions, and optimization

*Lectures 13–14 · HW6*

### 2.1 Sets

- **Segment:** $[\mathbf{x}_0,\mathbf{x}_1]=\lbrace(1-\lambda)\mathbf{x}_0+\lambda\mathbf{x}_1:\lambda\in[0,1]\rbrace$.
- **Convex set:** contains the segment between any two of its points. An intersection of convex sets is convex.
- **Convex hull:** the smallest convex set containing $\mathcal{U}$. Equivalently, the set of all convex combinations $\sum_j\lambda_j\mathbf{u}_j$ with $\lambda_j\ge 0$ and $\sum_j\lambda_j=1$.

### 2.2 Functions

- **Convex:** the epigraph is a convex set. Equivalently, every chord lies on or above the graph:

```math
f\big((1-\lambda)\mathbf{x}_0+\lambda\mathbf{x}_1\big)\le(1-\lambda)f(\mathbf{x}_0)+\lambda f(\mathbf{x}_1)\quad\forall\,\mathbf{x}_0,\mathbf{x}_1\in C,\ \lambda\in[0,1]
```

- **Strictly convex:** equality holds only when $\mathbf{x}_0=\mathbf{x}_1$ or $\lambda\in\lbrace 0,1\rbrace$, so the graph has no flat (planar) pieces.
- **Concave:** $-f$ is convex.
- **Affine** functions $\mathbf{a}^\top\mathbf{x}+b$ are convex but not strictly convex.
- **Continuity:** a convex function on $C$ is continuous on the interior of $C$, but can jump at the boundary.

### 2.3 Tests for convexity

| Test | Statement |
|---|---|
| First order (if differentiable) | convex $\Leftrightarrow$ $f(\mathbf{x})\ge f(\mathbf{c})+(\mathbf{x}-\mathbf{c})^\top\nabla f(\mathbf{c})$ for all $\mathbf{x},\mathbf{c}$ (the graph lies above every tangent plane) |
| Second order (if twice differentiable) | convex $\Leftrightarrow$ $\nabla^2 f(\mathbf{x})\succeq 0$ (positive semidefinite) for all $\mathbf{x}$ |
| Strict convexity | $\nabla^2 f\succ 0$ everywhere $\Rightarrow$ strictly convex. The converse fails: $t^4$ is strictly convex but $f''(0)=0$ |

### 2.4 Operations that preserve convexity

- $\alpha f$ with $\alpha\ge 0$.
- Sums $f_1+\cdots+f_k$. Convex plus strictly convex is strictly convex.
- Pointwise maximum $\max(f_1,\dots,f_k)$.
- $g(f(\mathbf{x}))$ when $g$ is convex **and nondecreasing** and $f$ is convex.
- $f(A\mathbf{z}+\mathbf{b})$: a convex function of an affine map.

### 2.5 Jensen's inequality and consequences

- $f(E[\mathbf{X}])\le E[f(\mathbf{X})]$. If $f$ is strictly convex, equality holds only when $\mathbf{X}$ is constant with probability 1.
- $f=-\ln x$ gives $\ln x\le x-1$ (from the tangent line at 1) and $\mathrm{KL}(p\Vert q)=\sum_j p_j\ln(p_j/q_j)\ge 0$.
- $f=e^x$ gives the AM–GM inequality $\left(\prod_j c_j\right)^{1/n}\le\frac{1}{n}\sum_j c_j$.

### 2.6 HW6.1: classifying functions ($\mathbf{a}=(1,1)^\top$, $\mathbf{w}\in\mathbb{R}^2$)

| $f$ | Verdict | Reason |
|---|---|---|
| $\lvert t\rvert$ | convex, not strictly | triangle inequality; linear for $t\ge 0$ |
| $t^2$ | strictly convex | $f''=2\gt 0$ |
| $(\mathbf{a}^\top\mathbf{w}+b)^2$ | convex, not strictly | convex function of an affine map; constant along $\mathbf{a}_\perp=(1,-1)^\top$ |
| $e^{-t^2}$ | neither convex nor concave | $\tfrac{1}{2}f(-1)+\tfrac{1}{2}f(1)=e^{-1}\lt 1=f(0)$ |
| $\ln(1+e^{\mathbf{a}^\top\mathbf{w}})$ | convex, not strictly | $g''(t)=\frac{e^t}{(1+e^t)^2}\gt 0$, composed with an affine map; flat along $\mathbf{a}_\perp$ |
| $\max(0,1-\mathbf{a}^\top\mathbf{w})$ | convex, not strictly | maximum of affine functions |

**Key lesson:** for $d\ge 2$, $g(\mathbf{a}^\top\mathbf{w})$ is never strictly convex in $\mathbf{w}$, because it is constant along directions orthogonal to $\mathbf{a}$.

### 2.7 Unconstrained convex optimization: $\min_{\boldsymbol{\Theta}\in\mathbb{R}^d}g(\boldsymbol{\Theta})$

- Every local minimum is a global minimum. If $g$ is strictly convex, there is at most one minimizer.
- **Caution:** a finite minimizer need not exist. Examples are $e^{t}$, and the logistic NLL on linearly separable data (HW6.2). Adding $\lambda\lVert\boldsymbol{\theta}\rVert^2$ makes the cost strongly convex, so a unique minimizer exists.

**Gradient descent (GD):** $\boldsymbol{\Theta}^{(t)}=\boldsymbol{\Theta}^{(t-1)}-s_t\nabla g(\boldsymbol{\Theta}^{(t-1)})$.
- **Initialization:** all zeros, or random (e.g., i.i.d. $\mathcal{N}(0,1)$).
- **Stopping rules:** $t\le t_{\max}$; $\lvert g^{(t+1)}-g^{(t)}\rvert\le\epsilon$; or a gradient norm $\le\epsilon$.
- **Fixed step size:** too small converges slowly; too large fails to converge. The slides' example $g=0.5(\theta_1^2-\theta_2)^2+0.5(\theta_1-1)^2$ converges slowly with $s=0.1$ and fails with $s=0.6$.
- **Line search** $s_t=\arg\min_{s\ge 0}g(\boldsymbol{\Theta}^{(t)}-s\nabla g)$: consecutive gradients are orthogonal, so the path zig-zags.
- **Convergence theorem:** if $g$ is convex, differentiable, and $L$-smooth ($\lVert\nabla g(\boldsymbol{\Theta}')-\nabla g(\boldsymbol{\Theta})\rVert_2\le L\lVert\boldsymbol{\Theta}'-\boldsymbol{\Theta}\rVert_2$), and the fixed step satisfies $s\le 1/L$, then:

```math
g(\boldsymbol{\Theta}^{(t)})-g(\boldsymbol{\Theta}^{\star})\le\frac{\lVert\boldsymbol{\Theta}^{(0)}-\boldsymbol{\Theta}^{\star}\rVert_2^2}{2st}\ \xrightarrow{t\to\infty}\ 0
```

**Stochastic gradient descent (SGD).** Write the cost as a regularizer plus a sum over examples:

```math
g(\boldsymbol{\Theta})=f_0(\boldsymbol{\Theta})+\sum_{j=1}^{n}f_j(\boldsymbol{\Theta})=f_0(\boldsymbol{\Theta})+E\big[n f_J(\boldsymbol{\Theta})\big],\quad J\sim\mathrm{Unif}\lbrace 1..n\rbrace
\qquad\Rightarrow\qquad \nabla g\approx\nabla f_0+n\nabla f_J
```

- **Remember the factor $n$.** The regularizer is not divided by $n$, so the single-sample gradient must be scaled up by $n$.
- **Robbins–Monro step-size conditions:** $s_t\gt 0$, $\sum_t s_t=\infty$, and $\sum_t s_t^2\lt\infty$. A typical choice is $s_t=\frac{\alpha}{(\beta+t)^{\gamma}}$ with $\gamma\in(0.5,1]$, e.g. $s_t=c/t$.
- **Mini-batch SGD:** use $\nabla f_0+\frac{1}{b}\sum_{j\in B}n\nabla f_j$. This is an unbiased estimate; its variance is $b$ times smaller and it costs $b$ times more per step.
- **What it looks like in HW6–8:** the cost fluctuates from step to step but trends downward, and the fluctuations shrink as $s_t$ decays.

### 2.8 Constrained convex optimization, Lagrangian duality, KKT

The **primal problem:** $\min_{\mathbf{x}\in C}f(\mathbf{x})$ subject to $g_j(\mathbf{x})\le 0$ for $j=1..n$, with $f$ and all $g_j$ convex.
- The $\alpha$-sublevel set $\lbrace\mathbf{x}:f(\mathbf{x})\le\alpha\rbrace$ of a convex function is convex (the converse does not hold). So the feasible set, an intersection of 0-sublevel sets, is convex.
- **Lagrangian:** $L(\mathbf{x},\boldsymbol{\lambda})=f(\mathbf{x})+\sum_j\lambda_jg_j(\mathbf{x})$ with $\lambda_j\ge 0$.
- **Dual function:** $F(\boldsymbol{\lambda})=\min_{\mathbf{x}\in C}L(\mathbf{x},\boldsymbol{\lambda})$. It is **always concave**, even if the primal is not convex.
- **Dual problem:** $\max_{\boldsymbol{\lambda}\ge\mathbf{0}}F(\boldsymbol{\lambda})$.
- **Weak duality:** dual maximum $\le$ primal minimum. The duality gap is $\ge 0$.
- **Slater's condition:** there is an interior point $\bar{\mathbf{x}}$ with $g_j(\bar{\mathbf{x}})\lt 0$ for every $j$ (or $=0$ when $g_j$ is affine).
- **KKT theorem:** if $f$ and all $g_j$ are convex and differentiable and Slater holds, then $\bar{\mathbf{x}}$ is optimal **if and only if** there exist multipliers $\lambda_j$ such that:

```math
\begin{cases}
\text{primal feasibility:} & \bar{\mathbf{x}}\in C,\ \ g_j(\bar{\mathbf{x}})\le 0\ \ \forall j\\
\text{dual feasibility:} & \lambda_j\ge 0\ \ \forall j\\
\text{stationarity:} & \nabla f(\bar{\mathbf{x}})+\sum_j\lambda_j\nabla g_j(\bar{\mathbf{x}})=\mathbf{0}\\
\text{complementary slackness:} & \lambda_j\,g_j(\bar{\mathbf{x}})=0\ \ \forall j
\end{cases}
```

  Under these conditions the duality gap is zero (strong duality).

> **Intuition (rally):** a fixed step size that is too big is like over-steering on gravel. Each correction overshoots and the car swings wider and wider. Too small, and you never make the corner. A decaying $s_t$ is a driver who settles the car down as the stage goes on.

---

## 3. Logistic-loss classification

*Lectures 12–13 · HW6 · also called logistic regression*

### 3.1 The linear $m$-class rule

```math
\hat{y}=h_{\boldsymbol{\Theta}}(\mathbf{x})=\arg\max_{\ell\in\lbrace 1..m\rbrace}\ \eta_\ell(\mathbf{x}),\qquad \eta_\ell(\mathbf{x})=\boldsymbol{\theta}_\ell^\top\mathbf{x}^{\text{ext}},\qquad \boldsymbol{\Theta}=[\boldsymbol{\theta}_1\cdots\boldsymbol{\theta}_m]\ \ \big((d+1)\times m\big)
```

This is a one-layer neural network followed by an argmax. The learning criterion is what distinguishes the methods:
- the ideal criterion is maximum CCR, which is computationally hard;
- LDA maximizes SNR;
- **logistic regression minimizes the logistic loss;**
- SVM maximizes the margin.

### 3.2 From scores to probabilities (softmax)

```math
p(\ell\mid\mathbf{x},\boldsymbol{\Theta})=\operatorname{softmax}_\ell(\boldsymbol{\eta})=\frac{e^{\boldsymbol{\theta}_\ell^\top\mathbf{x}^{\text{ext}}}}{\sum_{k=1}^{m}e^{\boldsymbol{\theta}_k^\top\mathbf{x}^{\text{ext}}}}
```

- **Exponentiate** to make the scores nonnegative, then **normalize** so they sum to 1.
- **Gaussian justification:** if each class is Gaussian with a shared covariance $S$ (homoscedastic) and prior $p_y$, the true posterior has exactly this form, with

```math
\mathbf{w}_y=S^{-1}\boldsymbol{\mu}_y,\qquad b_y=\ln p_y-\tfrac{1}{2}\boldsymbol{\mu}_y^\top S^{-1}\boldsymbol{\mu}_y
```

- **Temperature:** $\operatorname{softmax}(\boldsymbol{\eta}/T)$. As $T\to 0$ it puts mass $1/k$ on each of the $k$ maximizers (a hard max). As $T\to\infty$ it becomes uniform, $1/m$ each. "Softmax" is a soft version of max.

### 3.3 Logistic loss = negative log-likelihood (NLL)

Assuming i.i.d. examples, maximize $\prod_j p(y_j\mid\mathbf{x}_j,\boldsymbol{\Theta})$, which is the same as minimizing the NLL (also called log loss or cross-entropy):

```math
\mathrm{NLL}(\boldsymbol{\Theta})=-\sum_{j=1}^{n}\ln p(y_j\mid\mathbf{x}_j,\boldsymbol{\Theta})=\sum_{j=1}^{n}\left[\ln\left(\sum_{\ell=1}^{m}e^{\boldsymbol{\theta}_\ell^\top\mathbf{x}_j^{\text{ext}}}\right)-\sum_{\ell=1}^{m}\mathbf{1}(\ell=y_j)\,\boldsymbol{\theta}_\ell^\top\mathbf{x}_j^{\text{ext}}\right]
```

- **Gradient** ("predicted probability minus truth, times the input"):

```math
\nabla_{\boldsymbol{\theta}_\ell}\mathrm{NLL}=\sum_{j=1}^{n}\Big(p(\ell\mid\mathbf{x}_j,\boldsymbol{\Theta})-\mathbf{1}(\ell=y_j)\Big)\,\mathbf{x}_j^{\text{ext}}
```

- **The base-2 loss upper-bounds the number of training errors:**

```math
\frac{\mathrm{NLL}}{\ln 2}=\sum_{j}\log_2\Big(1+\sum_{\ell\neq y_j}e^{(\boldsymbol{\theta}_\ell-\boldsymbol{\theta}_{y_j})^\top\mathbf{x}_j^{\text{ext}}}\Big)\ \ge\ \sum_j\mathbf{1}(\hat{y}_j\neq y_j)
```

  Why: if $\hat{y}_j\neq y_j$, some term in the inner sum is $\ge 1$, so the argument of the log is $\ge 2$ and the log is $\ge 1$.
- **Convex and twice differentiable.** The function $\psi(\mathbf{v})=\ln\sum_u e^{v_u}$ has Hessian $\operatorname{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top\succeq 0$, where $\mathbf{p}$ is the softmax (proved with Cauchy–Schwarz). It is composed with a linear map, and the NLL subtracts a linear term.
- **No closed form.** Unlike LDA, the solution is not a function of only the means and covariances.
- **Not unique.** Shifting every class by the same vector, $\boldsymbol{\theta}_\ell\to\boldsymbol{\theta}_\ell-\mathbf{a}$, leaves every probability unchanged. You can fix one class at $\boldsymbol{\theta}_\ell=\mathbf{0}$.

### 3.4 The binary case ($y\in\lbrace -1,+1\rbrace$ with $\boldsymbol{\theta}_{-1}=\mathbf{0}$)

```math
p(y\mid\mathbf{x})=\frac{1}{1+e^{-y\,\boldsymbol{\theta}^\top\mathbf{x}^{\text{ext}}}},\qquad
\mathrm{NLL}=\sum_j\ln\big(1+e^{-y_j\boldsymbol{\theta}^\top\mathbf{x}_j^{\text{ext}}}\big),\qquad
\nabla\mathrm{NLL}=\sum_j\frac{-y_j\,\mathbf{x}_j^{\text{ext}}}{1+e^{\,y_j\boldsymbol{\theta}^\top\mathbf{x}_j^{\text{ext}}}}
```

In terms of the margin $t=yf(\mathbf{x})$, the logistic loss is $\ln(1+e^{-t})$. Compare the hinge loss in §4.

**HW6.2 worked example.** $\mathcal{D}=\lbrace(-3,-1),(5,+1)\rbrace$, $p(+1\mid x)=\frac{e^{wx}}{1+e^{wx}}$.
- $\mathrm{NLL}(w)=\ln(1+e^{-5w})+\ln(1+e^{-3w})$.
- $\mathrm{NLL}'(w)=\frac{-5}{1+e^{5w}}+\frac{-3}{1+e^{3w}}$.
- One GD step from $w_0=0$: $w_1=0-s\left(\frac{-5}{2}+\frac{-3}{2}\right)=4s$.
- The likelihood $\frac{1}{1+e^{-5w}}\cdot\frac{1}{1+e^{-3w}}$ is strictly increasing in $w$, so $\hat{w}_{ML}=+\infty$. Separable data make GD run off to infinity, which is why the loss needs regularization.

### 3.5 Why regularize, and the $\ell_2$-regularized loss

- If some $\boldsymbol{\Theta}$ classifies the training set perfectly, then so does $\boldsymbol{\Theta}/T$ for every $T\gt 0$. As $T\downarrow 0$, each $p(y_j\mid\mathbf{x}_j)\to 1$, so $\mathrm{NLL}\to 0$. That is its infimum, since NLL $\ge 0$ always, and it is only approached as $\lVert\boldsymbol{\theta}\rVert\to\infty$. Gradient descent becomes unstable.
- **The regularized loss:**

```math
g(\boldsymbol{\Theta})=\lambda\sum_{\ell=1}^{m}\lVert\boldsymbol{\theta}_\ell\rVert^2+\mathrm{NLL}(\boldsymbol{\Theta}),\qquad \nabla_{\boldsymbol{\theta}_\ell}g=2\lambda\boldsymbol{\theta}_\ell+\nabla_{\boldsymbol{\theta}_\ell}\mathrm{NLL}
```

  The regularizer's Hessian is $2\lambda I$, which is positive definite, so $g$ is strictly convex and has a unique global minimum. Tune $\lambda$ by cross-validation. In this course $b$ sits inside $\boldsymbol{\theta}$, so it is regularized too.

### 3.6 SGD for the $\ell_2$-regularized loss (the HW6 pseudocode)

```text
init Θ = 0
for t = 1..t_max:
    pick j uniformly from {1..n}
    for k = 1..m:
        p_k = softmax_k(θ_1ᵀx_j^ext, …, θ_mᵀx_j^ext)
        v_k = 2λ θ_k + n (p_k − 1(k = y_j)) x_j^ext
    for k = 1..m:  θ_k ← θ_k − s_t v_k
```

- HW6 hyperparameters: $t_{\max}=10^4$, $s_t=0.01/t$, $\lambda=0.1$. Clip probabilities at $10^{-10}$ before taking logs.
- **Test log-loss** is $-\frac{1}{n_{\text{test}}}\sum_j\ln p(y_j\mid\mathbf{x}_j,\boldsymbol{\Theta})$.
- **The CCR starts at $1/m$** because $\boldsymbol{\Theta}=0$ makes every class tie.

**HW6.3(h): the columns of $\boldsymbol{\Theta}$ sum to zero.** Let $\mathbf{u}_t=\sum_k\boldsymbol{\theta}_k^{(t)}$. Because $\sum_k\big(p_k-\mathbf{1}(k=y_j)\big)=1-1=0$:

```math
\mathbf{u}_t=(1-2\lambda s_t)\,\mathbf{u}_{t-1}
```

- So $\mathbf{u}_0=\mathbf{0}$ implies $\mathbf{u}_t=\mathbf{0}$ for all $t$.
- Even when $\mathbf{u}_0\neq\mathbf{0}$: $\prod_\ell(1-2\lambda s_\ell)\le e^{-2\lambda\sum_\ell s_\ell}\to 0$ when $\sum s_\ell=\infty$.

> **Intuition (soccer):** give each of win, draw, and loss a linear score from match features. Softmax turns the scores into probabilities that sum to 1. A model that "explains" every past result perfectly will push its scores toward $\pm\infty$ and claim 100% certainty. The $\lambda\lVert\boldsymbol{\theta}\rVert^2$ term keeps it honest.

---

## 4. Binary Support Vector Machine (SVM)

*Lectures 14–15 · HW7*

### 4.1 Hyperplane facts

- $hp(\mathbf{w},b)=\lbrace\mathbf{x}:\mathbf{w}^\top\mathbf{x}+b=0\rbrace$ with $\mathbf{w}\neq\mathbf{0}$. The pairs $(\mathbf{w},b)$ and $(\mathbf{w}/\gamma,b/\gamma)$ describe the same hyperplane for any $\gamma\neq 0$.
- $\mathbf{w}$ is perpendicular to the hyperplane: $\mathbf{w}^\top(\mathbf{x}_2-\mathbf{x}_1)=0$ for any two points on it.
- **Projection** of $\mathbf{x}$ onto the hyperplane and **distance** from it:

```math
\mathrm{Proj}(\mathbf{x})=\mathbf{x}-\frac{\mathbf{w}^\top\mathbf{x}+b}{\lVert\mathbf{w}\rVert^2}\,\mathbf{w},\qquad \mathrm{dist}(\mathbf{x},hp)=\frac{\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{\lVert\mathbf{w}\rVert}
```

- **Classifier:** $h(\mathbf{x})=\operatorname{sign}(\mathbf{w}^\top\mathbf{x}+b)$, giving $+1$ if positive and $-1$ if $\le 0$. The positive half-space is where $\mathbf{w}^\top\mathbf{x}+b\gt 0$.

### 4.2 Separability, margin, and canonical form

- **Linearly separable:** some hyperplane gives $y_j(\mathbf{w}^\top\mathbf{x}_j+b)\gt 0$ for all $j$. Assume each class has at least one example; then $\mathbf{w}\neq\mathbf{0}$ automatically.
- **Geometric margin:** $\rho(\mathbf{w},b,\mathcal{D})=\min_j\frac{\lvert\mathbf{w}^\top\mathbf{x}_j+b\rvert}{\lVert\mathbf{w}\rVert}$.
- **Canonical form:** rescale so that $\min_j\lvert\mathbf{w}^\top\mathbf{x}_j+b\rvert=1$. Then the margin is $1/\lVert\mathbf{w}\rVert$.
- **Marginal hyperplanes:** $\mathbf{w}^\top\mathbf{x}+b=+1$ (positive) and $=-1$ (negative). Each is $1/\lVert\mathbf{w}\rVert$ from the decision hyperplane, so they are $2/\lVert\mathbf{w}\rVert$ apart.

### 4.3 Hard-margin SVM

Maximizing the margin over separating hyperplanes is equivalent to the following convex quadratic program (QP):

```math
(\mathbf{w}_{SVM},b_{SVM})=\arg\min_{\mathbf{w},b}\ \tfrac{1}{2}\lVert\mathbf{w}\rVert^2\quad\text{s.t.}\quad y_j(\mathbf{w}^\top\mathbf{x}_j+b)\ge 1\ \ \forall j
```

- **Derivation:** argmax of the margin $\to$ use canonical form so the margin is $1/\lVert\mathbf{w}\rVert$ $\to$ square and take reciprocals.
- **Solvers:** general QP solvers (slow), SMO, or the stochastic subgradient method in §4.7.

**Geometric characterization.** Let $C_+$ and $C_-$ be the convex hulls of the positive and negative points, and let $(\mathbf{x}_+,\mathbf{x}_-)=\arg\min_{\mathbf{u}\in C_+,\mathbf{v}\in C_-}\lVert\mathbf{u}-\mathbf{v}\rVert$ be the closest pair. The SVM hyperplane is the perpendicular bisector of the segment between them:

```math
\mathbf{w}_{SVM}=\frac{2(\mathbf{x}_+-\mathbf{x}_-)}{\lVert\mathbf{x}_+-\mathbf{x}_-\rVert^2},\qquad b_{SVM}=-\mathbf{w}_{SVM}^\top\frac{\mathbf{x}_++\mathbf{x}_-}{2}\qquad(\text{already in canonical form})
```

The margin is $\lVert\mathbf{x}_+-\mathbf{x}_-\rVert/2$, and the marginal hyperplanes are $\lVert\mathbf{x}_+-\mathbf{x}_-\rVert$ apart.

**Properties of the solution**
1. If the data are separable and each class is non-empty, the solution exists and is unique.
2. $\mathbf{w}_{SVM}=\sum_j\alpha_jy_j\mathbf{x}_j$ with $\alpha_j\ge 0$ and $\sum_j\alpha_jy_j=0$. This follows because $\mathbf{x}_\pm$ are convex combinations of the data.
3. **Support vectors** are the points with $\alpha_j\gt 0$. They lie on the marginal hyperplanes, with at least one on each.
4. $\mathbf{w}_{SVM}$ is unique, but the set of support vectors (the $\alpha_j$) need not be.

### 4.4 HW7.1 worked recipe

Data: positives $\mathbf{x}_A=(2,2)$ and $\mathbf{x}_B=(1,1)$; negatives $\mathbf{x}_C=(1,2)$ and $\mathbf{x}_D=(2,4)$.

1. **Sketch the hulls.** $C_+$ is the segment $[\mathbf{x}_A,\mathbf{x}_B]$, on the line $x_2=x_1$, so $\mathbf{w}_+=(1,-1)$ and $b_+=0$. $C_-$ is the segment $[\mathbf{x}_C,\mathbf{x}_D]$.
2. **Project candidate points onto the other hull** (point-to-segment: project onto the line, then clamp to the segment). $\mathrm{Proj}(\mathbf{x}_C)=(1,2)-\frac{1-2}{2}(1,-1)=(1.5,1.5)$, which lies on the segment. Also check vertex-to-vertex distances.
3. **Closest pair:** $\mathbf{x}_+=(1.5,1.5)$, $\mathbf{x}_-=\mathbf{x}_C$, at distance $1/\sqrt{2}$.
4. **Apply the formula:** $\mathbf{x}_+-\mathbf{x}_-=(0.5,-0.5)$ with squared norm $0.5$, so $\mathbf{w}=(2,-2)$ and $b=-\mathbf{w}^\top(1.25,1.75)=1$.
5. **Verify:** $f(\mathbf{x}_A)=f(\mathbf{x}_B)=+1$ and $f(\mathbf{x}_C)=-1$ (these three are on the marginal hyperplanes); $f(\mathbf{x}_D)=-3$. The marginal hyperplanes are $2/\lVert\mathbf{w}\rVert=2/\sqrt{8}=1/\sqrt{2}$ apart, matching $\lVert\mathbf{x}_+-\mathbf{x}_-\rVert$.

### 4.5 Soft-margin SVM (data not separable)

**Constrained form**, with slack variables $\xi_j$:

```math
\min_{\mathbf{w},b,\boldsymbol{\xi}}\ \tfrac{1}{2}\lVert\mathbf{w}\rVert^2+\mathrm{penalty}(\xi_1..\xi_n)\quad\text{s.t.}\quad y_j(\mathbf{w}^\top\mathbf{x}_j+b)\ge 1-\xi_j,\ \ \xi_j\ge 0
```

The penalty must be nonnegative, convex, and nondecreasing in each $\xi_j$. Options:
- scaled cumulative slack $C\sum_j\xi_j$;
- class-weighted $C_+\sum_{y_j=+1}\xi_j+C_-\sum_{y_j=-1}\xi_j$, balanced by setting $C_+n_+=C_-n_-=nC/2$;
- general weights $\sum_jC_j\xi_j$;
- $\ell^p$ slack $C\sum_j\xi_j^p$ with $p\ge 1$.

Tune $C$ by cross-validation. If the data are separable and any positive slack costs $+\infty$, this reduces to the hard-margin SVM.

**Unconstrained (hinge) form.** Each slack must satisfy $\xi_j\ge\max(0,1-y_jf(\mathbf{x}_j))$, and a nondecreasing penalty makes equality optimal, so:

```math
g(\mathbf{w},b)=\tfrac{1}{2}\lVert\mathbf{w}\rVert^2+C\sum_{j=1}^{n}\mathrm{hinge}\big(y_j(\mathbf{w}^\top\mathbf{x}_j+b)\big),\qquad \mathrm{hinge}(t)=\max(0,1-t)
```

**Reading the slack.** Let $t_j=y_j(\mathbf{w}^\top\mathbf{x}_j+b)$, so $\xi_j=\max(0,1-t_j)$:

| $t_j$ | $\xi_j$ | Status |
|---|---|---|
| $t_j\gt 1$ | $0$ | correct, outside the margin |
| $t_j=1$ | $0$ | on its marginal hyperplane |
| $0\lt t_j\lt 1$ | in $(0,1)$ | **outlier**, inside the margin but correctly classified |
| $t_j\le 0$ | $\ge 1$ | **outlier and misclassified** |

- An **outlier** is any point with $t_j\lt 1$. Not every outlier is misclassified.
- Point $j$ sits $\xi_j/\lVert\mathbf{w}\rVert$ beyond its own marginal hyperplane.
- **Effect of $C$:** larger $C$ means fewer violations and a narrower margin, approaching the hard-margin SVM. Smaller $C$ means a wider margin and more violations.

**Properties of the soft-margin solution**
- **Existence and uniqueness:** $g$ is convex in $(\mathbf{w},b)$ and strictly convex in $\mathbf{w}$. So $\mathbf{w}_{SVM}$ is unique, but **$b_{SVM}$ may not be**.
- **$\mathbf{w}_{SVM}$ lies in $\mathrm{Span}\lbrace\mathbf{x}_j\rbrace$.** Split $\mathbf{w}=\mathbf{w}_{\mathcal{S}}+\mathbf{w}_{\perp}$. The perpendicular part only adds to $\lVert\mathbf{w}\rVert^2$ and does not change any $\mathbf{w}^\top\mathbf{x}_j$, so the optimum has $\mathbf{w}_\perp=\mathbf{0}$.
- With weighted cumulative slack: $\mathbf{w}_{SVM}=\sum_j\alpha_jy_j\mathbf{x}_j$ with $\alpha_j\ge 0$ and $\sum_j\alpha_jy_j=0$. The support vectors need not be unique. There is at least one per class. **Every outlier is a support vector.** A support vector that is not an outlier lies on a marginal hyperplane.

### 4.6 Subgradients

- $\mathbf{v}$ is a **subgradient** of $f$ at $\mathbf{c}$ if $f(\mathbf{x})\ge f(\mathbf{c})+(\mathbf{x}-\mathbf{c})^\top\mathbf{v}$ for all $\mathbf{x}$.
- The **subdifferential** $\partial f(\mathbf{c})$ is the set of all subgradients. It equals $\lbrace\nabla f(\mathbf{c})\rbrace$ wherever $f$ is differentiable.
- A step along a negative subgradient can **increase** $f$, which is why the method's name puts "descent" in quotes.

```math
\partial\,\mathrm{hinge}(t)=\begin{cases}\lbrace -1\rbrace & t\lt 1\\ [-1,0] & t=1\\ \lbrace 0\rbrace & t\gt 1\end{cases}
\qquad\Rightarrow\qquad
\partial_{\boldsymbol{\theta}}\,\mathrm{hinge}(y\boldsymbol{\theta}^\top\mathbf{x}^{\text{ext}})\ni\begin{cases}-y\,\mathbf{x}^{\text{ext}} & y\boldsymbol{\theta}^\top\mathbf{x}^{\text{ext}}\lt 1\\ \mathbf{0} & \text{otherwise}\end{cases}
```

### 4.7 Stochastic subgradient "descent" for the soft-margin SVM (HW7)

```text
init θ = [w; b] = 0
for t = 1..t_max:
    pick j uniformly from {1..n}
    v = [w; 0]                                   # gradient of ½||w||² (b is NOT regularized)
    if y_j θᵀx_j^ext < 1:  v ← v − n C_j y_j x_j^ext
    θ ← θ − s_t v
```

- HW7 hyperparameters: $t_{\max}=2\times 10^5$, $s_t=10/t$, $C=1.2$.
- This converges to a global minimum under Robbins–Monro step sizes and other technical conditions.

### 4.8 Multiclass SVM (all classes learned jointly)

```math
\min_{\boldsymbol{\Theta},\boldsymbol{\xi}}\ \tfrac{1}{2}\sum_{k=1}^{m}\lVert\mathbf{w}_k\rVert^2+\mathrm{penalty}(\boldsymbol{\xi})\quad\text{s.t.}\quad(\boldsymbol{\theta}_{y_j}-\boldsymbol{\theta}_\ell)^\top\mathbf{x}_j^{\text{ext}}\ge 1-\xi_j\ \ \forall j,\ \forall\ell\neq y_j;\quad\xi_j\ge 0
```

with decision rule $h(\mathbf{x})=\arg\max_k\boldsymbol{\theta}_k^\top\mathbf{x}^{\text{ext}}$.

> **Intuition (race track):** the hard-margin SVM lays the widest straight track it can between the red cones and the blue cones. Only the cones touching the track edges (the support vectors) matter. You could move any other cone without crossing an edge and the track would not change.

---

## 5. Multiclass classifiers from binary classifiers

*Lecture 15 · HW7*

- **Standalone** multiclass methods (multiclass SVM, multiclass logistic) learn all class parameters jointly.
- **Combined (aggregated)** methods train binary classifiers independently and then combine them. Error-Correcting Output Codes (ECOC) is the general framework; OVR and AP are special cases.

| | One-vs-Rest (OVR, also called one-vs-all) | All-Pairs (AP, also called one-vs-one) |
|---|---|---|
| Number of binary classifiers | $m$ | $\binom{m}{2}=m(m-1)/2$ |
| Training data for each | all $n$ examples: class $\ell$ labeled $+1$, the rest $-1$ | only the examples from classes $k$ and $\tilde{k}$ (about $2n/m$) |
| How decisions are combined | $\arg\max_\ell f_\ell(\mathbf{x})$ (scores) | majority vote over pairwise wins |
| Problems | imbalanced training sets ($n/m$ vs. $n(m-1)/m$); scores not calibrated (each classifier solves a different task); regions where the signs alone are ambiguous | ties (break them with a rule, e.g. scores); fewer examples per classifier |
| Advantages | few classifiers | balanced training sets; no calibration problem; each classifier trains fast |
| Training cost | $O(mn^{\gamma})$ | $O\big(m^2(n/m)^{\gamma}\big)=O(m^{2-\gamma}n^{\gamma})$ |
| Test cost | $O(mc_{\text{test}})$ | $O(m^2c_{\text{test}})$ |

- $O(L^{\gamma})$ is the cost of training one binary classifier on $L$ examples. For SVMs $\gamma\in[2,3]$, so **AP can train faster than OVR**.
- Counts: $m=3$ gives 3 classifiers for both methods; $m=10$ gives 10 for OVR and 45 for AP.

**HW7.2 (Iris, features $x_2$ and $x_4$):** classes 1–2 and 1–3 are linearly separable (CCR 1). Classes 2–3 overlap slightly (training CCR about 0.93). The AP combination reached training CCR 0.9524 and test CCR 0.9778, close to the logistic classifier from HW6. Different algorithms can perform about the same. The decision boundaries are piecewise linear.

---

## 6. Kernel methods

*Lectures 16–17 · HW8*

### 6.1 Motivation

Linear rules work when the data are nearly linearly separable (classification), the label is nearly linear in the features (regression), the clusters are compact spheres (clustering), or the data lie near a linear subspace (dimensionality reduction). Otherwise, map the features through some $\boldsymbol{\phi}:\mathbb{R}^d\to\mathbb{R}^{d'}$ so that the rule becomes linear in $\boldsymbol{\phi}(\mathbf{x})$.

- **Polynomial regression:** use $\boldsymbol{\phi}(x)=(x,x^2,\dots,x^d)$.
- **Circular boundary:** $(x_1-a_1)^2+(x_2-a_2)^2\gtrless r^2$ is linear in $\boldsymbol{\phi}(\mathbf{x})=(x_1^2,x_2^2,x_1,x_2)$ with $\mathbf{w}=(1,1,-2a_1,-2a_2)$ and $b=a_1^2+a_2^2-r^2$.

**Problems with explicit $\boldsymbol{\phi}$:**
1. Choosing $\boldsymbol{\phi}$ by hand. (Neural networks learn it instead.)
2. Computation, since often $d'\gg d$.
3. Statistics: when $d'\gg n$ the learned parameters have high variance.

**The kernel trick fixes 2 and 3:**
- the number of parameters drops from $d'$ to $n$;
- $\boldsymbol{\phi}$ is never computed;
- the cost does not depend on $d'$, which can even be infinite.

### 6.2 The kernel method

1. **Reformulate** learning and prediction so they use only the labels and pairwise inner products $\langle\mathbf{x}_j,\mathbf{x}_{j'}\rangle$ and $\langle\mathbf{x}_{\text{test}},\mathbf{x}_j\rangle$.
2. **Choose** a qualified kernel $K(\mathbf{u},\mathbf{v})=\langle\boldsymbol{\phi}(\mathbf{u}),\boldsymbol{\phi}(\mathbf{v})\rangle$ that can be evaluated in $O(d)$ time.
3. **Replace** every inner product with a kernel evaluation.
4. **Solve.**

### 6.3 Representer theorem: when step 1 is possible

**Sufficient conditions:**
1. The decision rule depends on $\mathbf{x}_{\text{test}}$ only through $\langle\mathbf{x}_{\text{test}},\mathbf{w}_\ell^{\star}\rangle$ (and $\mathbf{b}^{\star}$).
2. The parameters minimize a cost of the form

```math
\mathrm{cost}=\rho\big(\lVert\mathbf{w}_1\rVert^2,\dots,\lVert\mathbf{w}_k\rVert^2\big)+\psi\big(\lbrace\langle\mathbf{x}_j,\mathbf{w}_\ell\rangle\rbrace_{j,\ell},\ \mathbf{b},\ y_1..y_n\big),\qquad\rho\ \text{nondecreasing in each argument}
```

**Conclusion:** each $\mathbf{w}_\ell^{\star}$ lies in $\mathrm{Span}\lbrace\mathbf{x}_1..\mathbf{x}_n\rbrace$, i.e. $\mathbf{w}_\ell=\mathbb{X}\boldsymbol{\alpha}_\ell$. Removing the component of $\mathbf{w}_\ell$ perpendicular to the span lowers $\rho$ and leaves $\psi$ unchanged. Substituting gives:

```math
\lVert\mathbf{w}_\ell\rVert^2=\boldsymbol{\alpha}_\ell^\top\,\mathbb{X}^\top\mathbb{X}\,\boldsymbol{\alpha}_\ell,\qquad \langle\mathbf{x}_j,\mathbf{w}_\ell\rangle=\boldsymbol{\alpha}_\ell^\top\,\mathbb{X}^\top\mathbf{x}_j,\qquad \langle\mathbf{x}_{\text{test}},\mathbf{w}_\ell\rangle=\boldsymbol{\alpha}_\ell^\top\,\mathbb{X}^\top\mathbf{x}_{\text{test}}
```

**Kernelize** by substituting $\mathbb{X}^\top\mathbb{X}\to\mathbb{K}$, where $\mathbb{K}_{ij}=K(\mathbf{x}_i,\mathbf{x}_j)$ is $n\times n$, and $\mathbb{X}^\top\mathbf{x}_{\text{test}}\to\mathbb{K}_{\mathbf{x}_{\text{test}}}=[K(\mathbf{x}_1,\mathbf{x}_{\text{test}})\ \cdots\ K(\mathbf{x}_n,\mathbf{x}_{\text{test}})]^\top$.

### 6.4 Kernel functions

| Kernel | Formula | Feature map |
|---|---|---|
| (affine) linear | $c+\mathbf{u}^\top\mathbf{v}$, $c\ge 0$ | $(\mathbf{u},\sqrt{c})$ |
| polynomial | $(c+\mathbf{u}^\top\mathbf{v})^L$, $c\ge 0$, integer $L$ | all monomials of degree up to $L$ (finite dimension) |
| exponential | $\exp(\mathbf{u}^\top\mathbf{v}/\sigma^2)$ | infinite dimension (power series of $e^t$) |
| Gaussian / RBF | $\exp\left(-\lVert\mathbf{u}-\mathbf{v}\rVert^2/(2\sigma^2)\right)$ | infinite dimension; $K(\mathbf{u},\mathbf{u})=1$ |

**Validity (Mercer-type characterization).** $K$ is an inner product $\langle\boldsymbol{\phi}(\mathbf{u}),\boldsymbol{\phi}(\mathbf{v})\rangle$ for some $\boldsymbol{\phi}$ if and only if:
1. $K$ is symmetric, and
2. for every $n$ and every choice of $\mathbf{x}_1..\mathbf{x}_n$, the Gram matrix $\mathbb{K}$ is positive semidefinite.

A quick way to show a kernel is **invalid**: find some $K(\mathbf{u},\mathbf{u})\lt 0$, or a $2\times 2$ Gram matrix with negative determinant.

**Building new kernels from valid ones** (each rule keeps both qualifications):

| Operation | New kernel | New feature map |
|---|---|---|
| nonnegative scaling, $c\ge 0$ | $cK$ | $\sqrt{c}\boldsymbol{\phi}$ |
| separable multiplication | $g(\mathbf{u})g(\mathbf{v})K(\mathbf{u},\mathbf{v})$ | $g(\mathbf{u})\boldsymbol{\phi}(\mathbf{u})$ |
| sum | $K_1+K_2$ | stack $[\boldsymbol{\phi}_1;\boldsymbol{\phi}_2]$; dimensions add |
| product | $K_1K_2$ | all products $\phi_{1i}\phi_{2i'}$; dimensions multiply |
| power series with coefficients $a_i\ge 0$ | $g(K)=\sum_i a_iK^i$ | infinite dimension if infinitely many $a_i\neq 0$ (e.g. $e^{K}$) |
| normalization | $K(\mathbf{u},\mathbf{v})/\sqrt{K(\mathbf{u},\mathbf{u})K(\mathbf{v},\mathbf{v})}$ | separable multiplication with $g=1/\sqrt{K(\mathbf{u},\mathbf{u})}$; values lie in $[-1,1]$ |

**The RBF kernel is the normalized exponential kernel** (worth knowing how to show):

```math
\frac{K_{\exp}(\mathbf{u},\mathbf{v})}{\sqrt{K_{\exp}(\mathbf{u},\mathbf{u})K_{\exp}(\mathbf{v},\mathbf{v})}}=\exp\left(\frac{\mathbf{u}^\top\mathbf{v}}{\sigma^2}-\frac{\lVert\mathbf{u}\rVert^2}{2\sigma^2}-\frac{\lVert\mathbf{v}\rVert^2}{2\sigma^2}\right)=\exp\left(-\frac{\lVert\mathbf{u}-\mathbf{v}\rVert^2}{2\sigma^2}\right)
```

**Explicit feature maps for $d=2$ (HW8.1b):**

```math
(1+\mathbf{u}^\top\mathbf{v})^2=\boldsymbol{\phi}(\mathbf{u})^\top\boldsymbol{\phi}(\mathbf{v}),\quad \boldsymbol{\phi}(\mathbf{x})=\big(x_1^2,\ x_2^2,\ \sqrt{2}x_1x_2,\ \sqrt{2}x_1,\ \sqrt{2}x_2,\ 1\big)^\top\in\mathbb{R}^6
```

```math
K_{\text{product}}(\mathbf{u},\mathbf{v})=u_1u_2v_1v_2=\phi(\mathbf{u})\phi(\mathbf{v}),\quad \phi(\mathbf{x})=x_1x_2\in\mathbb{R}
```

- To check the first: expand $(1+u_1v_1+u_2v_2)^2$ and match terms. Computing it via the kernel takes 3 products and 2 sums; via the explicit 6-D map it takes 11 products and 5 sums.
- In general, $(c+\mathbf{u}^\top\mathbf{v})^L$ in $d$ dimensions has $\binom{d+L}{L}$ features.

### 6.5 Kernelized algorithms

**(a) Kernel kNN.** Only the distances change:

```math
\lVert\boldsymbol{\phi}(\mathbf{x}_j)-\boldsymbol{\phi}(\mathbf{x})\rVert^2=K(\mathbf{x}_j,\mathbf{x}_j)-2K(\mathbf{x}_j,\mathbf{x})+K(\mathbf{x},\mathbf{x})
```

*Trap:* with the RBF kernel this distance equals $2-2e^{-\lVert\mathbf{x}_j-\mathbf{x}\rVert^2/(2\sigma^2)}$, which increases with the Euclidean distance. So RBF-kernel kNN picks exactly the same neighbors as ordinary kNN.

**(b) Kernel SVM (HW8.2).** Write $\mathbf{w}=\mathbb{X}\boldsymbol{\alpha}$, which is a different $\boldsymbol{\alpha}$ from the $\alpha_jy_j$ form in §4, and let $\boldsymbol{\psi}=[\boldsymbol{\alpha};\ b]$. Define $\mathbb{K}_j^{\text{ext}}=[\mathbb{K}_j;\ 1]$, where $\mathbb{K}_j$ is column $j$ of $\mathbb{K}$.

```math
g(\boldsymbol{\psi})=\tfrac{1}{2}\boldsymbol{\psi}^\top\begin{bmatrix}\mathbb{K}&\mathbf{0}\\ \mathbf{0}^\top&0\end{bmatrix}\boldsymbol{\psi}+\sum_{j=1}^{n}C\,\mathrm{hinge}\big(y_j\,\boldsymbol{\psi}^\top\mathbb{K}_j^{\text{ext}}\big),\qquad
h(\mathbf{x})=\operatorname{sign}\big(\boldsymbol{\psi}^\top\mathbb{K}_{\mathbf{x}}^{\text{ext}}\big)=\operatorname{sign}\Big(\sum_i\alpha_iK(\mathbf{x}_i,\mathbf{x})+b\Big)
```

SSGD: let $\mathbf{v}=\operatorname{blkdiag}(\mathbb{K},0)\boldsymbol{\psi}$; if $y_j\boldsymbol{\psi}^\top\mathbb{K}_j^{\text{ext}}\lt 1$, set $\mathbf{v}\leftarrow\mathbf{v}-nCy_j\mathbb{K}_j^{\text{ext}}$; then $\boldsymbol{\psi}\leftarrow\boldsymbol{\psi}-s_t\mathbf{v}$.
- HW8 settings: $t_{\max}=1000$, $s_t=0.256/t$, $nC=256$, RBF with $\sigma=0.5$, two-rings data.
- The normalized cost started at 256, shot up (to about $1.3\times 10^6$) over the first several iterations, then fell sharply and settled below 1.
- The final training confusion matrix had 10 of 200 points wrong (CCR 0.95). The boundary was a smooth closed curve, but not a circle.

**(c) Kernel k-means (HW8.3).** Write each center as $\boldsymbol{\mu}_\ell=\mathbb{X}\mathbf{u}_\ell$ and each point as $\mathbf{x}_j=\mathbb{X}\mathbf{e}_j$.

```math
\lVert\mathbf{x}_j-\boldsymbol{\mu}_\ell\rVert^2=(\mathbf{e}_j-\mathbf{u}_\ell)^\top\mathbb{K}(\mathbf{e}_j-\mathbf{u}_\ell)=\mathbb{K}_{jj}-2(\mathbb{K}\mathbf{u}_\ell)_j+\mathbf{u}_\ell^\top\mathbb{K}\mathbf{u}_\ell
```

- **Assignment step:** $y_j=\arg\min_\ell(\mathbf{e}_j-\mathbf{u}_\ell)^\top\mathbb{K}(\mathbf{e}_j-\mathbf{u}_\ell)$.
- **Update step:** $\mathbf{u}_\ell=\frac{1}{n_\ell}\sum_{j:y_j=\ell}\mathbf{e}_j$, or $\mathbf{0}$ if the cluster is empty.
- **Test point:** $\arg\min_\ell\ \mathbf{u}_\ell^\top\mathbb{K}\mathbf{u}_\ell-2\mathbf{u}_\ell^\top\mathbb{K}_{\mathbf{x}}$.
- With an RBF kernel ($\sigma^2=0.16$) it separates the two concentric rings, where ordinary k-means fails (HW4).

**(d) Kernel ridge regression.** Use the identity $A^\top(\lambda I_d+AA^\top)^{-1}=(\lambda I_n+A^\top A)^{-1}A^\top$ with $A=\tilde{\mathbb{X}}$:

```math
h_{\text{ridge}}(\mathbf{x})=\mathbb{Y}C_n\big(\lambda I_n+C_n\mathbb{K}C_n\big)^{-1}C_n\Big(\mathbb{K}_{\mathbf{x}}-\tfrac{1}{n}\mathbb{K}\mathbf{1}_n\Big)+\tfrac{1}{n}\mathbb{Y}\mathbf{1}_n
```

**(e) Kernel PCA** (via dual PCA). Let $(\lambda_\ell,\mathbf{v}_\ell)$ be the top $k$ eigenpairs of $\frac{1}{n}C_n\mathbb{K}C_n$. Then:

```math
\hat{\mathbf{y}}(\mathbf{x})=\operatorname{diag}\Big(\tfrac{1}{\sqrt{n\lambda_1}},\dots,\tfrac{1}{\sqrt{n\lambda_k}}\Big)\begin{bmatrix}\mathbf{v}_1^\top\\ \vdots\\ \mathbf{v}_k^\top\end{bmatrix}C_n\Big(\mathbb{K}_{\mathbf{x}}-\tfrac{1}{n}\mathbb{K}\mathbf{1}_n\Big)
```

**(f) Also kernelizable** (left as HW exercises): two-class LDA, multiclass logistic regression, multiclass SVM.

### 6.6 HW8.1: choosing a kernel for a dataset

| Kernel | Dataset 1: concentric rings | Dataset 2: opposite quadrants share a class (XOR) |
|---|---|---|
| linear | ✗ | ✗ |
| quadratic $(1+\mathbf{u}^\top\mathbf{v})^2$ | ✓ via $w_1=w_2=1$, $b=-r^2$, giving $\operatorname{sign}(x_1^2+x_2^2-r^2)$ | ✓ via $w_3=1/\sqrt{2}$, giving $\operatorname{sign}(x_1x_2)$ |
| product $u_1u_2v_1v_2$ | ✗ (the classes overlap in $x_1x_2$) | ✓ $\operatorname{sign}(x_1x_2)$ |
| RBF | ✓ | ✓ |

**How to reason through it:** write the ideal boundary as a polynomial in $\mathbf{x}$ and check whether it is linear in the kernel's $\boldsymbol{\phi}$. The RBF kernel behaves like an infinite-degree polynomial, and also like a weighted-neighbor (kernel density) classifier.

**Effect of $\sigma$ (general intuition):** a small $\sigma$ gives very local, wiggly boundaries that risk overfitting. A large $\sigma$ gives smooth boundaries that approach a low-order fit.

> **Intuition (guitar):** run two notes through a square-law amp stage, $(a\cos\omega_1t+b\cos\omega_2t)^2$. Out come $2\omega_1$, $2\omega_2$, and $\omega_1\pm\omega_2$, tones that weren't in the input. The quadratic kernel does the same thing to features: it creates $x_1^2$, $x_2^2$, and $x_1x_2$, the degree-2 "intermodulation products". A circle or XOR boundary is linear in those new features.

---

## 7. Neural networks

*Lectures 18–19 · HW9*

### 7.1 Basics

- **Kernel methods** fix $\boldsymbol{\phi}$ through the choice of $K$. **Neural networks learn $\boldsymbol{\phi}$** (the representation map) together with the predictor $(\mathbf{w},b)$.
- **Neuron:** $\mathbf{x}\mapsto\sigma(\mathbf{w}^\top\mathbf{x}+b)$. Rosenblatt's perceptron uses $\sigma=\operatorname{sign}$.
- **Activations:**
  - identity;
  - sign;
  - ReLU $\max(0,t)$, with derivative $\mathbf{1}(t\gt 0)$;
  - logistic $\frac{1}{1+e^{-t}}$;
  - the threshold $\mathbf{1}(t\ge 0)$, used in the Boolean proof.
- **Architectures:**
  - undirected (Boltzmann machines, Markov random fields);
  - recurrent, i.e. with cycles (LSTMs);
  - **feed-forward (FFNN):** a directed acyclic graph, e.g. MLPs and CNNs. This course focuses on these.
- **FFNN measurements:**
  - **depth** = number of layers of weights;
  - **width** = largest number of nodes in any layer;
  - **size** = total number of nodes, counting the input nodes and the constant-1 node.
  - Slide example: depth 3, width 5, size $5+3+3+2=13$.
- An **MLP** has at least one hidden layer, and every hidden layer is fully connected. A **deep** network has dozens to hundreds of hidden layers.
- A missing edge means that weight is fixed at 0.

### 7.2 Universal approximation

**Boolean functions.** Any $f:\lbrace -1,1\rbrace^d\to\lbrace -1,1\rbrace$ can be built with depth 2 and the threshold activation $\sigma(t)=\mathbf{1}(t\ge 0)$:

```math
\mathbf{u}^\top\mathbf{x}=\begin{cases}d & \mathbf{x}=\mathbf{u}\\ \le d-2 & \mathbf{x}\neq\mathbf{u}\end{cases}
\ \Rightarrow\ \sigma(\mathbf{u}^\top\mathbf{x}-d+1)=\mathbf{1}(\mathbf{x}=\mathbf{u})
\ \Rightarrow\ f(\mathbf{x})=-1+\sum_{i=1}^{k}2\,\sigma(\mathbf{w}_i^\top\mathbf{x}-d+1),\quad\lbrace\mathbf{w}_i\rbrace=\lbrace\mathbf{u}:f(\mathbf{u})=1\rbrace
```

This can need $2^d$ neurons, and the exponential size is unavoidable for some functions: no smaller network can express **all** Boolean functions.

**Continuous functions.** Any continuous $f:[a,A]^d\to\mathbb{R}$ can be approximated to any accuracy $\epsilon$ by a one-hidden-layer MLP

```math
h_{MLP}(\mathbf{x})=c_0+\sum_{i=1}^{k}c_i\,\sigma(\mathbf{w}_i^\top\mathbf{x}+b_i)
```

where $\sigma$ is either nondecreasing with finite limits at $\pm\infty$, or ReLU. The result extends to piecewise-continuous vector-valued functions, except near the jumps.

**Continuous piecewise-linear functions of one variable** can be represented **exactly** by a depth-2 ReLU network. Start from the value on the left and add one ReLU at each knot $k_i$, weighted by the change in slope $\Delta s_i$:

```math
f(x)=f(a)+s_1\,\mathrm{ReLU}(x-a)+\sum_i(\Delta s_i)\,\mathrm{ReLU}(x-k_i)
```

*Slide example:* slopes $0\to 2\to -3\to -\tfrac{1}{2}\to 0$ at knots $0,1,2,4$. If $h(x)=0$ for $x\le 0$:

```math
h(x)=2\,\mathrm{ReLU}(x)-5\,\mathrm{ReLU}(x-1)+2.5\,\mathrm{ReLU}(x-2)+0.5\,\mathrm{ReLU}(x-4)
```

Check: $h(1)=2$, $h(2)=-1$, $h(4)=-2$, and the slope after 4 is $2-5+2.5+0.5=0$.

**HW9.2:** $\max\lbrace 2,\lvert x\rvert+1\rbrace=\mathrm{ReLU}(x+1)+\mathrm{ReLU}(-x+1)$, so $(\beta_1,\gamma_1)=(1,1)$ and $(\beta_2,\gamma_2)=(1,-1)$.

**Useful ReLU identities:**
- $x=\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$
- $\lvert x\rvert=\mathrm{ReLU}(x)+\mathrm{ReLU}(-x)$
- $\max(a,b)=b+\mathrm{ReLU}(a-b)$
- $\min(a,b)=a-\mathrm{ReLU}(a-b)$

### 7.3 Training

```math
\mathcal{W}^{\star}=\arg\min_{\mathcal{W}}\ \sum_{e\in\mathcal{E}}\rho(w_e)+\frac{1}{n}\sum_{j=1}^{n}\ell\big(h_{\mathcal{W}}(\mathbf{x}_j),\mathbf{y}_j\big),\qquad\text{e.g.}\ \rho(t)=\tfrac{\lambda}{2}t^2
```

- **The cost is non-convex**, because of the nonlinear activations and the layering. No tractable algorithm is guaranteed to find the global minimum. In practice, SGD and its variants work well.
- **Why SGD works in practice:**
  - each step is cheap;
  - it makes progress before a full pass over the data;
  - large datasets are redundant, so a few samples give a good gradient estimate;
  - the gradient noise acts as a regularizer;
  - the noise helps it escape shallow local minima and saddle points.
- **Stochastic subgradient training loop:**
  - initialize $w_e\sim\mathrm{Unif}[-c,c]$ with $c=\sqrt{3/\text{in-degree of the destination node}}$, which gives weight variance $1/\text{in-degree}$;
  - pick an example $j$;
  - compute $\partial g/\partial w_e=\rho'(w_e)+\partial\ell/\partial w_e$ by backpropagation;
  - update $w_e\leftarrow w_e-\eta_t\partial g/\partial w_e$.

### 7.4 Backpropagation

**Chain rule:** if $\ell=f(z_1..z_K)$ and each $z_k$ depends on $w_i$, then $\frac{\partial\ell}{\partial w_i}=\sum_k\frac{\partial\ell}{\partial z_k}\frac{\partial z_k}{\partial w_i}$.

**Fully connected layer** with $\mathbf{u}=W\mathbf{s}$ (pre-activation) and $\mathbf{v}=\boldsymbol{\sigma}(\mathbf{u})$ (post-activation):

```math
\frac{\partial\ell}{\partial u_i}=\sigma_i'(u_i)\frac{\partial\ell}{\partial v_i},\quad
\frac{\partial\ell}{\partial s_j}=\sum_i w_{ij}\frac{\partial\ell}{\partial u_i},\quad
\frac{\partial\ell}{\partial w_{ij}}=s_j\frac{\partial\ell}{\partial u_i}
\qquad\Longleftrightarrow\qquad
\nabla_{\mathbf{u}}\ell=\operatorname{diag}(\boldsymbol{\sigma}'(\mathbf{u}))\nabla_{\mathbf{v}}\ell,\quad
\nabla_{\mathbf{s}}\ell=W^\top\nabla_{\mathbf{u}}\ell,\quad
\nabla_W\ell=(\nabla_{\mathbf{u}}\ell)\,\mathbf{s}^\top
```

**Procedure:**
1. **Forward pass:** store every pre-activation $u$ and every output $s$.
2. **Backward pass:** start from $\partial\ell/\partial\hat{y}$ and work back layer by layer.
3. A ReLU passes the gradient through only if $u\gt 0$.
4. A **shared weight** collects the sum of the gradient contributions from every edge that uses it.

**Worked example 1 (from the slides).**
- Setup: $x=2$, $y=0$, $\ell=(\hat{y}-y)^2$. $u_1=w_1x+w_2$ and $u_2=w_2x+w_1$, so $w_1$ and $w_2$ are each shared. $s_i=\mathrm{ReLU}(u_i)$ and $\hat{y}=w_3s_1+w_4s_2$. Weights: $w_2=-1$, all others $+1$.
- Forward: $u_1=1$, $u_2=-1$; $s_1=1$, $s_2=0$; $\hat{y}=1$.
- Backward:
  - $\partial\ell/\partial\hat{y}=2(\hat{y}-y)=2$
  - $\partial\ell/\partial w_3=s_1\cdot 2=2$ and $\partial\ell/\partial w_4=s_2\cdot 2=0$
  - $\partial\ell/\partial s_1=w_3\cdot 2=2$, so $\partial\ell/\partial u_1=2\cdot\mathbf{1}(u_1\gt 0)=2$
  - $\partial\ell/\partial s_2=w_4\cdot 2=2$, so $\partial\ell/\partial u_2=2\cdot\mathbf{1}(u_2\gt 0)=0$
  - $\partial\ell/\partial w_1=x\partial\ell/\partial u_1+\partial\ell/\partial u_2=4$
  - $\partial\ell/\partial w_2=\partial\ell/\partial u_1+x\partial\ell/\partial u_2=2$

**Worked example 2 (HW9.1 autoencoder, 3 → 2 → 3, ReLU everywhere, $\ell=\sum_i(\hat{x}_i-x_i)^2$).**
- Input $\mathbf{x}=(1,-1,1)$. Weights $w_4=w_7=w_{11}=-1$, all others $+1$. Here $w_7,w_8,w_9$ connect $y_1$ to $u_3,u_4,u_5$, and $w_{10},w_{11},w_{12}$ connect $y_2$ to $u_3,u_4,u_5$.
- Forward:
  - $u_1=x_1+x_2+x_3=1$ and $u_2=x_1-x_2+x_3=3$, so $y=(1,3)$.
  - $u_3=-y_1+y_2=2$, $u_4=y_1-y_2=-2$, $u_5=y_1+y_2=4$, so $\hat{\mathbf{x}}=(2,0,4)$.
- Backward:
  - $\partial\ell/\partial\hat{\mathbf{x}}=2(\hat{\mathbf{x}}-\mathbf{x})=(2,2,6)$
  - $\partial\ell/\partial u_3=2$, $\partial\ell/\partial u_4=0$ (ReLU off), $\partial\ell/\partial u_5=6$
  - $\partial\ell/\partial w_7=y_1\cdot 2=2$, $\partial\ell/\partial w_8=0$, $\partial\ell/\partial w_9=6$
  - $\partial\ell/\partial w_{10}=y_2\cdot 2=6$, $\partial\ell/\partial w_{11}=0$, $\partial\ell/\partial w_{12}=18$
  - $\partial\ell/\partial y_1=(-1)(2)+(1)(0)+(1)(6)=4$
  - $\partial\ell/\partial y_2=(1)(2)+(-1)(0)+(1)(6)=8$

> **Intuition (watch movement):** backprop is a gear train. How fast the seconds hand turns relative to the barrel is the **product** of the gear ratios along the train. The chain rule multiplies local derivatives along each path in the same way. When a wheel drives two trains (fan-out or a shared weight), the contributions **add**. A ReLU that is off is a disengaged clutch: nothing downstream feels any change, so the gradient is 0. A long train of small ratios makes the motion vanish, which is the vanishing-gradient problem.

### 7.5 Convolutional layers

- **Convolution = filtering** (a sliding weighted sum) **plus downsampling** (the stride). The filter weights are shared across positions, so there are few parameters.
- **1-D slide example:** input $s_1..s_5$, zero-padding 1, filter $(w_1,w_2,w_3)$, stride 2, giving 3 outputs:
  - $u_1=w_2s_1+w_3s_2$
  - $u_2=w_1s_2+w_2s_3+w_3s_4$
  - $u_3=w_1s_4+w_2s_5$
  - The receptive fields are $\lbrace s_1,s_2\rbrace$, $\lbrace s_2,s_3,s_4\rbrace$, and $\lbrace s_4,s_5\rbrace$.
- **Output length** (standard formula, consistent with the example): $\left\lfloor\frac{N+2P-F}{S}\right\rfloor+1=\left\lfloor\frac{5+2-3}{2}\right\rfloor+1=3$.
- **Note:** this "convolution" is a centered sliding correlation. It does not flip the filter, and each output uses later inputs, so it is **not causal**, unlike the causal LTI filters of a signals course.
- **Max-pooling** replaces each window with its maximum. A **CNN** is an FFNN whose hidden layers are convolution plus downsampling or max-pooling.
- **Backprop through a convolution:** $\partial\ell/\partial w_k=\sum_i(\partial\ell/\partial u_i)\cdot(\text{the input that multiplies } w_k \text{ in output } i)$.

### 7.6 Training deep networks

- **Exploding and vanishing gradients:** the chain rule multiplies layer after layer of factors, so the gradients in early layers can blow up or shrink to nothing.
  - For exploding gradients: gradient clipping, or a weight penalty $\lambda\lVert\mathbf{w}\rVert_2^2$ or $\lambda\lVert\mathbf{w}\rVert_1$.
  - For vanishing gradients: Leaky ReLU and similar activations, or skip (residual) connections as in ResNet.
- **Optimizers:**
  - plain SGD: $\mathcal{W}\leftarrow\mathcal{W}-\eta\nabla g$;
  - **momentum:** $\mathbf{v}\leftarrow\gamma\mathbf{v}+\eta\nabla g$, then $\mathcal{W}\leftarrow\mathcal{W}-\mathbf{v}$. This smooths the noise and reduces oscillation;
  - Adagrad (a learning rate computed from past gradients), RMSProp, AdaDelta, **Adam**, and mini-batch versions of all of these.
- **Preventing overfitting:**
  - $\ell_1$ or $\ell_2$ weight penalties;
  - **dropout** (randomly mute neurons during training);
  - **early stopping** (check validation error after each epoch and stop when it starts rising);
  - **batch normalization**;
  - **data augmentation**.
- **HW9.3 (two-rings data; Adam, mini-batch 10, 200 epochs, learning rate 0.01):**
  - 2 hidden ReLU neurons: about 81% train and 87.5% test accuracy.
  - 10 neurons: about 98% train and 97.5% test.
  - A bigger network can represent every function the smaller one can, and more.

> **Intuition (momentum):** a race car carries speed through a chicane instead of reacting to every bump in the road. Momentum averages out noisy gradient "bumps", so the path stops zig-zagging across the track.

---

## 8. Comparing the methods

### 8.1 Linear classifiers side by side

| Method | Learning criterion | Convex? | How it's solved | Unique? | Notes |
|---|---|---|---|---|---|
| LDA | maximize SNR $\frac{(\mathbf{w}^\top(\hat{\boldsymbol{\mu}}_2-\hat{\boldsymbol{\mu}}_1))^2}{\mathbf{w}^\top\hat{S}_{\text{avg}}\mathbf{w}}$ | — | closed form for $\mathbf{w}$; search for $b$ by CCR | direction unique (if $\hat{S}_{\text{avg}}$ invertible) | uses only means and covariances; sensitive to outliers |
| Logistic | minimize NLL $+\lambda\sum\lVert\boldsymbol{\theta}\rVert^2$ | yes (strictly, with $\lambda\gt 0$) | GD or SGD | yes with $\lambda\gt 0$; without it, only up to a common shift (and may diverge) | outputs probabilities |
| Hard-margin SVM | maximize the margin | yes (QP) | QP, SMO, or geometry | yes, if separable | only support vectors matter |
| Soft-margin SVM | $\frac{1}{2}\lVert\mathbf{w}\rVert^2+C\sum\mathrm{hinge}$ | yes | stochastic subgradient | $\mathbf{w}$ unique; $b$ may not be | $C$ trades margin width against violations |
| Kernel SVM | same, with $\mathbb{K}$ | yes in $\boldsymbol{\psi}$ (since $\mathbb{K}\succeq 0$) | stochastic subgradient on $\boldsymbol{\psi}$ | — | $n+1$ parameters; nonlinear boundary |
| Neural network | regularized empirical loss | **no** | backprop plus SGD/Adam | no | learns $\boldsymbol{\phi}$ |

### 8.2 Losses as functions of the margin $t=yf(\mathbf{x})$ (sketch these)

| Loss | Formula | Value at $t=0$ | Notes |
|---|---|---|---|
| 0-1 | $\mathbf{1}(t\le 0)$ | 1 | not convex; the ideal criterion |
| hinge | $\max(0,1-t)$ | 1 | convex upper bound on 0-1; zero for $t\ge 1$; kink at $t=1$ |
| logistic (base 2) | $\log_2(1+e^{-t})$ | 1 | smooth convex upper bound on 0-1; never exactly 0 |
| squared ($y=\pm 1$) | $(1-t)^2$ | 1 | also penalizes $t\gt 1$ (points that are "too correct") |

### 8.3 Per-sample update formulas

| Method | Per-sample step (sample $j$) |
|---|---|
| Logistic | $\boldsymbol{\theta}_k\leftarrow\boldsymbol{\theta}_k-s_t\big[2\lambda\boldsymbol{\theta}_k+n(p_k-\mathbf{1}(k=y_j))\mathbf{x}_j^{\text{ext}}\big]$ |
| SVM | $\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-s_t\big[(\mathbf{w};0)-nCy_j\mathbf{x}_j^{\text{ext}}\mathbf{1}(y_j\boldsymbol{\theta}^\top\mathbf{x}_j^{\text{ext}}\lt 1)\big]$ |
| Kernel SVM | $\boldsymbol{\psi}\leftarrow\boldsymbol{\psi}-s_t\big[\operatorname{blkdiag}(\mathbb{K},0)\boldsymbol{\psi}-nCy_j\mathbb{K}_j^{\text{ext}}\mathbf{1}(y_j\boldsymbol{\psi}^\top\mathbb{K}_j^{\text{ext}}\lt 1)\big]$ |
| Neural network | $w_e\leftarrow w_e-\eta_t\big[\rho'(w_e)+\partial\ell/\partial w_e\big]$, with the second term from backprop |

### 8.4 Methods whose solution is a combination of the data

These fit the representer theorem or a similar argument, so they can all be kernelized: ridge regression, the SVM, $\ell_2$-regularized logistic regression, the k-means centers, PCA (whose directions lie in the span of the centered data), and LDA.

---

## 9. Exam 1 essentials (compressed)

**Nearest neighbors.**
- kNN classification takes a majority vote of the $k$ nearest labels; kNN regression takes their mean.
- Small $k$ gives a complex rule that can overfit; large $k$ gives a smooth one.

**Performance metrics.**
- Error rate and CCR $=1-\text{error rate}$.
- **Confusion matrix orientation differs between sources.** In the lecture, $\hat{n}_{ij}$ counts class-$j$ examples classified as class $i$, so rows are decisions and columns are the truth. The HW solutions (e.g., HW6) put the truth in the rows and the predictions in the columns. **Always label your axes.** CCR is the trace divided by $n$.
- Precision $P=\frac{TP}{TP+FP}$, recall $R=\frac{TP}{TP+FN}$, and $F_1=\frac{2PR}{P+R}$ (the harmonic mean).
- ROC and precision–recall curves; for regression, MSE and MAE.

**k-means (k-centers).**
- Alternate two steps: assign each point to its nearest center, then move each center to the mean of its points.
- The WCSS never increases, and the algorithm converges in finitely many steps, but only to a local minimum. The cost per iteration is $O(nkd)$.
- It is sensitive to initialization; k-means++ guarantees $O(\log k)$ times the optimal cost in expectation.
- It fails on non-spherical clusters such as concentric rings, which motivates kernel k-means.
- **Choosing $k$:** the WCSS elbow, a penalized cost $\lambda k+\text{WCSS}$ (DP-means, which guarantees every point is within $\sqrt{\lambda}$ of its center), cross-validation consistency, or the gap statistic.
- With Manhattan distance the best center is the coordinate-wise median; restricted to data points, it is the medoid.
- GMMs fitted with EM give soft clusters.

**Empirical covariance $\hat{S}$.**
- Symmetric and positive semidefinite, with rank $\le\min(n,d)$.
- $\hat{S}=U\Lambda U^\top$, and $\lambda_i$ is the variance along $\mathbf{u}_i$.
- It is invertible if and only if every $\lambda_i\gt 0$. Otherwise use the pseudo-inverse (invert only the nonzero eigenvalues), or regularize with $\hat{S}+\lambda I$.

**Ordinary least squares (OLS).**

```math
\mathbf{w}_{OLS}=\hat{S}_x^{-1}\hat{S}_{xy},\qquad b_{OLS}=\hat{\mu}_y-\mathbf{w}_{OLS}^\top\hat{\boldsymbol{\mu}}_x,\qquad \mathrm{MSE}=\hat{S}_y-\hat{S}_{yx}\hat{S}_x^{-1}\hat{S}_{xy}
```

- Geometrically, $\tilde{\mathbb{X}}^\top\mathbf{w}$ is the orthogonal projection of $\tilde{\mathbb{Y}}^\top$ onto the column space of $\tilde{\mathbb{X}}^\top$.
- If $\hat{S}_x$ is singular, use $\hat{S}_x^{\dagger}$; this gives the minimum-norm solution.

**Ridge regression.**

```math
\mathbf{w}_{\text{ridge}}=\Big(\tfrac{\lambda}{n}I_d+\hat{S}_x\Big)^{-1}\hat{S}_{xy},\qquad b_{\text{ridge}}=\hat{\mu}_y-\mathbf{w}_{\text{ridge}}^\top\hat{\boldsymbol{\mu}}_x
```

- Ridge is OLS on augmented data: add the $d$ points $(\sqrt{\lambda}\mathbf{e}_i,\ 0)$.
- As $\lambda$ grows, the coefficients shrink toward 0. Choose $\lambda$ by cross-validation.
- LASSO ($\ell_1$ penalty) gives sparse solutions; the Huber loss makes regression robust to outliers.

**LDA.**

```math
\mathrm{SNR}(\mathbf{w})=\frac{\big(\mathbf{w}^\top(\hat{\boldsymbol{\mu}}_2-\hat{\boldsymbol{\mu}}_1)\big)^2}{\mathbf{w}^\top\hat{S}_{\text{avg}}\mathbf{w}},\qquad \hat{S}_{\text{avg}}=\hat{p}_1\hat{S}_1+\hat{p}_2\hat{S}_2,\qquad \mathbf{w}_{LDA}=\hat{S}_{\text{avg}}^{-1}(\hat{\boldsymbol{\mu}}_2-\hat{\boldsymbol{\mu}}_1)
```

- Choose the sign of $\mathbf{w}$ and the offset $b$ by searching the CCR over the $n+1$ candidate thresholds: the midpoints between sorted projections, plus one beyond each end.
- LDA is the MAP rule for homoscedastic Gaussian classes.
- It is **sensitive to outliers**: in HW4.1, LDA reached CCR 0.775 even though a linear rule with CCR 1 existed.
- Multiclass LDA uses the top eigenvectors of $\hat{S}_{\text{avg}}^{-1/2}\hat{S}_{\boldsymbol{\mu}}\hat{S}_{\text{avg}}^{-1/2}$.

---

## 10. Common mistakes

1. Covariance in this course divides by $n$ (it is biased). Compute it with the shortcut $\frac{1}{n}\sum\mathbf{x}\mathbf{x}^\top-\hat{\boldsymbol{\mu}}\hat{\boldsymbol{\mu}}^\top$.
2. PCA: center the data first, and encode test points with the **training** mean. Eigenvectors are only defined up to sign.
3. Zero eigenvalues beyond the rank; the rank is at most $n-1$ after centering.
4. The top principal component is not necessarily the best feature for classification.
5. The SGD gradient has the factor $n$: $\nabla f_0+n\nabla f_J$.
6. On separable data, unregularized logistic regression sends $\lVert\boldsymbol{\theta}\rVert\to\infty$; $\mathrm{NLL}\ge 0$ and only approaches 0. Without regularization the solution is also not unique (a common shift of all classes).
7. $g(\mathbf{a}^\top\mathbf{w})$ is never strictly convex for $d\ge 2$. A positive-definite Hessian is sufficient for strict convexity, not necessary ($t^4$).
8. $\max$ and sum preserve convexity. Composition needs the outer function to be convex **and nondecreasing**.
9. The hinge is not differentiable at $t=1$, so use a subgradient. A subgradient step can increase the cost.
10. SVM margin $=1/\lVert\mathbf{w}\rVert$; the distance between the marginal hyperplanes is $2/\lVert\mathbf{w}\rVert$. Verify $y_jf(\mathbf{x}_j)\ge 1$, with equality on the support vectors.
11. Soft-margin SVM: $b$ may be non-unique; outliers are not necessarily misclassified; every outlier is a support vector.
12. In the SVM's SSGD, $b$ is **not** regularized (the $[I\ 0;0\ 0]$ matrix). In the HW6 logistic regression, $b$ is regularized.
13. OVR combines uncalibrated scores; AP combines votes and can tie. AP needs $m(m-1)/2$ classifiers.
14. A valid kernel needs symmetry and positive semidefinite Gram matrices. Scaling requires $c\ge 0$, and the feature map scales by $\sqrt{c}$.
15. RBF-kernel kNN chooses the same neighbors as Euclidean kNN.
16. In backprop, store the pre-activations; ReLU'$(u)=\mathbf{1}(u\gt 0)$; **add** the gradients of a shared weight.
17. Confusion matrix orientation: label which axis is the truth.

---

## 11. Self-test questions

Click to reveal each answer.

<details>
<summary><b>Q1.</b> PCA on the points (0,0), (2,0), (0,2), (2,2). What are the principal directions?</summary>

The mean is $(1,1)$ and $\hat{S}_x=I_2$. Both eigenvalues equal 1, so **every** unit vector is a principal direction: the solution is not unique, and each direction explains half the variance.

</details>

<details>
<summary><b>Q2.</b> Is f(w) = max(w₁², w₂) convex? Strictly convex?</summary>

It is convex, as the maximum of two convex functions. It is **not strictly** convex, because on the region $w_2\gt w_1^2$ it equals $w_2$, which is affine.

</details>

<details>
<summary><b>Q3.</b> Multiclass logistic regression, first SGD step from Θ = 0 on sample j. What is v_k?</summary>

At $\boldsymbol{\Theta}=0$ every $p_k=1/m$, so $\mathbf{v}_k=n\left(\frac{1}{m}-\mathbf{1}(k=y_j)\right)\mathbf{x}_j^{\text{ext}}$. The regularization term vanishes because $\boldsymbol{\theta}_k=\mathbf{0}$. The correct class moves toward $\mathbf{x}_j^{\text{ext}}$ and the other classes move away from it.

</details>

<details>
<summary><b>Q4.</b> Hard-margin SVM with positives (1,0), (2,1) and negative (−1,0).</summary>

Project $(-1,0)$ onto the segment from $(1,0)$ to $(2,1)$. The projection parameter is negative, so clamp it to the endpoint: $\mathbf{x}_+=(1,0)$ and $\mathbf{x}_-=(-1,0)$.

Then $\mathbf{w}=\frac{2(2,0)}{4}=(1,0)$ and $b=-\mathbf{w}^\top(0,0)=0$. The margin is 1.

Check: $f(2,1)=2\ge 1$. The support vectors are $(1,0)$ and $(-1,0)$.

</details>

<details>
<summary><b>Q5.</b> Show that K(u,v) = (uᵀv)² is a valid kernel for d = 2, and give φ.</summary>

Expanding, $(u_1v_1+u_2v_2)^2=u_1^2v_1^2+u_2^2v_2^2+2u_1u_2v_1v_2$. So $\boldsymbol{\phi}(\mathbf{x})=(x_1^2,\ x_2^2,\ \sqrt{2}x_1x_2)$.

Alternatively, it is the product of two linear kernels.

</details>

<details>
<summary><b>Q6.</b> Is K(u,v) = −uᵀv a valid kernel?</summary>

No. $K(\mathbf{u},\mathbf{u})=-\lVert\mathbf{u}\rVert^2\lt 0$, so the $1\times 1$ Gram matrix is not positive semidefinite. Equivalently, it scales a valid kernel by $c=-1\lt 0$.

</details>

<details>
<summary><b>Q7.</b> m = 5 classes. How many binary classifiers do OVR and AP need? If γ = 2, which trains faster?</summary>

OVR needs 5 and AP needs $\binom{5}{2}=10$. With $\gamma=2$: OVR costs $O(5n^2)$ and AP costs $O(m^{0}n^2)=O(n^2)$, so **AP** trains faster.

</details>

<details>
<summary><b>Q8.</b> Write f(x) = |x − 1| as a ReLU network.</summary>

$f(x)=\mathrm{ReLU}(x-1)+\mathrm{ReLU}(1-x)$.

</details>

<details>
<summary><b>Q9.</b> Backprop: ŷ = ReLU(wx + b) with ℓ = (ŷ − y)², x = 1, y = 0, w = 2, b = −1.</summary>

Forward: $u=1$ and $\hat{y}=1$.

Backward: $\partial\ell/\partial\hat{y}=2$; $\partial\ell/\partial u=2$ (since $u\gt 0$); $\partial\ell/\partial w=2x=2$; $\partial\ell/\partial b=2$.

</details>

<details>
<summary><b>Q10.</b> KKT: minimize x² subject to 1 − x ≤ 0.</summary>

$L=x^2+\lambda(1-x)$. Stationarity gives $2x-\lambda=0$.

If $\lambda=0$, then $x=0$, which is infeasible. So the constraint is active: $x=1$ and $\lambda=2\ge 0$.

The dual is $F(\lambda)=\min_x L=\lambda-\lambda^2/4$, which is maximized at $\lambda=2$ with $F=1$. This equals the primal minimum, so the duality gap is zero.

</details>

<details>
<summary><b>Q11.</b> 50 images with 10,000 pixels each. How many nonzero covariance eigenvalues can there be at most?</summary>

At most $\min(n,d)=50$. Strictly, at most 49, because the 50 centered vectors sum to zero.

</details>

<details>
<summary><b>Q12.</b> Why do the training and test CCR start at about 1/3 in HW6?</summary>

$\boldsymbol{\Theta}=0$ gives every class the same score, so every $p_k=1/3$. The prediction is effectively a random guess among the 3 balanced classes.

</details>

<details>
<summary><b>Q13.</b> Soft-margin SVM: a positive point has wᵀx + b = 0.4. What are its slack, outlier status, and classification?</summary>

$t=0.4$, so $\xi=0.6$. It is an outlier, since $t\lt 1$, and therefore a support vector. It is classified correctly, since $t\gt 0$. It lies $0.6/\lVert\mathbf{w}\rVert$ inside its marginal hyperplane.

</details>

<details>
<summary><b>Q14.</b> Which kernel(s) can separate the classes positive if x₁x₂ &gt; 0 and negative otherwise?</summary>

The product kernel, the quadratic kernel, and RBF can. A linear kernel cannot.

</details>
