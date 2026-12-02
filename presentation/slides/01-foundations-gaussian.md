# Fractional Brownian Motion

### From First Principles

**Rembert Daems**

> Ghent Workshop on Machine Learning and Biology · 2–3 June 2026

<img class="title-logo" src="img/ugent.jpg" alt="Ghent University logo" />

---

![The Nile](img/nile-satellite.png)

---

![The annual Nile cycle: flood, withdrawal, harvest](img/annual-nile-cycle.png)

---

## Harold Edwin Hurst (1880-1978)

<div class="image-row">
  <img class="slide-img small" src="img/hurst.png" alt="Harold Edwin Hurst" />
  <img class="slide-img small" src="img/hurst-book.png" alt="Hurst's book showing Nile discharges" />
</div>

---

## Andrey Kolmogorov, 1940

<div class="image-row">
  <img class="slide-img small" src="img/kolmogorov.png" alt="Andrey Kolmogorov" />
  <img class="slide-img small" src="img/kolmogorov-1940-cover.png" alt="Doklady Akademii Nauk 1940 - the journal cover" />
</div>

---

## Andrey Kolmogorov, 1940

![Kolmogorov 1940 - Theorem 6 with the fBM covariance formula](img/kolmogorov-1940-theorem6.png)

---

## Benoit Mandelbrot, 1968

<div class="image-row">
  <figure>
    <img class="slide-img small" src="img/mandelbrot.png" alt="Benoit Mandelbrot at a blackboard" />
  </figure>
  <figure class="fragment">
    <img class="slide-img small" src="img/mandelbrot-credits-kolmogorov.png" alt="Mandelbrot credits Kolmogorov" />
    <figcaption>Rediscovered Kolmogorov.</figcaption>
  </figure>
</div>

---

<!-- .slide: data-background-color="#0b1020" class="dark" -->

## Let's build it from first principles

> "In every systematic inquiry (*methodos*) where there are first principles, or causes, or elements, knowledge and science result from acquiring knowledge of these."
>
> ~Aristotle ++

---

![Conspiracy](img/charlie-conspiracy-always-sunny-in-philidelphia-meme-template-regular-eb8e60f6.webp)

---

## Gaussian from first principles

Let's say, the only things you know about $X \in \R$ are:

$$ \E[X] = 0, \qquad \Var[X] = 1. $$

Which $p(X)$ best describes this distribution, without any extra information or assumptions? ++

= "which $p(X)$ has maximum entropy". ++

---

## Maximize entropy

$$ H[p] = -\int p(x) \log p(x) \, dx $$

such that:

- area: $\int p(x) \, dx = 1$,
- mean: $\E[X] = \int x \, p(x) \, dx = 0$,
- variance: $\Var[X] = \int x^2 \, p(x) \, dx = 1$.

---

<!-- .slide: data-auto-animate -->
## Lagrange multipliers

Add a multiplier for each constraint:

$$ \begin{aligned}
\mathcal{L}[p] = -\!\int p \log p \, dx
  &+ \lambda_0\!\left(\int p \, dx - 1\right) \\
  &+ \lambda_1 \int x \, p \, dx \\
  &+ \lambda_2\!\left(\int x^2 p \, dx - 1\right).
\end{aligned} $$

Functional derivative $\partial \mathcal{L}/\partial p(x) = 0$: ++

$$ -\log p(x) - 1 + \lambda_0 + \lambda_1 x + \lambda_2 x^2 = 0. $$
++

$$ p(x) = e^{\lambda_0 - 1} \exp\left(\lambda_1 x + \lambda_2 x^2\right). $$
++

---

<!-- .slide: data-auto-animate -->
## Lagrange multipliers

$$ p(x) = e^{\lambda_0 - 1} \exp\left(\lambda_1 x + \lambda_2 x^2\right). $$

Solve for the three multipliers and plug them in: ++

$$ \int x \, p \, dx = 0 \;\Longrightarrow\; \lambda_1 = 0, $$
++

$$ \int x^2 \, p \, dx = 1 \;\Longrightarrow\; \lambda_2 = -\tfrac{1}{2}, $$
++

$$ \int p \, dx = 1 \;\Longrightarrow\; e^{\lambda_0 - 1} = \tfrac{1}{\sqrt{2\pi}}, $$
++

$$ p(x) = \frac{1}{\sqrt{2\pi}}\, e^{-x^2/2}. $$
++

---

<!-- .slide: data-auto-animate -->
## Gaussian

$$ p(x) = \frac{1}{\sqrt{2\pi}}\, e^{-x^2/2}. $$

Shift with $\mu$ and rescale with $\sigma$:
++

$$ \mathcal{N}(x;\mu,\sigma) = \frac{1}{\sqrt{2\pi\sigma^2}}\, \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right). $$
++

---

## Adding Gaussians

$$ X \sim \mathcal{N}(\mu_X,\sigma_X^2), \qquad
Y \sim \mathcal{N}(\mu_Y,\sigma_Y^2), $$

>$X$ and $Y$ independent.

What is
$$ Z = X + Y \,? $$
++

From first principles:
$$ \E[Z] = \E[X] + \E[Y] $$
$$ \Var[Z] = \Var[X] + \Var[Y] $$
++

So if assuming $Z$ is also maximum entropy (?), it must be:
$$Z \sim \mathcal{N}(\mu_X+\mu_Y,\; \sigma_X^2+\sigma_Y^2)?$$
++

---

## Adding Gaussians

The density of $Z$ is a convolution:
$$ p_Z(z) = \int p_X(x)\,p_Y(z-x)\,dx. $$

**The Fourier transform of a Gaussian is a Gaussian.**
++

Convolution is multiplication in Fourier space:
$$ \widehat{p_Z}(\xi) = \widehat{p_X}(\xi)\,\widehat{p_Y}(\xi). $$
++

Multiplication of two Gaussians is also a Gaussian (easy to check).
++

Finally:
$$ Z \sim \mathcal{N}(\mu_X+\mu_Y,\; \sigma_X^2+\sigma_Y^2). $$
++

So the Gaussian is stable under adding independent noise. ++

---

## The Heat Equation

The Gaussian is the maximum-entropy density for fixed variance.

It is closed under adding independent increments.

Now let uncertainty spread in time (diffusion):
$$ \partial_t p(x,t) = \tfrac{1}{2}\,\partial_{xx}p(x,t). $$
++

Heat flow smooths sharp densities and increases entropy:
$$ \frac{d}{dt}H[p_t]
= \frac{1}{2}\int p_t(x)\,\big|\partial_x \log p_t(x)\big|^2\,dx \ge 0. $$
++

---

## Again, Fourier

Fourier turns spatial derivatives into multiplication:
$$ \partial_t \hat{p}(\xi,t) = -\tfrac{1}{2}\xi^2 \hat{p}(\xi,t). $$
++

So each frequency decays independently:
$$ \hat{p}(\xi,t) = \hat{p}(\xi,0)\,e^{-t\xi^2/2}. $$
++

Start from a point mass: $\hat{p}(\xi,0)=1$. Then
$$ \hat{p}(\xi,t)=e^{-t\xi^2/2}. $$
++

That's a Gaussian! Thus:
$$ p(x,t) = \frac{1}{\sqrt{2\pi t}}\,
\exp\!\left(-\frac{x^2}{2t}\right). $$
++
