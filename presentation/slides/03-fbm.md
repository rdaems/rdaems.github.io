## Fractional Brownian Motion

$$ B^H_{at} \stackrel{d}{=} a^{H}\, B^H_t, \qquad H \in (0, 1). $$

Increment variance scales as:
$$ \Var(B^H_t - B^H_s) = |t-s|^{2H}. $$
++

- $H = 1/2$: ordinary diffusive scaling ++
- $H > 1/2$: large movements tend to persist ++
- $H < 1/2$: large movements tend to reverse ++

---

## Why H matters

This is what Hurst found in the Nile data: $H \approx 0.72$.


The same kind of scaling shows up in many noisy signals:
- turbulence and anomalous diffusion in physics
- viscoelastic materials
- heart-rate variability, brain signals
- economics and finance

---

## Fractional Brownian motion

Since $B^H_0=0$ and $\Var(B^H_t)=|t|^{2H}$:
$$ \begin{aligned}
\Var(B^H_t - B^H_s)
&= \E[(B^H_t - B^H_s)^2] \\
&= |t|^{2H} + |s|^{2H} - 2\Cov(B^H_s,B^H_t).
\end{aligned} $$


But remember $\Var(B^H_t - B^H_s)=|t-s|^{2H}$, thus:
$$ \Cov(B^H_s, B^H_t) = \tfrac{1}{2}\left(|s|^{2H} + |t|^{2H} - |t-s|^{2H}\right). $$
++

---

## Integral definition

Wiener motion adds all noise equally:

$$ W_t = \int_0^t \mathrm{d}W_s. $$
++

For fBM, let older noise contribute with a power-law memory:
$$ \int_{-\infty}^t (t-s)^{H-\frac{1}{2}}\,\mathrm{d}W_s. $$
++

The exponent $H-\tfrac{1}{2}$ changes Brownian scaling into $H$-scaling. ++

Subtract the same memory field at $t=0$ so that $B^H_0=0$:
$$
B^H_t
= C_H\left(
\int_{-\infty}^t (t-s)^{H-\frac{1}{2}} dW_s - \int_{-\infty}^0 (-s)^{H-\frac{1}{2}} dW_s \right).
$$
++
