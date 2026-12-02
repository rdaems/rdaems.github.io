## fBM is not Markov

The integral definition makes the issue visible:

$$
B^H_t
= C_H\left(
\int_{-\infty}^t (t-s)^{H-\frac{1}{2}} dW_s - \int_{-\infty}^0 (-s)^{H-\frac{1}{2}} dW_s \right).
$$

The present $t$ depends on the (weighted) past.
