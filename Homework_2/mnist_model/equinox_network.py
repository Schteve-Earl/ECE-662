"""
equinox_network.py
~~~~~~~~~~~~~~~~~~

A minimal neural network for MNIST classification using JAX, Equinox, and Optax.
This mirrors the functionality of the original `network.py`
"""

from typing import List, Tuple, Dict
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import numpy as np

class MNISTClassifier(eqx.Module):
    """Feedforward neural network for MNIST digit classification.

    Parameters
    ----------
    layer_sizes : List[int]
        List of integers specifying the number of neurons in each layer.
        Example: [784, 30, 10].

    Attributes
    ----------
    layers : List[eqx.nn.Linear]
        List of fully connected layers composing the network.
    """

    layers: List[eqx.nn.Linear]

    def __init__(self, layer_sizes: List[int], *, key: "jax.Array" = None):
        if key is None:
            key = jax.random.PRNGKey(0)
        keys = jax.random.split(key, len(layer_sizes) - 1)

        self.layers = []
        for i, k in enumerate(keys):
            n_in = layer_sizes[i]

            # start with a normal Linear layer
            layer = eqx.nn.Linear(n_in, layer_sizes[i + 1], key=k)

            # Nielsen-style initialization
            w_key, b_key = jax.random.split(k)
            weight = jax.random.normal(w_key, (layer_sizes[i + 1], n_in))
            bias = jax.random.normal(b_key, (layer_sizes[i + 1],))

            # replace fields immutably
            layer = eqx.tree_at(lambda l: l.weight, layer, weight)
            layer = eqx.tree_at(lambda l: l.bias, layer, bias)

            self.layers.append(layer)

    def __call__(self, x: "jax.Array") -> "jax.Array":
        """Forward pass through the network.

        Parameters
        ----------
        x : jax.Array
            Input array of shape (784, 1).

        Returns
        -------
        jax.Array
            Output logits of shape (10,).
        """
        x = jnp.ravel(x)
        for layer in self.layers:
            x = jax.nn.sigmoid(layer(x))
        return x.reshape(-1, 1)

    # ----------------------------
    # Training Utilities
    # ----------------------------

    def loss_fn(self, params: "MNISTClassifier", x: "jax.Array", y: "jax.Array") -> "jax.Array":
        """Cross-entropy loss.

        Parameters
        ----------
        params : MNISTClassifier
            Model with trainable parameters.
        x : jax.Array
            Input array of shape (784, 1).
        y : jax.Array
            One-hot label of shape (10, 1).

        Returns
        -------
        jax.Array
            Scalar loss value.
        """
        pred = params(x).reshape(-1, 1)
        return 0.5 * jnp.sum((pred - y) ** 2)
    
    def accuracy(self, data: List[Tuple["jax.Array", int]]) -> float:
        """Return the number of correctly classified examples.

        Parameters
        ----------
        data : list of (jax.Array, int)
            Validation or test dataset. Each `y` is an integer label (0-9).

        Returns
        -------
        int
            The number of correctly classified examples in `data`.
        """
        test_results = [(int(jnp.argmax(self(x))), y) for (x, y) in data]
        return sum(int(pred == y) for (pred, y) in test_results)

    def train(
        self,
        training_data: List[Tuple["jax.Array", "jax.Array"]],
        epochs: int,
        mini_batch_size: int,
        eta: float,
        test_data: List[Tuple["jax.Array", int]] = None,
    ) -> None:
        """Train the network using stochastic gradient descent.

        Parameters
        ----------
        training_data : list of (jax.Array, jax.Array)
            List of (input, one-hot label) tuples.
        epochs : int
            Number of training epochs.
        mini_batch_size : int
            Number of samples per mini-batch.
        eta : float
            Learning rate.
        test_data : list of (jax.Array, int), optional
            Test dataset for evaluation during training.
        """
        opt = optax.sgd(eta)
        opt_state = opt.init(self)

        @eqx.filter_jit
        def step(model, opt_state, x, y):
            loss, grads = eqx.filter_value_and_grad(self.loss_fn)(model, x, y)
            updates, opt_state = opt.update(grads, opt_state, model)
            model = eqx.apply_updates(model, updates)
            return model, opt_state, loss

        n = len(training_data)
        for epoch in range(epochs):
            np.random.shuffle(training_data)
            mini_batches = [
                training_data[k : k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for batch in mini_batches:
                for x, y in batch:
                    self, opt_state, _ = step(self, opt_state, x, y)
            if test_data is not None:
                correct = self.accuracy(test_data)
                print(f"Epoch {epoch}: {correct} / {len(test_data)}")
            else:
                print(f"Epoch {epoch} complete")

    def extract_params(self) -> Dict[str, List[np.ndarray]]:
        """Extract weights and biases as numpy arrays for serialization.

        Returns
        -------
        dict
            Dictionary with keys ``"weights"`` and ``"biases"`` mapping to lists of numpy arrays.
        """
        weights = [np.array(layer.weight) for layer in self.layers]
        biases = [np.array(layer.bias) for layer in self.layers]
        return {"weights": weights, "biases": biases}