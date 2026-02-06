import jax
import jax.numpy as jnp
from functools import partial

@partial(jax.jit, static_argnums=(2,))
def apply_gate(state, gate, target_ind):
    """
    Applies
    """
    n = state.ndim

    inputs = list("abcdefghijklmnopqrst")
    state_ind = inputs[:n]
    output_ind = list(state_ind)

    gate_ind = ['z', state_ind[target_ind]]
    output_ind[target_ind] = 'z'

    einsum_str = f"{''.join(gate_ind)},{''.join(state_ind)}->{''.join(output_ind)}"
    return jnp.einsum(einsum_str, gate, state)

@partial(jax.jit, static_argnums=(2,3))
def apply_2q_gate(state, gate, q1, q2):
    """
    Suppose gate is (4,4) shape
    """
    gate_usable = jnp.reshape(gate, (2,2,2,2))
    n = state.ndim

    inputs = list("abcdefghijklmnopqrst")
    state_ind = inputs[:n]
    output_ind = list(state_ind)

    gate_ind = ['z', state_ind[q1], 'y', state_ind[q2]]
    output_ind[q1] = 'z'
    output_ind[q2] = 'y'

    einsum_str = f"{''.join(gate_ind)},{''.join(state_ind)}->{''.join(output_ind)}"
    return jnp.einsum(einsum_str, gate_usable, state)
 
if __name__=="__main__":
    n = 3
    state = jnp.zeros((2,) * n).at[0, 0, 0].set(1.0 + 0j) # |000>
    H = jnp.array([[1, 1], [1, -1]]) / jnp.sqrt(2)

    apply_gate(state, H, 0)
