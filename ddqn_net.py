"""Q-network of the DDQN baseline (ddqn.py): fully connected, three hidden layers, GELU.
Kept apart from ddqn.py so that bench6.py can load a trained model without the training code."""
import autograd.numpy as np

N_HID = 3


def gelu(x):
    z = np.clip(0.7978845608 * (x + 0.044715 * x * x * x), -15.0, 15.0)   # tanh(+-15) = +-1 in double precision
    return 0.5 * x * (1 + np.tanh(z))


def qnet(p, x):
    h = x
    for i in range(N_HID):
        h = gelu(np.dot(h, p[f"W{i}"]) + p[f"b{i}"])
    return np.dot(h, p[f"W{N_HID}"]) + p[f"b{N_HID}"]


def q_score(p):
    """Score of each candidate for the shared execution rule: its Q-value."""
    def sf(ep, t, serving, loads, cand, X):
        return qnet(p, X.reshape(len(serving), -1))
    return sf
