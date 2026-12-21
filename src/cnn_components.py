"""Part A: NumPy CNN forward-pass components; training is not required."""
import numpy as np

def conv2d(x, kernel, bias=0.0, stride=1, padding=0):
    """Single-channel 2D cross-correlation (the common CNN convention)."""
    x = np.asarray(x, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    x = np.pad(x, ((padding, padding), (padding, padding)))
    kh, kw = kernel.shape
    oh = (x.shape[0] - kh) // stride + 1
    ow = (x.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow), dtype=float)
    for i in range(oh):
        for j in range(ow):
            patch = x[i*stride:i*stride+kh, j*stride:j*stride+kw]
            out[i, j] = np.sum(patch * kernel) + bias
    return out

def relu(x):
    return np.maximum(0, x)

def max_pool2d(x, size=2, stride=2):
    h, w = x.shape
    oh = (h - size) // stride + 1
    ow = (w - size) // stride + 1
    out = np.empty((oh, ow), dtype=float)
    for i in range(oh):
        for j in range(ow):
            patch = x[i*stride:i*stride+size, j*stride:j*stride+size]
            out[i, j] = np.max(patch)
    return out

def flatten(x):
    return np.asarray(x).reshape(-1)

def fully_connected(x, weights, bias):
    return np.asarray(x) @ np.asarray(weights) + np.asarray(bias)

def softmax(logits):
    z = np.asarray(logits, dtype=float)
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)

def cross_entropy(probabilities, target_index, eps=1e-12):
    p = np.clip(probabilities[target_index], eps, 1.0)
    return float(-np.log(p))

def demo():
    x = np.array([[1,2,0,1], [0,1,3,2], [2,1,0,1], [1,0,2,3]], dtype=float)
    kernel = np.array([[1,0], [-1,1]], dtype=float)
    conv = conv2d(x, kernel)
    activated = relu(conv)
    pooled = max_pool2d(activated)
    flat = flatten(pooled)
    weights = np.array([[0.2,-0.1,0.3]])
    bias = np.array([0.0,0.1,-0.1])
    logits = fully_connected(flat, weights, bias)
    probabilities = softmax(logits)
    print("Input:\n", x)
    print("Convolution:\n", conv)
    print("ReLU:\n", activated)
    print("Max pooling:\n", pooled)
    print("Flatten:", flat)
    print("Fully connected logits:", logits)
    print("Softmax probabilities:", probabilities)
    print("Cross-entropy (target class 1):", cross_entropy(probabilities, 1))

if __name__ == "__main__":
    demo()
