from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        if initialize_method is np.random.normal:
            self.W = initialize_method(loc=0.0, scale=np.sqrt(2.0 / in_dim), size=(in_dim, out_dim))
            self.b = np.zeros((1, out_dim))
        else:
            self.W = initialize_method(size=(in_dim, out_dim))
            self.b = np.zeros((1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.W + self.b

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        assert self.input is not None
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.W.T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        if initialize_method is np.random.normal:
            self.W = initialize_method(
                loc=0.0,
                scale=np.sqrt(2.0 / fan_in),
                size=(out_channels, in_channels, kernel_size, kernel_size)
            )
            self.b = np.zeros((1, out_channels, 1, 1))
        else:
            self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size))
            self.b = np.zeros((1, out_channels, 1, 1))
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': None, 'b': None}

        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        self.input = None
        self.input_padded = None

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X
        if self.padding > 0:
            X_pad = np.pad(
                X,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode='constant'
            )
        else:
            X_pad = X
        self.input_padded = X_pad

        batch_size, _, h, w = X_pad.shape
        new_h = (h - self.kernel_size) // self.stride + 1
        new_w = (w - self.kernel_size) // self.stride + 1

        out = np.zeros((batch_size, self.out_channels, new_h, new_w))
        for b in range(batch_size):
            for oc in range(self.out_channels):
                for i in range(new_h):
                    hs = i * self.stride
                    he = hs + self.kernel_size
                    for j in range(new_w):
                        ws = j * self.stride
                        we = ws + self.kernel_size
                        region = X_pad[b, :, hs:he, ws:we]
                        out[b, oc, i, j] = np.sum(region * self.W[oc]) + self.b[0, oc, 0, 0]
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        assert self.input_padded is not None
        batch_size, _, h_pad, w_pad = self.input_padded.shape
        _, _, new_h, new_w = grads.shape

        grad_w = np.zeros_like(self.W)
        grad_b = np.sum(grads, axis=(0, 2, 3), keepdims=True).reshape(self.b.shape)
        grad_x_pad = np.zeros_like(self.input_padded)

        for b in range(batch_size):
            for oc in range(self.out_channels):
                for i in range(new_h):
                    hs = i * self.stride
                    he = hs + self.kernel_size
                    for j in range(new_w):
                        ws = j * self.stride
                        we = ws + self.kernel_size
                        g = grads[b, oc, i, j]
                        region = self.input_padded[b, :, hs:he, ws:we]
                        grad_w[oc] += g * region
                        grad_x_pad[b, :, hs:he, ws:we] += g * self.W[oc]

        self.grads['W'] = grad_w
        self.grads['b'] = grad_b

        if self.padding > 0:
            return grad_x_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return grad_x_pad
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.probs = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        self.predicts = predicts
        self.labels = labels

        if self.has_softmax:
            probs = softmax(predicts)
        else:
            probs = predicts
        self.probs = probs

        batch_size = predicts.shape[0]
        # numerical safe clamp avoids log(0)
        target_prob = np.clip(probs[np.arange(batch_size), labels], 1e-12, 1.0)
        loss = -np.mean(np.log(target_prob))
        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        batch_size = self.predicts.shape[0]
        if self.has_softmax:
            grads = self.probs.copy()
            grads[np.arange(batch_size), self.labels] -= 1.0
            grads /= batch_size
        else:
            one_hot = np.zeros_like(self.predicts)
            one_hot[np.arange(batch_size), self.labels] = 1.0
            grads = -(one_hot / np.clip(self.predicts, 1e-12, 1.0)) / batch_size
        self.grads = grads
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition