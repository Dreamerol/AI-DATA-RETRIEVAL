
# upr 8
import numpy as np

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1/(1+np.exp(-x))

def crossEntropyS(X, Y, w, b):
    z = np.dot(X, w) + b
    ce = np.mean(np.logaddexp(0, z) - Y * z)
    return ce

def gradCrossEntropyS(X, Y, w, b):
    g = Y - sigmoid(np.dot(X, w) + b)
    db = -np.mean(g) # we have y.log(y_pr) + (1-y)*log(1-y_pr) where y_pred i sa sigmoid func
    dw = -np.mean(g[:, np.newaxis] * X, axis=0)
    return dw, db

def softmaxV(x):
    x = np.asarray(x)
    shifted = x - np.max(x)
    e = np.exp(shifted)
    return e /np.sum(e)

def softmaxM(x):
    x = np.asarray(x)
    shifted = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=1, keepdims=True)

def crossEntropyM(X, Y, W, b):
    N = X.shape[0]
    v = softmaxM(np.dot(X, W) + b[np.newaxis,:])
    p = v[np.arange(N), Y] # Y is the idx of the correct class and np.arange gives us the idx of the row
    ce = -np.mean(np.log(np.clip(p, 1e-12, 1.0)))
    return ce

def gradCrossEntropy(X,Y,W,b):
    N = X.shape[0]
    v = softmaxM(np.dot(X, W) + b[np.newaxis,:])
    v = -v
    v[np.arange(N), Y] += 1
    db = -np.mean(v, axis=0)
    dW = -(1/N)*np.dot(X.transpose(), v)
    return dW, db

def gradientDescent(X,Y, tX, tY, w0, b0, crossEntropy, gradCrossEntropy, alpha=1.4):
    epoch = 0
    w = np.array(w0, copy=True)
    b = np.array(b0, copy=True)
    ceList = []
    tceList = []
    while epoch < 10000:
        if epoch % 1000 == 0:
            ce = crossEntropy(X, Y, w, b)
            tce = crossEntropy(tX, tY, w, b)
            ceList.append(ce)
            tceList.append(tce)
        epoch += 1
        dw, db = gradCrossEntropy(X, Y, w, b)
        b = b - alpha * db
        w = w - alpha * dw

    return w, b, ceList, tceList

