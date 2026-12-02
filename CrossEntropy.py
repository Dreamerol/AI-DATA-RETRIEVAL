
# upr 8
import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def crossEntropyS(X, Y, w, b):
    v = sigmoid(np.dot(X,w) + b)
    p = (1-Y)*(1-v) + v*Y # when we have 2 classes  - v prob to be from the 1class
    ce = -np.mean(np.log(p))
    return ce

def gradCrossEntropyS(X, Y, w, b):
    g = Y - sigmoid(np.dot(X, w) + b)
    db = -np.mean(g) # we have y.log(y_pr) + (1-y)*log(1-y_pr) where y_pred i sa sigmoid func
    dw = -np.mean(g[:, np.newaxis] * X, axis=0)
    return dw, db

def softmaxV(x):
    e = np.exp(u)
    return e /np.sum(e)

def softmaxM(x):
    e = np.exp(x)
    return e / np.sum(e, axis=1)[:, np.newaxis]

def crossEntropyM(X, Y, W, b):
    N = X.shape[0]
    v = softmaxM(np.dot(X, W) + b[np.newaxis,:])
    p = v[np.arange(N), Y] # Y is the idx of the correct class and np.arange gives us the idx of the row
    ce = -np.mean(np.log(p))
    return ce

def gradCrossEntropy(X,Y,W,b):
    N = X.shape[0]
    v = softmaxM(np.dot(X, W) + b[np.newaxis,:])
    v = -v
    v[np.arange(N), Y] += 1
    db = -np.mean(v, axis=0)
    dW = -(1/N)*np.dot(X.trasnpose(), v)
    return db, dW

def gradientDescent(X,Y, tX, tY, w0, b0, crossEntropy, gradCrossEntropy, alpha=1.4):
    epoch = 0
    w = w0
    b = b0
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
        b -= alpha * db
        w -= alpha * dw

    return w, b, ceList, tceList

