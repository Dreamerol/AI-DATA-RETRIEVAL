
# upr 7
import numpy as np

def naiveSeed(X, K):
    # we get the K centroids at random -> arange gets all the indexes and takes K of them
    return X[np.random.choice(np.arange(X.shape[0]), K, replace=False)]

def Kmeans(X, K, selectSeed, maxIter = 100, minRSSDelta = 1e-4):
    X = np.asarray(X, dtype=float)
    if K <= 0:
        raise ValueError("K must be a positive integer")
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2D array")
    if K > X.shape[0]:
        raise ValueError("K cannot exceed the number of vectors in X")
    M = np.array(selectSeed(X, K), dtype=float, copy=True) # it will have Kx[size_of_vector] -> each centroid is a vector
    if maxIter <= 0:
        return M
    prevRSS = None
    for _ in range(maxIter):
        d2 = np.sum(X ** 2, axis=1)[np.newaxis, :] - 2.0 * (M @ X.T) + np.sum(M ** 2, axis=1)[:, np.newaxis]
        W = np.argmin(d2, axis=0) # closest centroid index for each document vector
        RSS = float(np.maximum(d2[W, np.arange(d2.shape[1])], 0.0).sum())
        newM = M.copy()
        for k in range(K):
            members = X[W == k]
            if len(members) > 0:
                newM[k] = np.mean(members, axis=0)
        M = newM
        if prevRSS is not None and (prevRSS - RSS) <= minRSSDelta:
            break
        prevRSS = RSS

    return M

# converting the document into vector - we get all the words 
def docVector(document, Embedding, word2ind):
    # word2ind keeps the positions of the words
    tf = np.zeros(len(word2ind))
    for w in document:
        if w in word2ind:
            tf[word2ind[w]] += 1
    return np.dot(tf, Embedding)

def corpusEmbedding(corpus, Embedding, word2ind):
    # here we convert all the documents into vectors
    vectors = [docVector(doc, Embedding, word2ind) for doc in corpus]
    if not vectors:
        return np.zeros((0, np.asarray(Embedding).shape[1]))
    return np.stack(vectors)

