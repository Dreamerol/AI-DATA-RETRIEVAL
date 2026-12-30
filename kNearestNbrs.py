
# upr 7
import numpy as np

def naiveSeed(X, K):
    # we get the K centroids at random -> arange gets all the indexes and takes K of them
    return X[np.random.choice(np.arange(X.shape[0]), K, replace=False)]

def Kmeans(X, K, selectSeed, maxIter = 100, minRSSDelta = 1e-4):
    M = selectSeed(X, K) # it will have Kx[size_of_vector] -> each centroid is a vector
    RSS = 1e100
    iter = 0
    while iter < 2 or (RSS0 - RSS > minRSSDelta and iter < maxIter):
        RSS0 = RSS # we keep the previous computed error and iterate through getting the diff between errors to 
        # be beneath the delta
        '''
        Here we want to find the distance between each documnet - represented by a vector and each centroid/vector/
        First we have X1 - N vectors with S components so the idea is this matrix to be broadcasted  so we will have 
        K matrixes each of them with N vectors so it will look like [[vector_of_doc1 .. vector_dokN]1 .... [doc1,...docN]k]
        and for the other centroid matrix we will have K vectors for each centroid that then would be broadcaste to the second dim
        so we will get sth like [[centroid1....centroid1] - n times [centroid2...centroid2].... [centroidN...centroidN]]
        so when we subtsract them we willl get [doc1 - senter1, doc2-center1...docN-center1][doc1-center2, doc2-center2.....]
        '''
        M1 = np.expand_dims(M, axis=1) # now we expand to Kx1xS we add on the first dimension new axis
        X1 = np.expand_dims(X, axis=0) # now we have 1xNxS
        XM = X1 - M1 # so after broadcasting we get to KxNxS dims
        R = np.sum(XM**2, axis=2) # we get length from each document vector to each centroid vector
        # R will be from KxN dimension because from from N vectors we divide K centroids so we combine each with each
        W = np.argmin(R, axis = 0) # find the closest centroid to each vector 
        '''
        axis = 0 means find per row the closest center per each doc vector
           doc1 doc2 ...
        K1   3   4
        K2
        ... 
        '''
        RS = R[W, np.arange(R.shape[1])] # this gets us the smallest distances per per doc_vector
        # so paired indexing is when we want to select multiple elements from a matrix - instead of R[1,2], R[3,4]...
        # we can get R[[1, 3], [2, 4]] -> so the idea is to get these elements from the table with the row index from R
        # for the closest centroid for each column like R[[0, 1, 1], [0, 1, 2]] - the argmin/the indexes of the smallest els/ and just the column indexes
        RSS = np.sum(RS)
        M = np.stack([ np.mean(X[np.where(W==k)], axis=0) for k in range(K)])
        iter += 1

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
    return np.stack([ docVector(doc, Embedding, word2ind) for doc in corpus])

