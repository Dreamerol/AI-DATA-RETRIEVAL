import numpy as np

def extractDictionary(corpus, limit=7000):
    if limit <= 0:
        return [], {}
    dictionary = {}
    for doc in corpus:
        for w in doc:
            if w not in dictionary:
                dictionary[w] = 0
            dictionary[w] += 1
    L = sorted([(w, dictionary[w]) for w in dictionary], key = lambda x: x[1], reverse=True)
    if limit > len(L): limit = len(L)
    words = [w for w,_ in L[:limit]]
    wordPos = { w:i for i, w in enumerate(words)}
    return words, wordPos

# Building a matrix - the indexes are for the words' frequency -> if the word math is the most frequent
# it will have index - zero -> then we iterate through k-sized window and if the words on the right or
# on the left are already in this matrix if math is seen near cos than we get their indexes -i, j and increment by one 
def co_occurrence_matrix(corpus, window_size=4, limit=7000):
    words, wordPos = extractDictionary(corpus, limit)
    num_words = len(words)
    X = np.zeros([num_words, num_words])
    for doc in corpus:
        for wi in range(len(doc)):
            if doc[wi] not in wordPos: continue
            i = wordPos[doc[wi]]
            for k in range(1, window_size+1):
                if wi - k >= 0 and doc[wi - k] in wordPos:
                    j = wordPos[doc[wi-k]]
                    X[i, j] += 1 
                if wi + k < len(doc) and doc[wi+k] in wordPos:
                    j = wordPos[doc[wi+k]]
                    X[i, j] += 1
                    
    return X, words, wordPos

# Pointwise Mutual Information - the idea is to get how strongly two words are connected
# based on their frequency to appear together
def PMI_matrix(C):
    C = np.asarray(C, dtype=float)
    rowSums = np.sum(C, axis=1)
    colSums = np.sum(C, axis=0)
    D = np.sum(rowSums)
    result = np.zeros_like(C, dtype=float)
    if D <= 0:
        return result
    Z = np.outer(rowSums, colSums)
    mask = (C > 0) & (Z > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result[mask] = np.log((D * C[mask]) / Z[mask])
    # here we use Zij - represents the rowsum.colsum per word_i,wordj
    # so it si like the intersection of two independent events and C is the actual
    # number of times we see the words each other - Ci,j/D / [rowsum_i.colsum_j/[D.D]]
    # and D is the overall number of frequncies so we divide on the whole to find the probability
    # colsum_i/D . rowsum_j/D - like cat is seen two times / overall frequencies
    return result
