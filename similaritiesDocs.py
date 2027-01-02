import math

def selectFeaturesByFrequency(V, count):
    if count <= 0:
        return set()
    if count > len(V): count = len(V)
    VLen = [ (t, sum(V[t])) for t in V]
    VLenSorted = sorted(VLen, key = lambda x : x[1])
    return set([ x[0] for x in VLenSorted[-count:]])

def selectFeaturesByMI(Nc, V, count):
    if count <= 0 or not V:
        return set()
    N = sum(Nc)
    Clists = []
    for c in range(len(Nc)):
        VMI = []
        for t in V:
            # N11 - these are the bits that tells us - is the word in the doc and whether the doc is from the class
            N11 = V[t][c]  # how many docs from the class contains the word
            N10 = sum(V[t]) - N11 # how many the words is seen in the other classes
            N01 = Nc[c] - N11 # in how many documents doesn't contain the word
            N00 = N - Nc[c] - N10 # how many docs from other classes don't contain the word

            N00 += 1
            N01 += 1
            N10 += 1
            N11 += 1

            N1_ = N11 + N10
            N0_ = N00 + N01
            N_1 = N11 + N01
            N_0 = N00 + N10
            N__ = N00 + N11 + N10 + N01
            '''
            MI - mutual information - we calculate based on the word how relevant is to the given class and we need the words with highest MI,
            so the words that gives us the most information whether they are from a given class -  for example the word football gives us way more information
            than the word [the] so the bits after the N give us - the first bit whether the word is in the doc and the seocnd bit tells us whether the doc is from
            the given class - se we get the weights of the four different combinations and then get log of the prob P[T=1,C=1]/P[C=1].P[T=1] ,so if the class and the
            word have zero connection dependency than P[T=1,C=1] = P[C=1].P[T=1] ->log of one is zero and then this wouldn't affect the MI where T, C are the bits for
            word in doc or doc in class - P[T=bit and C=bit] =Nbitbit/Nall / P[C=bit] = Nallbit/Nall . P[T=bit] = Nbitall/Nall these are the probs for T=bit,C=bit
            '''
            MI = (N11/N__) * math.log((N__ * N11)/(N_1* N1_)) \
                +  (N01/N__) * math.log((N__ * N01)/(N_1* N0_)) \
                    + (N10/N__) * math.log((N__ * N10)/(N_0* N1_)) \
                        + (N00/N__) * math.log((N__ * N00)/(N0_* N_0))
            VMI.append((t, MI))
        VMIsorted = sorted(VMI, key = lambda x : x[1], reverse=True)
        Clists.append(VMIsorted)

    result = set() # get the words with highest MI
    for i in range(len(V)):
        for c in range(len(Nc)):
            result.add(Clists[c][i][0])
            if len(result) == count: break
        if len(result) == count: break
    return result


def createIndex(myCorpus, fileNames):
    dictionary = {}
    for docID, fileName in enumerate(fileNames):
        text = myCorpus.words(fileName)
        for token in text:
            if not token.isalpha(): continue
            term = token.lower()
            if term in dictionary:
                (postings, tf) = dictionary[term]
                if postings[-1] < docID:
                    postings.append(docID)
                    tf.append(1)
                else:
                    tf[-1] += 1 
            else:
                dictionary[term] = ([docID], [1])
    N = len(fileNames)
    lengths = [0.0]*N 
    for term in dictionary:
        (postings, tf) = dictionary[term]
        df = len(postings)
        idf = math.log(N/df) # the rarest in documenst the word is the bigger the weight - the more specific is the word
        for i, docID in enumerate(postings):
            w = math.log(1+tf[i]) * idf
            lengths[docID] += w ** 2 # the more frequent in a document the word is -> the bigger the weight
    for docID in range(N):
        lengths[docID] = math.sqrt(lengths[docID]) # the lengths gives us the magnitude of the vector - that tells us how important each word to that vector is
    return dictionary, lengths


def cosineScore(query, K, dictionary, lengths):
    N = len(lengths)
    scores = {}
    for term in query:
        term = term.lower()
        if term not in dictionary: continue
        (postings, tf) = dictionary[term]
        df_t = len(postings)
        if df_t == 0 or N == 0:
            continue
        idf_t = math.log(N/df_t)
        w_tq = idf_t
        for i, docID in enumerate(postings):
            w_td = math.log(1 + tf[i]) * idf_t
            if docID not in scores: scores[docID]=0
            scores[docID] += w_tq * w_td
    for docID in list(scores.keys()):
        denom = lengths[docID] if docID < len(lengths) else 0.0
        if denom == 0.0:
            del scores[docID]
            continue
        scores[docID] = scores[docID]/denom
    result = sorted([(docID, scores[docID]) for docID in scores], key = lambda x: x[1], reverse=True)
    return result[:K] # returns the Kth most relevat documents to the query the list of words we search for

if __name__ == "__main__":
    if all(name in globals() for name in ("train", "V", "myCorpus", "fileNames")):
        Nc = [len(classList) for classList in train]
        highestMIwords = selectFeaturesByMI(Nc ,V, 5)
        dictionary, lengths = createIndex(myCorpus, fileNames)
    else:
        print("Пуснете първо Trie.py и BernoulliTrain.py в същата сесия, за да има train, V, myCorpus и fileNames.")
