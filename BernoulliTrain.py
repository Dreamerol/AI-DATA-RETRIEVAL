import math
import random


def splitData(classWords, testFraction = 0.1):
    testData = []
    trainData = []
    random.seed(42)
    for c in range(len(classWords)):
        classList = classWords[c]
        random.shuffle(classList)
        testCount = int(len(classList) * testFraction)
        testData.append(classList[:testCount])
        trainData.append(classList[testCount:])
    return testData, trainData


def trainBernoulliNB(train):
    N = sum(len(classList) for classList in train) 
    classesCount = len(train)
    V = {}
    i = 0
    for c in range(classesCount):
        for text in train[c]:
            i += 1
            terms = set([token.lower() for token in text if token.isalpha()])
            for term in terms:
                if term not in V:
                    V[term] = [0] * classesCount
                V[term][c] += 1
    Nc = [len(classList) for classList in train]
    prior = [Nc[c] / N for c in range(classesCount)]
    condProb = {}
    for t in V:
        condProb[t] = [(V[t][c] + 1) / (Nc[c] + 2) for c in range(classesCount)] # count of docs where we see word / all the docs of the class
    return condProb, prior, V

def applyBernoulliNB_slow(prior, condProb, text, features = None ):
    terms = set([ token.lower() for token in text if token.isalpha()])
    for c in range(len(prior)):
        score = math.log(prior[c])
        for t in condProb:
            if t in terms:
                score += math.log(condProb[t][c]) # the words are independent events so log[pq] = logp + logq
                # we multiply the probability of class c with the probability of the word to be from the given class
                # and we iterate through all the words in the document
            else:
                score += math.log(1.0 - condProb[t][c])
        if c == 0 or score > maxScore:
            maxScore = score
            answer = c
    return answer
 # for each word we calculate the probability that it isn't in the text and then if we find it we add the logp -log[1 - p] = log[p/[1 - p]]
def calcInitialProb(condProb):
    classesCount = len(list(condProb.values())[0])
    initialProb = [0.0] * classesCount
    for t in condProb:
        for c in range(classesCount):
            initialProb[c] += math.log(1.0 - condProb[t][c])
    return initialProb


def applyBernoulliNB(prior, condProb, initialCondProb, text, features = None ):
    terms = set([ token.lower() for token in text if token.isalpha() ] )
    for c in range(len(prior)):
        score = math.log(prior[c]) + initialCondProb[c]
        for t in terms:
            if t not in condProb: continue
            if features and t not in features: continue
            score += math.log( condProb[t][c] / (1.0 - condProb[t][c]) )
        if c == 0 or score > maxScore:
            maxScore = score
            answer = c
    return answer

# the idea is instead of iterating through all the words every time - we just calc the initial probs and just add/substract when we find an absent word in the termlist
def applyBernoulliNB_faster(prior, condProb, text, initialProb ):
    terms = set([ token.lower() for token in text if token.isalpha()])
    for c in range(len(prior)):
        score = math.log(prior[c]) + initialProb[c]
        for t in terms:
            
            if t not in condProb: continue
            score += math.log(condProb[t][c] / (1.0 - condProb[t][c])) # so we sybstract the prob of non seen word + logp of he seen word
            
        if c == 0 or score > maxScore:
            maxScore = score
            answer = c
    return answer

# the difference here is we have a list instead of set so the repetiiton of words matter and increase the probability if we have [good, good, movie] and oly [good, movie] -> the first one would be better
def trainMultinomialNB(train):
    N = sum(len(classList) for classList in train) 
    classesCount = len(train)
    V = {}
    i = 0
    for c in range(classesCount):
        for text in train[c]:
            i += 1
            terms = [token.lower() for token in text if token.isalpha()]
            for term in terms:
                if term not in V:
                    V[term] = [0] * classesCount
                V[term][c] += 1
    Nc = [len(classList) for classList in train]
    prior = [Nc[c] / N for c in range(classesCount)]
    # Tc - the number of all the words in the class, not the number of its documents
    Tc = [sum(V[t][c] for t in V) for c in range(classesCount)]
    condProb = {}
    for t in V:
        condProb[t] = [(V[t][c] + 1) / (Tc[c] + len(V)) for c in range(classesCount)]
    return condProb, prior, V

# only the words that are in the text count here, so there is no initialProb for the absent words
def applyMultinomialNB(prior, condProb, text):
    terms = [ token.lower() for token in text if token.isalpha()]
    for c in range(len(prior)):
        score = math.log(prior[c])
        for t in terms:
            
            if t not in condProb: continue
            score += math.log(condProb[t][c])
            
        if c == 0 or score > maxScore:
            maxScore = score
            answer = c
    return answer

# confusion matrix the rows and cols are with the classes we add one on the predicted class column
def testClassifier(test, gamma):
    L = [len(c) for c in test]
    i = 0
    classesCount = len(test)
    confusionMatrix = [[0] * classesCount for _ in range(classesCount)]
    for c in range(classesCount):
        for text in test[c]:
            i += 1
            c_predicted = gamma(text)
            confusionMatrix[c][c_predicted] += 1
    precision = []
    recall = []
    Fscore = []
    for c in range(classesCount):
        extracted = sum(confusionMatrix[x][c] for x in range(classesCount))
        if confusionMatrix[c][c] == 0:
            precision.append(0.0)
            recall.append(0.0)
            Fscore.append(0.0)
        else:
            precision.append(confusionMatrix[c][c]/extracted) # right predicted classes/ all predicted classes
            recall.append(confusionMatrix[c][c] /L[c]) # right predicted classes/ all real classes
            Fscore.append(2.0 *precision[c] * recall[c] / (precision[c] + recall[c]))
    P = sum(L[c] * precision[c]/sum(L) for c in range(classesCount)) # we sum all the precisions multiplied by a weight - the probability of thhe class class_i_num_docs/all_docs
    R = sum(L[c] * recall[c]/sum(L) for c in range(classesCount))
    F_one = 2*R*P/(P + R)
    return confusionMatrix, precision, recall, P, R, F_one

if __name__ == "__main__":
    if all(name in globals() for name in ("myCorpus", "fileNames")):
        classesSet = set([file[:file.find('/')] for file in fileNames])
        for c in classesSet:
            count = 0
            for file in fileNames:
                if file.startswith(c):
                    count += 1
            print(f"Class {c}    {count}")

        classWords = [[myCorpus.words(file) for file in fileNames if file.startswith(c)] for c in classesSet]
        test, train = splitData(classWords)

        condProb, priorB, V = trainBernoulliNB(train)
        initialCondProb = calcInitialProb(condProb)

        gamma = lambda text : applyBernoulliNB(priorB, condProb,initialCondProb, text)
        confusionMatrix, precision, recall, P, R, F_one = testClassifier(test, gamma)
    else:
        print("За стартиране заредете първо myCorpus и fileNames (пуснете Trie.py в същата сесия).")
