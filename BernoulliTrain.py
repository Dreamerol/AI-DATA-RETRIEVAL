import math
import random


def _logProb(p):
    return math.log(p) if p > 0.0 else float("-inf")


def _activeTerms(condProb, features):
    if features is None:
        return list(condProb.keys())
    featureSet = set(features)
    return [t for t in condProb if t in featureSet]


def _baselineFromTerms(condProb, activeTerms, classesCount):
    return [sum((math.log1p(-condProb[t][c]) for t in activeTerms), 0.0) for c in range(classesCount)]


def _alignBaseline(baseline, classesCount):
    result = [float(v) for v in baseline[:classesCount]]
    if len(result) < classesCount:
        result.extend(0.0 for _ in range(classesCount - len(result)))
    return result


def splitData(classWords, testFraction = 0.1):
    if not (0.0 <= testFraction <= 1.0):
        raise ValueError("testFraction must be between 0 and 1")
    testData = []
    trainData = []
    rng = random.Random(42)
    for c in range(len(classWords)):
        classList = list(classWords[c])
        rng.shuffle(classList)
        n = len(classList)
        testCount = int(n * testFraction)
        if testFraction > 0.0 and n > 1 and testFraction < 1.0:
            testCount = min(n - 1, max(1, testCount))
        elif testFraction >= 1.0:
            testCount = n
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
    prior = [(Nc[c] / N) if N > 0 else 0.0 for c in range(classesCount)]
    condProb = {}
    for t in V:
        condProb[t] = [(V[t][c] + 1) / (Nc[c] + 2) for c in range(classesCount)] # count of docs where we see word / all the docs of the class
    return condProb, prior, V

def applyBernoulliNB_slow(prior, condProb, text, features = None ):
    terms = set([ token.lower() for token in text if token.isalpha()])
    activeTerms = _activeTerms(condProb, features)
    maxScore = None
    answer = 0
    for c in range(len(prior)):
        score = _logProb(prior[c])
        for t in activeTerms:
            if t in terms:
                score += math.log(condProb[t][c]) # the words are independent events so log[pq] = logp + logq
                # we multiply the probability of class c with the probability of the word to be from the given class
                # and we iterate through all the words in the document
            else:
                score += math.log1p(-condProb[t][c])
        if maxScore is None or score > maxScore:
            maxScore = score
            answer = c
    return answer
 # for each word we calculate the probability that it isn't in the text and then if we find it we add the logp -log[1 - p] = log[p/[1 - p]]
def calcInitialProb(condProb):
    if not condProb:
        return []
    classesCount = len(next(iter(condProb.values())))
    return _baselineFromTerms(condProb, list(condProb.keys()), classesCount)


def applyBernoulliNB(prior, condProb, initialCondProb, text, features = None ):
    terms = set([ token.lower() for token in text if token.isalpha() ] )
    activeSet = set(_activeTerms(condProb, features))
    baseline = _alignBaseline(initialCondProb, len(prior)) if features is None else _baselineFromTerms(condProb, [t for t in condProb if t in activeSet], len(prior))
    maxScore = None
    answer = 0
    for c in range(len(prior)):
        score = _logProb(prior[c]) + baseline[c]
        for t in terms:
            if t not in activeSet: continue
            score += math.log( condProb[t][c] / (1.0 - condProb[t][c]) )
        if maxScore is None or score > maxScore:
            maxScore = score
            answer = c
    return answer

# the idea is instead of iterating through all the words every time - we just calc the initial probs and just add/substract when we find an absent word in the termlist
def applyBernoulliNB_faster(prior, condProb, text, initialProb, features = None ):
    terms = set([ token.lower() for token in text if token.isalpha()])
    activeSet = set(_activeTerms(condProb, features))
    baseline = _alignBaseline(initialProb, len(prior)) if features is None else _baselineFromTerms(condProb, [t for t in condProb if t in activeSet], len(prior))
    maxScore = None
    answer = 0
    for c in range(len(prior)):
        score = _logProb(prior[c]) + baseline[c]
        for t in terms:
            if t not in activeSet: continue
            score += math.log(condProb[t][c] / (1.0 - condProb[t][c])) # so we sybstract the prob of non seen word + logp of he seen word

        if maxScore is None or score > maxScore:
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
    prior = [(Nc[c] / N) if N > 0 else 0.0 for c in range(classesCount)]
    # Tc - the number of all the words in the class, not the number of its documents
    Tc = [sum(V[t][c] for t in V) for c in range(classesCount)]
    condProb = {}
    for t in V:
        condProb[t] = [(V[t][c] + 1) / max(1, Tc[c] + len(V)) for c in range(classesCount)]
    return condProb, prior, V

# only the words that are in the text count here, so there is no initialProb for the absent words
def applyMultinomialNB(prior, condProb, text):
    terms = [ token.lower() for token in text if token.isalpha()]
    maxScore = None
    answer = 0
    for c in range(len(prior)):
        score = _logProb(prior[c])
        for t in terms:

            if t not in condProb: continue
            score += math.log(condProb[t][c])

        if maxScore is None or score > maxScore:
            maxScore = score
            answer = c
    return answer

# confusion matrix the rows and cols are with the classes we add one on the predicted class column
def testClassifier(test, gamma):
    L = [len(c) for c in test]
    classesCount = len(test)
    confusionMatrix = [[0] * classesCount for _ in range(classesCount)]
    for c in range(classesCount):
        for text in test[c]:
            c_predicted = gamma(text)
            confusionMatrix[c][c_predicted] += 1
    precision = []
    recall = []
    Fscore = []
    for c in range(classesCount):
        extracted = sum(confusionMatrix[x][c] for x in range(classesCount))
        p_c = confusionMatrix[c][c] / extracted if extracted > 0 else 0.0 # right predicted classes/ all predicted classes
        r_c = confusionMatrix[c][c] / L[c] if L[c] > 0 else 0.0 # right predicted classes/ all real classes
        precision.append(p_c)
        recall.append(r_c)
        Fscore.append(2.0 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0.0 else 0.0)
    total = sum(L)
    if total == 0:
        return confusionMatrix, precision, recall, 0.0, 0.0, 0.0
    P = sum(L[c] * precision[c] for c in range(classesCount)) / total # we sum all the precisions weighted by class share
    R = sum(L[c] * recall[c] for c in range(classesCount)) / total
    F_one = 2 * R * P / (P + R) if (P + R) > 0.0 else 0.0
    return confusionMatrix, precision, recall, P, R, F_one

if __name__ == "__main__":
    if all(name in globals() for name in ("myCorpus", "fileNames")):
        classesSet = set([file[:file.find('/')] for file in fileNames])
        for c in classesSet:
            count = 0
            for file in fileNames:
                if file.startswith(c + "/"):
                    count += 1
            print(f"Class {c}    {count}")

        classWords = [[myCorpus.words(file) for file in fileNames if file.startswith(c + "/")] for c in classesSet]
        test, train = splitData(classWords)

        condProb, priorB, V = trainBernoulliNB(train)
        initialCondProb = calcInitialProb(condProb)

        gamma = lambda text : applyBernoulliNB(priorB, condProb,initialCondProb, text)
        confusionMatrix, precision, recall, P, R, F_one = testClassifier(test, gamma)
    else:
        print("За стартиране заредете първо myCorpus и fileNames (пуснете Trie.py в същата сесия).")
