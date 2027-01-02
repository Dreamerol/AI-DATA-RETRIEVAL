import math
import random

import numpy as np

from BernoulliTrain import (
    applyBernoulliNB,
    applyBernoulliNB_faster,
    applyBernoulliNB_slow,
    applyMultinomialNB,
    calcInitialProb,
    splitData,
    testClassifier,
    trainBernoulliNB,
    trainMultinomialNB,
)
from Co_occurenceMatrix import PMI_matrix, co_occurrence_matrix, extractDictionary
from CrossEntropy import (
    crossEntropyM,
    crossEntropyS,
    gradCrossEntropy,
    gradCrossEntropyS,
    gradientDescent,
    sigmoid,
    softmaxM,
    softmaxV,
)
from MarkovModel import MarkovModel
from Trie import (
    ProgressBar,
    Trie,
    findDocsPreffix,
    findWordsIntersection,
    intersect,
    intersectLists,
    union,
)
from kNearestNbrs import Kmeans, corpusEmbedding, docVector, naiveSeed
from similaritiesDocs import cosineScore, createIndex, selectFeaturesByFrequency, selectFeaturesByMI


class FakeCorpus:
    def __init__(self, docs):
        self.docs = docs
        self._fileids = list(docs.keys())

    def fileids(self):
        return list(self._fileids)

    def words(self, fileid):
        return list(self.docs[fileid])


def sample_docs():
    return {
        "sport/a.txt": ["football", "team", "goal", "win"],
        "sport/b.txt": ["football", "match", "team", "play"],
        "sport/c.txt": ["ball", "goal", "match", "win"],
        "tech/d.txt": ["computer", "code", "data", "model"],
        "tech/e.txt": ["python", "code", "model", "vector"],
        "tech/f.txt": ["data", "vector", "python", "computer"],
    }


def sample_corpus():
    docs = sample_docs()
    return FakeCorpus(docs), list(docs.keys())


def test_trie_and_index_helpers():
    trie = Trie()
    for word in ["team", "tech", "тест", "тема"]:
        trie.addWord(word)
    assert trie.inTrie("team")
    assert not trie.inTrie("tea")
    assert sorted(trie.getWordsFromPreffix("te")) == ["team", "tech"]

    assert intersect([1, 2, 4], [2, 3, 4]) == [2, 4]
    assert union([1, 3], [2, 3, 4]) == [1, 2, 3, 4]
    assert intersectLists([[1, 2, 3], [2, 3, 4], [0, 2, 3]]) == [2, 3]

    dictionary = {"team": [0, 1, 2], "tech": [2, 3], "тест": [5], "тема": [5, 6]}
    result = findDocsPreffix(["te", "т"], trie, dictionary)
    assert result == []


def test_progress_bar_handles_small_counts():
    pb = ProgressBar(barWidth=10)
    pb.start(3)
    for _ in range(3):
        pb.tick()
    pb.stop()
    assert pb.period == 1


def test_markov_model_basic_flow():
    corpus = [
        ["<START>", "we", "like", "data", "<END>"],
        ["<START>", "we", "like", "models", "<END>"],
        ["<START>", "they", "like", "data", "<END>"],
    ]
    model = MarkovModel(corpus, K=3, dictionarLimit=10)
    p = model.prob("data", ("like",), alpha=0.4)
    assert 0.0 <= p <= 1.0
    logp = model.sentenceLogProbability(["<START>", "we", "like", "data", "<END>"], alpha=0.4)
    assert math.isfinite(logp)
    cont = model.bestContinuation(["<START>", "we", "like"], alpha=0.4, n=2)
    assert len(cont) <= 2
    assert all(w not in {"<END>", "<UNK>", "<START>"} for w, _ in cont)
    pp = model.perplexity(corpus, alpha=0.4)
    assert pp > 0


def test_markov_model_oov_and_boundaries():
    corpus = [
        ["<START>", "we", "like", "data", "<END>"],
        ["<START>", "we", "like", "models", "<END>"],
        ["<START>", "they", "like", "data", "<END>"],
    ]
    model = MarkovModel(corpus, K=3, dictionarLimit=10)
    assert model.kgrams[tuple()].get("<UNK>", 0) > 0

    oov = ["<START>", "we", "like", "unknownword", "<END>"]
    logp = model.sentenceLogProbability(oov, alpha=0.4)
    assert math.isfinite(logp)
    pp = model.perplexity([oov], alpha=0.4)
    assert math.isfinite(pp) and pp > 0

    assert model.substituteUnknownWords(["one"]) == ["<UNK>"]
    assert model.substituteUnknownWords([]) == []

    cont = model.bestContinuation(["<START>", "we", "like"], alpha=0.4, n=5)
    assert cont
    assert all(w not in {"<END>", "<UNK>", "<START>"} for w, _ in cont)


def test_nb_training_and_classification():
    docs, file_names = sample_corpus()
    classes = ["sport", "tech"]
    class_words = [[docs.words(f) for f in file_names if f.startswith(c + "/")] for c in classes]
    test, train = splitData(class_words, testFraction=0.34)
    cond_prob, prior, vocab = trainBernoulliNB(train)
    initial = calcInitialProb(cond_prob)
    pred = applyBernoulliNB(prior, cond_prob, initial, ["football", "goal"])
    pred2 = applyBernoulliNB_faster(prior, cond_prob, ["football", "goal"], initial)
    pred3 = applyBernoulliNB_slow(prior, cond_prob, ["football", "goal"])
    assert pred in (0, 1)
    assert pred == pred2 == pred3

    cond_m, prior_m, _ = trainMultinomialNB(train)
    pred_m = applyMultinomialNB(prior_m, cond_m, ["computer", "code"])
    assert pred_m in (0, 1)

    cm, precision, recall, P, R, F1 = testClassifier(test, lambda text: applyBernoulliNB(prior, cond_prob, initial, text))
    assert len(cm) == 2 and len(cm[0]) == 2
    assert 0.0 <= P <= 1.0 and 0.0 <= R <= 1.0 and 0.0 <= F1 <= 1.0


def test_similarity_and_feature_selection():
    docs, file_names = sample_corpus()
    dictionary, lengths = createIndex(docs, file_names)
    scores = cosineScore(["football", "goal"], 2, dictionary, lengths)
    assert scores
    assert scores[0][0] in range(len(file_names))

    classes = ["sport", "tech"]
    class_words = [[docs.words(f) for f in file_names if f.startswith(c + "/")] for c in classes]
    _, train = splitData(class_words, testFraction=0.34)
    _, _, V = trainBernoulliNB(train)
    Nc = [len(c) for c in train]
    freq = selectFeaturesByFrequency(V, 3)
    mi = selectFeaturesByMI(Nc, V, 3)
    assert len(freq) <= 3
    assert len(mi) <= 3


def test_cooccurrence_and_pmi():
    corpus = [["a", "b", "c", "a"], ["b", "c", "c"]]
    X, words, pos = co_occurrence_matrix(corpus, window_size=1, limit=10)
    assert X.shape == (3, 3)
    assert set(words) == {"a", "b", "c"}
    pmi = PMI_matrix(X + 1)
    assert pmi.shape == X.shape
    assert np.all(np.isfinite(pmi))


def test_cross_entropy_and_gradient_descent():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    w_true = np.array([1.5, -2.0, 0.5])
    y = (1 / (1 + np.exp(-(X @ w_true))) > 0.5).astype(float)
    w0 = np.zeros(3)
    b0 = 0.0
    loss0 = crossEntropyS(X, y, w0, b0)
    dw, db = gradCrossEntropyS(X, y, w0, b0)
    assert dw.shape == (3,)
    w, b, ce_list, tce_list = gradientDescent(X, y, X, y, w0, b0, crossEntropyS, gradCrossEntropyS, alpha=0.5)
    assert crossEntropyS(X, y, w, b) <= loss0
    assert len(ce_list) == len(tce_list) == 10

    Y = (y > 0.5).astype(int)
    W0 = np.zeros((3, 2))
    b2 = np.zeros(2)
    loss_m0 = crossEntropyM(X, Y, W0, b2)
    dW, db2 = gradCrossEntropy(X, Y, W0, b2)
    assert dW.shape == (3, 2)
    assert db2.shape == (2,)
    W, b2f, _, _ = gradientDescent(X, Y, X, Y, W0, b2, crossEntropyM, gradCrossEntropy, alpha=0.5)
    assert crossEntropyM(X, Y, W, b2f) <= loss_m0


def test_kmeans_and_embeddings():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(-2, 0.2, size=(10, 2)), rng.normal(2, 0.2, size=(10, 2))])
    centers = Kmeans(X, 2, naiveSeed, maxIter=20)
    assert centers.shape == (2, 2)
    dist = np.linalg.norm(centers[0] - centers[1])
    assert dist > 1.0

    embedding = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    word2ind = {"cat": 0, "dog": 1, "pet": 2}
    vec = docVector(["cat", "cat", "dog"], embedding, word2ind)
    assert vec.shape == (2,)
    emb = corpusEmbedding([["cat"], ["dog", "pet"]], embedding, word2ind)
    assert emb.shape == (2, 2)


def test_trie_empty_and_missing_guards():
    trie = Trie()
    dictionary = {"a": [1, 2], "b": [2, 3]}
    assert findWordsIntersection(dictionary, ["missing", "a"]) == []
    assert intersectLists([]) == []
    assert findDocsPreffix([], trie, dictionary) == []
    trie.addWord("apple")
    assert findDocsPreffix(["app"], trie, {"apple": [0, 1]}) == [0, 1]


def test_similarity_guards_and_case_insensitive():
    docs = FakeCorpus({"1.txt": ["Hello", "World"], "2.txt": ["Hello", "World"]})
    dictionary, lengths = createIndex(docs, docs.fileids())
    # both docs contain every token -> idf = 0 -> lengths = 0
    assert lengths == [0.0, 0.0]
    assert cosineScore(["hello"], 2, dictionary, lengths) == []

    vocab = {"a": [1, 2]}
    assert selectFeaturesByFrequency(vocab, 0) == set()
    assert selectFeaturesByMI([3, 4], vocab, 0) == set()


def test_cross_entropy_numerically_stable_and_no_mutation():
    logits = np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 1000.0]])
    probs = softmaxM(logits)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(np.isfinite(softmaxV(logits[0])))

    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([1.0, 0.0])
    w0 = np.array([1000.0, -1000.0])
    b0 = 1000.0
    ce = crossEntropyS(X, y, w0, b0)
    assert np.isfinite(ce)

    W0 = np.zeros((2, 3))
    bb0 = np.zeros(3)
    w_in = W0.copy()
    b_in = bb0.copy()
    gradientDescent(X, np.array([0, 1]), X, np.array([0, 1]), W0, bb0, crossEntropyM, gradCrossEntropy, alpha=0.1)
    assert np.array_equal(W0, w_in)
    assert np.array_equal(bb0, b_in)


def test_naive_bayes_feature_and_empty_guards():
    cond_prob = {"a": [0.5, 0.5], "b": [0.99, 0.01]}
    prior = [0.5, 0.5]
    init = calcInitialProb(cond_prob)
    assert applyBernoulliNB(prior, cond_prob, init, [], features={"a"}) == 0
    assert applyBernoulliNB_faster(prior, cond_prob, [], init, features={"a"}) == 0
    assert applyBernoulliNB_slow(prior, cond_prob, [], features={"a"}) == 0

    prior_skew = [0.4, 0.6]
    assert applyBernoulliNB(prior_skew, cond_prob, init, ["b"], features=set()) == 1
    assert applyBernoulliNB_faster(prior_skew, cond_prob, ["b"], init, features=set()) == 1
    assert applyBernoulliNB_slow(prior_skew, cond_prob, ["b"], features=set()) == 1

    cp2 = {"a": [0.1, 0.9], "b": [0.99, 0.01]}
    assert applyBernoulliNB_slow([0.5, 0.5], cp2, ["a", "b"], features={"a"}) == 1

    class_words = [["a", "b"], ["c", "d"]]
    snapshot = [list(w) for w in class_words]
    test_data, train_data = splitData(class_words, testFraction=0.34)
    assert class_words == snapshot
    assert all(len(t) == 1 for t in test_data) and all(len(t) == 1 for t in train_data)
    empty_test, empty_train = splitData([["only"]], testFraction=0.34)
    assert empty_test == [[]] and empty_train == [["only"]]

    cm, precision, recall, P, R, F1 = testClassifier([[], []], lambda t: 0)
    assert P == 0.0 and R == 0.0 and F1 == 0.0 and precision == [0.0, 0.0]

    cp_e, pr_e, _ = trainBernoulliNB([[["good", "movie"]], []])
    init_e = calcInitialProb(cp_e)
    assert pr_e == [1.0, 0.0]
    assert applyBernoulliNB(pr_e, cp_e, init_e, ["good"]) == 0
    assert applyBernoulliNB_faster(pr_e, cp_e, ["good"], init_e) == 0
    assert applyBernoulliNB_slow(pr_e, cp_e, ["good"]) == 0

    cp_0, pr_0, _ = trainBernoulliNB([[], []])
    assert pr_0 == [0.0, 0.0]
    assert applyBernoulliNB(pr_0, cp_0, calcInitialProb(cp_0), ["good"]) == 0
    cp_m, pr_m, _ = trainMultinomialNB([[], []])
    assert applyMultinomialNB(pr_m, cp_m, ["good"]) == 0
    assert calcInitialProb({}) == []


def test_pmi_zero_rows_and_limits():
    import warnings

    corpus = [["a", "b", "a"], ["b", "a"], ["c"]]
    X, words, pos = co_occurrence_matrix(corpus, window_size=1, limit=10)
    assert X.shape == (3, 3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        pmi = PMI_matrix(X)
        assert pmi.shape == X.shape
        assert np.all(np.isfinite(pmi))

        neg_c = np.array([[100.0, 1.0], [1.0, 100.0]])
        neg_pmi = PMI_matrix(neg_c)
        assert neg_pmi[0, 1] < 0.0
        assert np.all(np.isfinite(neg_pmi))

        pmi_zero = PMI_matrix(np.zeros((3, 3)))
        assert np.all(np.isfinite(pmi_zero)) and np.all(pmi_zero == 0.0)

        sparse_c = np.array([[2.0, 0.0], [0.0, 0.0]])
        pmi_sparse = PMI_matrix(sparse_c)
        assert np.all(np.isfinite(pmi_sparse))
        assert np.all(pmi_sparse == 0.0)

        zero_row_c = np.array([[2.0, 1.0], [0.0, 0.0]])
        pmi_zero_row = PMI_matrix(zero_row_c)
        assert np.all(np.isfinite(pmi_zero_row))
        assert np.all(pmi_zero_row[1, :] == 0.0) and np.all(pmi_zero_row[:, 1] == 0.0)

        assert PMI_matrix(np.zeros((0, 0))).shape == (0, 0)
        assert PMI_matrix(np.zeros((0, 2))).shape == (0, 2)

        assert extractDictionary(corpus, limit=0) == ([], {})
        assert extractDictionary(corpus, limit=-3) == ([], {})


def test_kmeans_limits_empty_clusters_and_empty_corpus():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 0.0]])
    seed_fn = lambda data, k: data[:k]
    c0 = Kmeans(X, 2, seed_fn, maxIter=0)
    assert np.allclose(c0, X[:2])
    c1 = Kmeans(X, 2, seed_fn, maxIter=1)
    assert not np.allclose(c1, X[:2])

    dup_X = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]])
    dup_snapshot = dup_X.copy()
    dup_seed = lambda data, k: data[[0, 0, 2]]
    dup_centers = Kmeans(dup_X, 3, dup_seed, maxIter=10)
    assert dup_centers.shape == (3, 2)
    assert np.all(np.isfinite(dup_centers))
    assert np.array_equal(dup_X, dup_snapshot)

    with np.testing.assert_raises(ValueError):
        Kmeans(X, 4, naiveSeed, maxIter=5)
    with np.testing.assert_raises(ValueError):
        Kmeans(X, 0, naiveSeed, maxIter=5)

    embedding = np.array([[1.0, 0.0], [0.0, 1.0]])
    word2ind = {"cat": 0, "dog": 1}
    assert corpusEmbedding([], embedding, word2ind).shape == (0, 2)
