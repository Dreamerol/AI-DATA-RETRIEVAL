import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODULES = [
    "BernoulliTrain.py",
    "Co_occurenceMatrix.py",
    "CrossEntropy.py",
    "MarkovModel.py",
    "Trie.py",
    "kNearestNbrs.py",
    "similaritiesDocs.py",
]


def test_all_modules_parse():
    for name in MODULES:
        source = (REPO / name).read_text(encoding="utf-8")
        ast.parse(source, filename=name)


def test_expected_public_symbols_exist():
    assert (REPO / "Trie.py").read_text(encoding="utf-8").find("class Trie") != -1
    assert (REPO / "MarkovModel.py").read_text(encoding="utf-8").find("class MarkovModel") != -1
