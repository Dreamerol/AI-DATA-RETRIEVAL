import nltk
import sys
from nltk.corpus import PlaintextCorpusReader
import numpy as np

corpus_root = '.\JOURNALISM.BG'
nltk.data.path.append(corpus_root)
myCorpus = PlaintextCorpusReader(corpus_root, '.*\\.txt')
fileNames = myCorpus.fileids()

# prints all the words in the passed file - myCorpus is an object for reading files using tokenization of the content
print(myCorpus.words(fileNames[5]))
print(len(myCorpus.fileids())) # prints the number of filesin the directory

# print information from the documents
def printDocsInfo(myCorpus, fileIds, docIDs):
    for docID in docIDs:
        print("Doc ID", docID)
        text = myCorpus.words(fileIds[docID])
        for word in text:
            print(word, end=' ')
        print()

printDocsInfo(myCorpus, fileNames, [5, 6])


class ProgressBar:
    def __init__(self, barWidth = 55):
        self.barWidth = barWidth # the length of the bar
        self.period = None

    def start(self, count):
        self.item = 0
        self.period = int(count / self.barWidth) # how much time to wait until next-
                                                 # if we have one hundred docs for ten - then on each ten docs we display one -
        sys.stdout.write("[" + (" "  * self.barWidth) + "]")
        sys.stdout.flush() # flush displays the stuff in the buffer

    def tick(self):
        if self.item > 0 and self.item % self.period == 0: # for example if we are on tenth twentieth doc we display it
            progress = self.item // self.period # dividing by the period to see how much - to put
            sys.stdout.write(f"\r[{'-' *progress}{' '*(self.barWidth - progress)}]") 
            sys.stdout.flush() 
        self.item += 1
    def stop(self):
        sys.stdout.write("\r[" + ("-" * self.barWidth) + "]\n")


bar = ProgressBar() # initializing an object to watch the progress
bar.start(len(fileNames))

'''
INVERTED INDEX ALGORITHM - the idea is for each word in the document
we write it to the dictionary as a key and write the documents IDs as values to that key
for example the word 'water' : [5, 6] if we have seen it we add the next index in the end 
of the list 'water' : [5, 6, 55], otherwise we add it as a new key -> 'water' : [55]
'''
dictionary = {}
for docID, filename in enumerate(fileNames):
    bar.tick()
    text = myCorpus.words(filename)
    for token in text:
        if not token.isalnum():
            continue
        term = token.lower()
        if term in dictionary:
            indexes = dictionary[term]
            if indexes[-1] < docID:
                dictionary[term].append(docID)
        else:
            dictionary[term] = [docID]
bar.stop()
'''
ALGORITHM FOR FINDING THE INTERSECTION OF WORDS LOCATIONS
First we apply the intersection of two lists
'''

def intersect(list_one, list_two):
    l_one = 0
    l_two = 0
    answer = []

    while l_one < len(list_one) and l_two < len(list_two):
        if list_one[l_one] == list_two[l_two]:
            answer.append(list_one[l_one]) 
            l_one += 1
            l_two += 1
        elif list_one[l_one] < list_two[l_two]:
            l_one += 1
        else:
            l_two += 1
    return answer


def union(list_one, list_two):
    l_one = 0
    l_two = 0
    answer = []

    while l_one < len(list_one) and l_two < len(list_two):
        if list_one[l_one] == list_two[l_two]:
            answer.append(list_one[l_one]) 
            l_one += 1
            l_two += 1
        elif list_one[l_one] < list_two[l_two]:
            l_one += 1
            answer.append(list_one[l_one])
        else:
            answer.append(list_two[l_two])
            l_two += 1
            
    while l_one < len(list_one):
        answer.append(list_one[l_one])
        l_one += 1
    while l_two < len(list_two):
            answer.append(list_two[l_two])
            l_two += 1
    return answer

def union(list_one, list_two):
    l_one = 0
    l_two = 0
    answer = []

    while l_one < len(list_one) or l_two < len(list_two):
        if list_one[l_one] == list_two[l_two]:
            l_one += 1
            l_two += 1
            answer.append(list_one[l_one]) 

        elif list_one[l_one] < list_two[l_two] :
            l_one += 1
            answer.append(list_one[l_one]) 
        else:
            l_two += 1
    return answer

# here we pass multiple lists that we want to intersect
def intersectLists(Lists):
    finalLists = sorted(Lists, key = lambda x: len(x))
    '''
     we need to sort the lists by len to decrease the computational time 
     because the complexity of intersect function is O(n, m) so if we first 
     intesrect the smallest ones - fewer elements will remain so n will be decreased
     and the number of computations is lowered 
    '''
    answer = finalLists[0]
    for i in range(1, len(finalLists)):
        answer = intersect(answer, finalLists[i])
    return answer

# in that function we pass the words we want to intersect the documentIDs
def findWordsIntersection(dictionary, words):
    indexes = [dictionary[word] for word in words] # getting the docIDs lists for each word
    return intersectLists(indexes)

class Trie:
    def __init__(self):
        self.stateTransitions = [{}]
        self.finalStates = set()

    def traverse(self, word, initialState = 0):
        s = initialState
        i = 0
        while i < len(word) and word[i] in self.stateTransitions[s]:
            s = self.stateTransitions[s][word[i]]
            i += 1
        return s, i
    
    def isFinal(self, s):
        return s in self.finalStates

    def inTrie(self, word):
        s, i = self.traverse(word)
        return s in self.finalStates and i == len(word)

    def addWord(self, word):
        s, i = self.traverse(word)
        while i < len(word):
            newState = len(self.stateTransitions)
            self.stateTransitions.append({})
            self.stateTransitions[s][word[i]] = newState
            s = newState
            i += 1
        self.finalStates.add(s)

    def getWordsFromState(self, s):
        answer = []
        if s in self.finalStates:
            answer.append('')
        st = self.stateTransitions[s]
        for (char, nextState) in st.items():
            answer += [ char + word for word in self.getWordsFromState(nextState)]
        return answer

    def getWordsFromPreffix(self, preffix):
        s, i = self.traverse(preffix)
        if i != len(preffix):
            return []
        return [preffix + word for word in self.getWordsFromState(s)]

def findDocsPreffix(preffixes, trie, dictionary):
    items = []
    for pr in preffixes:
        listo = []
        for term in trie.getWordsFromPreffix(pr):       
            listo = union(listo, dictionary[term])
        items.append(listo)
    return intersectLists(items)

dictionaryTrie = Trie()
result = findDocsPreffix(['култур', 'обмен', 'теат'], dictionaryTrie, dictionary)
