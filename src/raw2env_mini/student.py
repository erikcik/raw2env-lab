"""A very small trainable baseline: multinomial naive Bayes from question words to query intent.

Table, column and value are read from the question by schema matching; only the intent is learned.
"""
import math
from collections import Counter

from .build import INTENTS
from .data import Source


def features(question: str, source: Source) -> list:
    """Words of the question with schema terms removed, so the model cannot memorise a database."""
    schema = {source.table, source.group, *source.values, *source.measures}
    return [word for word in question.lower().split() if word not in schema]


def link(question: str, source: Source) -> tuple:
    words = question.lower().split()
    value = next((w for w in words if w in source.values), source.values[0])
    measure = next((w for w in words if w in source.measures), source.measures[0])
    return source.table, source.group, value, measure


class Student:
    def __init__(self):
        self.labels = Counter()
        self.words = {name: Counter() for name in INTENTS}

    def train(self, examples: list) -> "Student":
        """examples: (feature list, intent) pairs."""
        for words, intent in examples:
            self.labels[intent] += 1
            self.words[intent].update(words)
        return self

    def intent(self, words: list) -> str:
        vocabulary = {w for counts in self.words.values() for w in counts}
        total = sum(self.labels.values())

        def score(name):
            prior = math.log((self.labels[name] + 1) / (total + len(INTENTS)))
            size = sum(self.words[name].values()) + len(vocabulary) + 1
            return prior + sum(math.log((self.words[name][w] + 1) / size) for w in words if w in vocabulary)

        return max(INTENTS, key=score)     # ties go to the first intent, so a base model is fixed
