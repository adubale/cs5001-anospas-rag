from rank_bm25 import BM25Okapi
import numpy as np


def tokenize(text: str):
    return text.lower().split()


class Retriever:
    def __init__(self, documents):
        self.documents = documents
        corpus = [doc["text"] for doc in documents]
        tokenized_corpus = [tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, plan):
        query_tokens = plan.players + [str(y) for y in plan.years]
        scores = self.bm25.get_scores(query_tokens)

        for i, doc in enumerate(self.documents):
            if doc["last_name"] in plan.players:
                scores[i] += 5
            if doc["season"] in plan.years:
                scores[i] += 3

        top_indices = np.argsort(scores)[::-1][:plan.k]
        return [self.documents[i] for i in top_indices]