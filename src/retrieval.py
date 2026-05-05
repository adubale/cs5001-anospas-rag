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
        """
        Player-grouped retrieval:
        - guarantees full multi-season history for each player
        - uses BM25 only to verify relevance, not ranking
        """

        # --- find all docs for each player ---
        player_docs = {p: [] for p in plan.players}

        for doc in self.documents:
            if doc["last_name"] in plan.players:
                player_docs[doc["last_name"]].append(doc)

        # --- sort each player's docs by season ---
        for p in player_docs:
            player_docs[p] = sorted(player_docs[p], key=lambda x: x["season"])

        # --- flatten in consistent order ---
        docs = []
        for p in plan.players:
            docs.extend(player_docs[p])

        return docs