import re
import numpy as np
from rank_bm25 import BM25Okapi

from embeddings import Embedder


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class HybridRetriever:

    def __init__(self, articles):

        self.articles = articles

        self.embedder = Embedder()

        # Generate article embeddings once
        self.vectors = self.embedder.embed_articles(articles)

        # Build BM25 keyword index
        corpus = [
            tokenize(a["title"] + " " + a["content"])
            for a in articles
        ]

        self.bm25 = BM25Okapi(corpus)

    def search(self, query, top_k=5):

        # 1. Semantic search
        query_vector = self.embedder.embed_query(query)

        cosine_scores = self.vectors @ query_vector

        semantic_rank = np.argsort(-cosine_scores)[:10]

        # 2. Keyword search
        bm25_scores = self.bm25.get_scores(tokenize(query))

        keyword_rank = [
            i for i in np.argsort(-bm25_scores)
            if bm25_scores[i] > 0
        ][:10]

        # 3. Reciprocal Rank Fusion
        scores = {}
        k = 60

        for ranking in [semantic_rank, keyword_rank]:

            for rank, idx in enumerate(ranking, start=1):

                scores[idx] = (
                    scores.get(idx, 0) + 1 / (k + rank)
                )

        # 4. Sort combined rankings
        ranked = sorted(
            scores,
            key=scores.get,
            reverse=True
        )[:top_k]

        # 5. Return articles with scores
        results = []

        for idx in ranked:

            article = self.articles[idx].copy()

            article["cosine_score"] = float(cosine_scores[idx])
            article["bm25_score"] = float(bm25_scores[idx])
            article["rrf_score"] = float(scores[idx])

            results.append(article)

        return results


if __name__ == "__main__":

    from ingestion import load_articles, get_active_articles

    articles = get_active_articles(load_articles())

    retriever = HybridRetriever(articles)

    query = "How much is the installation fee?"

    results = retriever.search(query)

    for article in results:

        print(
            article["id"],
            article["title"],
            round(article["cosine_score"], 4),
            round(article["rrf_score"], 4)
        )