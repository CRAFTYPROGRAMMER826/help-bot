from sentence_transformers import SentenceTransformer


class Embedder:

    def __init__(self):
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    def embed_articles(self, articles):

        texts = [
            article["title"] + "\n" + article["content"]
            for article in articles
        ]

        return self.model.encode(
            texts,
            normalize_embeddings=True
        )

    def embed_query(self, query):

        return self.model.encode(
            query,
            normalize_embeddings=True
        )


if __name__ == "__main__":

    from ingestion import load_articles, get_active_articles

    articles = get_active_articles(load_articles())

    embedder = Embedder()

    vectors = embedder.embed_articles(articles)

    print("Article embeddings:", vectors.shape)

    query = embedder.embed_query(
        "What is the installation fee?"
    )

    print("Query embedding:", query.shape)