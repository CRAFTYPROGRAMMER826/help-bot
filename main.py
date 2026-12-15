import csv
import time

from ingestion import (
    load_articles,
    get_active_articles,
    QUESTIONS_PATH,
    BASE_DIR
)

from retrieval import HybridRetriever
from generation import AnswerGenerator


class RAGPipeline:

    def __init__(self):

        self.articles = load_articles()

        self.active_articles = get_active_articles(
            self.articles
        )

        self.retriever = HybridRetriever(
            self.active_articles
        )

        self.generator = AnswerGenerator()

    def answer_question(self, question):

        retrieved = self.retriever.search(
            question,
            top_k=5
        )

        result = self.generator.generate(
            question,
            retrieved
        )

        result["retrieved_articles"] = retrieved

        return result


def run_batch():

    pipeline = RAGPipeline()

    answered = 0
    unanswered = 0
    errors = 0

    output_path = BASE_DIR / "answers.csv"

    with open(QUESTIONS_PATH, encoding="utf-8") as source:

        questions = list(csv.DictReader(source))

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as output:

        writer = csv.DictWriter(
            output,
            fieldnames=["id", "answer", "article_ids"]
        )

        writer.writeheader()

        for index, row in enumerate(questions, start=1):

            try:

                result = pipeline.answer_question(
                    row["question"]
                )

                if result["status"] == "ANSWERED":
                    answered += 1
                else:
                    unanswered += 1

            except Exception as error:

                print(f"Error in {row['id']}: {error}")

                errors += 1

                result = {
                    "answer": "Unable to generate an answer due to a processing error.",
                    "article_ids": []
                }

            writer.writerow({
                "id": row["id"],
                "answer": result["answer"],
                "article_ids": ";".join(result["article_ids"])
            })

            output.flush()

            print(
                f"[{index}/{len(questions)}] "
                f"{row['id']} processed"
            )

            time.sleep(1)

    print("\n--- FINAL REPORT ---")
    print("Total questions:", len(questions))
    print("Answered:", answered)
    print("Unanswerable:", unanswered)
    print("Processing errors:", errors)
    print("Output:", output_path)


if __name__ == "__main__":

    run_batch()