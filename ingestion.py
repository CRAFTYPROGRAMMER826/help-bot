from pathlib import Path
import re

BASE_DIR = Path(__file__).parent

DATA_DIR = BASE_DIR / "ml3-help-centre-answer-bot"

ARTICLES_DIR = DATA_DIR / "articles"
QUESTIONS_PATH = DATA_DIR / "questions.csv"

SUPERSEDED = {
    "A02": "A01",
    "A09": "A08",
    "A29": "A28"
}


def load_articles():
    articles = []

    for file in sorted(ARTICLES_DIR.glob("*.md")):

        text = file.read_text(encoding="utf-8")

        title = text.splitlines()[0].lstrip("# ").strip()

        article_id = re.search(
            r"Article:\s*(A\d+)", text
        ).group(1)

        date = re.search(
            r"Last updated:\s*(\d{4}-\d{2}-\d{2})", text
        ).group(1)

        content = text.split("Last updated:", 1)[1]
        content = content.split("\n", 1)[1].strip()

        articles.append({
            "id": article_id,
            "title": title,
            "date": date,
            "content": content,
            "active": article_id not in SUPERSEDED,
            "superseded_by": SUPERSEDED.get(article_id)
        })

    return articles


def get_active_articles(articles):
    return [
        article for article in articles
        if article["active"]
    ]


if __name__ == "__main__":

    articles = load_articles()
    active = get_active_articles(articles)

    print("Total articles:", len(articles))
    print("Active articles:", len(active))
    print("Superseded articles:", SUPERSEDED)

    if active:
        print("\nSample article:")
        print(active[0])