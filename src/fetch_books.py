import time
import requests
import pandas as pd

# Genres to fetch for a balanced book library
GENRES = [
    "science_fiction",
    "fantasy",
    "self_help",
    "psychology",
    "history",
    "biography",
    "mystery",
    "business",
]

HEADERS = {
    "User-Agent": "MCA-Reading-Tracker/1.0 (student-project@example.org)"
}


def fetch_books_by_genre(genre: str, limit: int = 30) -> list[dict]:
    url = "https://openlibrary.org/search.json"
    params = {
        "subject": genre,
        "fields": "key,title,author_name,number_of_pages_median,ratings_average,first_sentence,subject",
        "limit": limit,
        "sort": "rating",
    }
    resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    docs = resp.json().get("docs", [])

    books = []
    for doc in docs:
        pages = doc.get("number_of_pages_median")
        # Skip books missing page counts or with unrealistic page counts
        if not pages or pages < 80 or pages > 1200:
            continue

        authors = doc.get("author_name", ["Unknown Author"])
        author = authors[0] if authors else "Unknown Author"

        first_sent = doc.get("first_sentence")
        if isinstance(first_sent, list):
            description = " ".join(first_sent)
        elif isinstance(first_sent, str):
            description = first_sent
        else:
            # Fallback to subject tags so TF-IDF always has rich text
            tags = doc.get("subject", [])[:8]
            description = f"A {genre.replace('_', ' ')} book covering: " + ", ".join(tags)

        rating = round(float(doc.get("ratings_average", 3.8)), 2)

        books.append(
            {
                "book_id": doc.get("key", "").replace("/works/", ""),
                "title": doc.get("title", "Untitled").strip(),
                "author": author.strip(),
                "genre": genre.replace("_", " ").title(),
                "page_count": int(pages),
                "avg_rating": rating,
                "description": description.strip(),
            }
        )
    return books


def main():
    all_books = []
    for genre in GENRES:
        print(f"Fetching {genre}...")
        try:
            items = fetch_books_by_genre(genre, limit=35)
            all_books.extend(items)
            time.sleep(0.5)  # Respect Open Library rate limits
        except Exception as e:
            print(f"  Skipped {genre} due to error: {e}")

    df = pd.DataFrame(all_books).drop_duplicates(subset=["book_id"])
    df.to_csv("data/books.csv", index=False)
    print(f"\nDone! Saved {len(df)} unique real books to data/books.csv")


if __name__ == "__main__":
    main()