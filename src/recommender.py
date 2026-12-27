import sqlite3
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = "data/reading_tracker.db"


class BookRecommender:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.books_df = self._load_books()
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=3000,
            ngram_range=(1, 2),
        )
        # Build a rich text profile for each book
        corpus = (
            self.books_df["genre"].fillna("")
            + " "
            + self.books_df["genre"].fillna("")  # slightly boost genre weight
            + " "
            + self.books_df["author"].fillna("")
            + " "
            + self.books_df["description"].fillna("")
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.id_to_idx = {
            bid: idx for idx, bid in enumerate(self.books_df["book_id"].tolist())
        }

    def _load_books(self) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql("SELECT * FROM books", conn)
        conn.close()
        return df.reset_index(drop=True)

    def recommend(
        self,
        finished_book_ids: list[str],
        exclude_book_ids: list[str] | None = None,
        top_n: int = 5,
    ) -> pd.DataFrame:
        """
        Recommends top_n unread books similar to the user's finished books.
        Ignores abandoned (DNF) books when building the taste profile.
        """
        exclude_set = set(exclude_book_ids or []) | set(finished_book_ids)

        valid_indices = [
            self.id_to_idx[bid]
            for bid in finished_book_ids
            if bid in self.id_to_idx
        ]

        # Cold-start fallback: return top-rated books if user has no finished books yet
        if not valid_indices:
            candidates = self.books_df[~self.books_df["book_id"].isin(exclude_set)]
            recs = candidates.sort_values(by="avg_rating", ascending=False).head(top_n).copy()
            recs["match_score"] = recs["avg_rating"].apply(lambda r: round(min(r / 5.0, 0.99), 2))
            recs["reason"] = "Top-rated starter pick (no finished books yet)"
            return recs[["book_id", "title", "author", "genre", "page_count", "avg_rating", "match_score", "reason"]]

        # Average the TF-IDF vectors of all finished books into one user taste vector
        user_profile = np.asarray(self.tfidf_matrix[valid_indices].mean(axis=0))
        scores = cosine_similarity(user_profile, self.tfidf_matrix).flatten()

        recs_df = self.books_df.copy()
        recs_df["similarity"] = scores
        recs_df = recs_df[~recs_df["book_id"].isin(exclude_set)]
        recs_df = recs_df.sort_values(by=["similarity", "avg_rating"], ascending=False).head(top_n)

        finished_genres = set(
            self.books_df[self.books_df["book_id"].isin(finished_book_ids)]["genre"].tolist()
        )
        recs_df["match_score"] = recs_df["similarity"].apply(lambda s: round(float(s), 3))
        recs_df["reason"] = recs_df["genre"].apply(
            lambda g: f"Matches your finished {g} reads"
            if g in finished_genres
            else "Similar themes & description profile"
        )
        return recs_df[["book_id", "title", "author", "genre", "page_count", "avg_rating", "match_score", "reason"]]


def test_recommender():
    rec = BookRecommender()
    sample_finished = rec.books_df["book_id"].head(2).tolist()
    sample_titles = rec.books_df["title"].head(2).tolist()

    print("Sample finished books:", sample_titles)
    print("\nTop 5 Recommendations:")
    results = rec.recommend(finished_book_ids=sample_finished, top_n=5)
    print(results[["title", "author", "genre", "match_score", "reason"]].to_string(index=False))


if __name__ == "__main__":
    test_recommender()