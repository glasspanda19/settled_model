"""Fit the Settled v1 rating model on the same train split as settled_v1.py."""
import csv
from pathlib import Path

import numpy as np

SEED = 42
PRIOR_COUNT = 5  # fixed smoothing strength for sparse histories
DATA_PATH = Path(__file__).resolve().parent / "movielens_clean.csv"


def load_data(path):
    pairs, ratings = [], []
    genres, genre_index = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            u, m = int(row["UserID"]), int(row["MovieID"])
            pairs.append((u, m))
            ratings.append(float(row["Rating"]))
            genres[m] = genre_index.setdefault(row["Primary_Genre"], len(genre_index))
    u, m = np.asarray(pairs, dtype=np.int64).T
    y = np.array(ratings)
    if len(np.unique(u * (m.max() + 1) + m)) != len(y):
        raise ValueError("Expected one row per user/movie pair")
    if not np.all((1 <= y) & (y <= 5)):
        raise ValueError("Ratings must be between 1 and 5")
    return u, m, y, genres, len(genre_index)


class RatingModel:
    def __init__(self, users, movies, y, genres, genre_count):
        self.genres = genres
        self.genre_count = genre_count
        self.total = y.sum()
        self.n = len(y)
        self.stats = [(np.bincount(k), np.bincount(k, weights=y))
                      for k in self.keys(users, movies)]
        # Every training row's own rating is removed from all three aggregates
        # and from its global smoothing prior before fitting the coefficients.
        design = self.design(users, movies, exclude=y)
        self.beta = np.linalg.lstsq(design, y, rcond=None)[0]

    def keys(self, u, m):
        genre = np.fromiter((self.genres[int(v)] for v in m), dtype=int, count=len(m))
        return u, m, u * self.genre_count + genre

    def design(self, u, m, exclude=None):
        prior = self.total / self.n if exclude is None else (self.total - exclude) / (self.n - 1)
        columns = [np.ones(len(u))]
        for key, (counts, sums) in zip(self.keys(u, m), self.stats):
            valid = (key >= 0) & (key < len(counts))
            count, total = np.zeros(len(u)), np.zeros(len(u))
            count[valid], total[valid] = counts[key[valid]], sums[key[valid]]
            if exclude is not None:
                count -= 1
                total -= exclude
            columns.append((total + PRIOR_COUNT * prior) / (count + PRIOR_COUNT))
        return np.column_stack(columns)


def main():
    users, movies, ratings, genres, genre_count = load_data(DATA_PATH)
    train, _test = np.split(
        np.random.default_rng(SEED).permutation(len(ratings)),
        [int(0.7 * len(ratings))],
    )
    model = RatingModel(users[train], movies[train], ratings[train], genres, genre_count)

    user_counts = model.stats[0][0]
    movie_counts = model.stats[1][0]
    names = ("intercept", "user", "movie", "user-genre")

    print(f"Global prior (total / n): {model.total / model.n:.10f}")
    print("Coefficients (intercept, user, movie, user-genre):")
    for name, coefficient in zip(names, model.beta):
        print(f"  {name}: {coefficient:.10f}")
    print(f"Unique genres: {genre_count}")
    print(f"Users in training stats: {int(np.count_nonzero(user_counts))}")
    print(f"Movies in training stats: {int(np.count_nonzero(movie_counts))}")


if __name__ == "__main__":
    main()
