"""Group movie recommendations from the fitted Settled v1 rating model."""

import csv
from pathlib import Path

from rating_model import predict_rating


def recommend_movies(
    user_ids,
    candidate_movie_ids,
    watched_movie_ids=None,
    min_rating=4.0,
    top_n=10,
):
    """Rank unwatched candidates by the group's average predicted rating.

    Each result is a movie the group has not watched whose average is at least
    min_rating. Results are highest average first, then lowest movie_id.
    """
    watched = set() if watched_movie_ids is None else set(watched_movie_ids)
    users = list(user_ids)
    if not users or top_n <= 0:
        return []

    scored = []
    seen = set()
    for movie_id in candidate_movie_ids:
        if movie_id in watched or movie_id in seen:
            continue
        seen.add(movie_id)
        average = sum(predict_rating(user_id, movie_id) for user_id in users) / len(users)
        if average >= min_rating:
            scored.append((average, movie_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "movie_id": movie_id,
            "predicted_rating": round(average, 4),
            "decision": "Recommend",
        }
        for average, movie_id in scored[:top_n]
    ]


def _sample_room(path, group_size=3):
    """First users in the CSV, the movies they have rated, and the full catalog."""
    titles = {}
    candidates = []
    seen_movies = set()
    group = []
    group_members = set()
    watched = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            user_id = int(row["UserID"])
            movie_id = int(row["MovieID"])
            if movie_id not in seen_movies:
                seen_movies.add(movie_id)
                candidates.append(movie_id)
                titles[movie_id] = row["Title"]
            if len(group) < group_size and user_id not in group_members:
                group.append(user_id)
                group_members.add(user_id)
            if user_id in group_members:
                watched.add(movie_id)
    return group, candidates, watched, titles


if __name__ == "__main__":
    data = Path(__file__).resolve().parent / "movielens_clean.csv"
    group, candidates, watched, titles = _sample_room(data)
    unwatched = [movie_id for movie_id in candidates if movie_id not in watched]
    recommendations = recommend_movies(
        group,
        candidates,
        watched,
        top_n=len(unwatched),
    )
    top = recommendations[:10]

    print(f"Sample group: {group}")
    print(f"Watched movies excluded: {len(watched)}")
    print(f"Total candidate movies evaluated (unwatched catalog movies): {len(unwatched)}")
    print(f"How many of those met the 4.0 threshold: {len(recommendations)}")
    print(f"Top {len(top)} recommendations (group average >= 4.0):")
    for rank, rec in enumerate(top, start=1):
        title = titles.get(rec["movie_id"], "")
        print(
            f"{rank}. {title} (movie {rec['movie_id']}): "
            f"{rec['predicted_rating']:.4f} | {rec['decision']}"
        )

    assert top
    assert all(rec["movie_id"] not in watched for rec in top)
    assert all(rec["predicted_rating"] >= 4.0 for rec in top)
    assert all(rec["decision"] == "Recommend" for rec in top)
    ratings = [rec["predicted_rating"] for rec in top]
    assert ratings == sorted(ratings, reverse=True)
    for left, right in zip(top, top[1:]):
        if left["predicted_rating"] == right["predicted_rating"]:
            assert left["movie_id"] < right["movie_id"]
