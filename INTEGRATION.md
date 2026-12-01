# Integrating the Settled v1 model into the app

Instructions for an agent working in `C:\Users\sheil\Documents\settled` that does not have this model repo open. The app is a Flask process (`app.py`) in front of Postgres. Movie and user IDs in `schema.sql` are MovieLens IDs.

## What these two files do, in three sentences.

`rating_model.py` stores the fitted Settled v1 model as ordinary numbers and dictionaries and scores one user-movie pair with `predict_rating`. `recommendation_rules.py` calls that function for every user in a group, averages the scores, drops movies already watched and movies under 4.0, and returns the top matches marked Recommend. Called as functions, neither file reads a database or a CSV; the Flask route passes in IDs.

## Files to copy and where they go

Copy these two files directly into the root of `C:\Users\sheil\Documents\settled`, next to `app.py`:

- `rating_model.py`
- `recommendation_rules.py`

Do not put them in a subfolder. `recommendation_rules.py` uses `from rating_model import predict_rating`, and `Procfile` runs `gunicorn app:app` from the root, so both modules have to be importable from that directory.

Do not copy `movielens_clean.csv` or `fit_model.py`. Do not edit the two model files.

Do not run either file as a script. Their `if __name__ == "__main__"` blocks expect `movielens_clean.csv`, and `rating_model.py` also imports numpy and `settled_v1.py`. The app only needs the functions.

## The two functions

### `predict_rating(user_id, movie_id)`

Scores one MovieLens user against one MovieLens movie.

- Inputs: `user_id` and `movie_id`, both integers.
- Output: one float, clipped to the range 1.0 through 5.0.
- The movie must exist in `rating_model.MOVIE_GENRES`. A missing movie raises `KeyError`. An unknown user does not raise; that user's mean falls back to the model's global prior.

```python
from rating_model import predict_rating

predict_rating(1, 923)  # Citizen Kane, about 4.7958
```

### `recommend_movies(user_ids, candidate_movie_ids, watched_movie_ids=None, min_rating=4.0, top_n=10)`

Ranks a catalog for a group.

- `user_ids`: list of one or more integer user IDs.
- `candidate_movie_ids`: movie IDs to consider.
- `watched_movie_ids`: movie IDs to drop. `None` means drop nothing.
- `min_rating`: keep a movie only when the group's average predicted rating is at least this value. Default `4.0`.
- `top_n`: how many to return after sorting. Default `10`.
- Sort: average predicted rating descending, then `movie_id` ascending.
- Output: a list of dicts, each `{"movie_id", "predicted_rating", "decision"}`. `predicted_rating` is rounded to 4 decimal places. `decision` is always `"Recommend"`. Titles are not included.

```python
from recommendation_rules import recommend_movies

recommend_movies([1], [923, 145], watched_movie_ids=[145])
# [{"movie_id": 923, "predicted_rating": 4.7958, "decision": "Recommend"}]
```

## Where the data comes from

Map the inputs directly onto `schema.sql`. There is no rooms table. A room is the list of user IDs for this request.

- `user_ids`: integer `users.user_id` values from the `user_ids` query parameter. If the parameter is omitted, default to a sample user such as `1`. User `1` is a valid model user and is not one of the ten users inserted in `schema.sql`. The watched query simply returns no rows for that ID. Do not require the ID to exist in `users`.
- `candidate_movie_ids`: `SELECT movie_id FROM movies`, then keep only IDs present in `rating_model.MOVIE_GENRES`. That filter prevents `KeyError`. All ten movies in the sample schema are in `MOVIE_GENRES`.
- `watched_movie_ids`: `SELECT movie_id FROM ratings WHERE user_id = ANY(%s)`, passing the Python list of user IDs. This is the union of movies anyone in the group has a row for. The sample `ratings` table has one row per sample user, so a group drawn from those ten users has watched only those listed movies.

`predict_rating` uses its own internal `MOVIE_GENRES` mapping (one primary genre per movie) and ignores the database's `genres` and `movie_genres` tables. Do not translate `genre_id`. Those IDs are not the model's genre indexes.

`USER_STATS` inside the model is a count and a rating sum, not a list of movies. The watch list has to come from `ratings`.

## Backend

Add `GET /api/recommendations` in `app.py`. Use psycopg2 the same way `/api/sample` does: `database_url()`, a connection, a cursor, and `conn.close()` in `finally`. On a database failure, return `{"error": "Database unavailable"}` with status 500, matching `/api/sample`.

Behavior:

1. Read the optional `user_ids` query parameter. It is a comma-separated list of integers, for example `?user_ids=2747,3002`. If it is omitted, use `[1]`. If it is present but not a list of integers, return 400.
2. Load candidate movie IDs with `SELECT movie_id FROM movies`, and drop any ID that is not in `rating_model.MOVIE_GENRES`.
3. Load watched movie IDs with `SELECT movie_id FROM ratings WHERE user_id = ANY(%s)`.
4. Call `recommend_movies(user_ids, candidate_movie_ids, watched_movie_ids)`. Leave the default `min_rating` and `top_n`.
5. Look up `title` and `year` for the returned movie IDs with `SELECT movie_id, title, year FROM movies WHERE movie_id = ANY(%s)`. Keep the order `recommend_movies` returned.
6. Return JSON:

```json
{
  "user_ids": [1],
  "recommendations": [
    {
      "movie_id": 923,
      "title": "Citizen Kane",
      "year": 1941,
      "predicted_rating": 4.7958,
      "decision": "Recommend"
    }
  ],
  "count": 1
}
```

`count` is the length of `recommendations`. Import `recommend_movies` from `recommendation_rules` and `MOVIE_GENRES` from `rating_model`. Importing `recommendation_rules` loads the model when the process starts.

## Frontend

Nothing yet. Leave `static/app.js` and `templates/index.html` as they are. They only fetch `/api/sample` and render three rows.

When those files are wired later, `GET /api/recommendations` returns:

| Field | Type | Meaning |
| --- | --- | --- |
| `user_ids` | array of integers | The group that was scored, after parsing the query parameter or applying the default. |
| `recommendations` | array | Movies to show, highest score first. Empty when none reach 4.0. |
| `recommendations[].movie_id` | integer | `movies.movie_id`. |
| `recommendations[].title` | string | `movies.title`. |
| `recommendations[].year` | integer | `movies.year`. |
| `recommendations[].predicted_rating` | number | Group average, 4 decimal places, at least 4.0. |
| `recommendations[].decision` | string | Always `"Recommend"`. |
| `count` | integer | `recommendations.length`. |

A database failure is `{"error": "Database unavailable"}` with HTTP 500, which is the same shape `/api/sample` already uses.

## Packaging

`requirements.txt` needs no changes. `predict_rating` and `recommend_movies` use the standard library only. Flask, gunicorn, and psycopg2-binary are already listed. Do not add numpy or pandas.

`Procfile` (`gunicorn app:app`) works with the files at the root. No new process is required. Each gunicorn worker imports the model when it imports `app`.

`.gitignore` does not ignore `*.py`, so git will track `rating_model.py` (about 1.8 MB). That is expected. Do not add it to `.gitignore`.

## Test

Apply `schema.sql` if the tables are not already loaded, set `DATABASE_URL` the same way the app already does, and start the app (`python app.py`, which listens on port 5000 unless `PORT` is set).

```bash
curl "http://127.0.0.1:5000/api/recommendations"
```

With the 10-row sample database in `schema.sql`, this evaluates the unwatched sample movies and returns JSON with 0 or more recommendations that meet the 4.0 threshold, and it does not error. The default user is `1`, who has no rows in the sample `ratings` table, so all ten movies are candidates. Exactly four of them clear 4.0, in this order:

| movie_id | title | year | predicted_rating |
| --- | --- | --- | --- |
| 923 | Citizen Kane | 1941 | 4.7958 |
| 3361 | Bull Durham | 1988 | 4.2072 |
| 893 | Mother Night | 1996 | 4.1947 |
| 2529 | Planet of the Apes | 1968 | 4.0595 |

`count` is `4`, and every `decision` is `"Recommend"`.

A group from the sample users excludes the movies those users have rated:

```bash
curl "http://127.0.0.1:5000/api/recommendations?user_ids=2747,3002"
```

That request still returns JSON and does not error. Movie 3175 is omitted because user 2747 rated it, and movie 145 is omitted because user 3002 rated it. Any other sample user ID set also returns 0 or more recommendations without an error.
