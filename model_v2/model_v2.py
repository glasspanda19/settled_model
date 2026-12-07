"""Compare the exact V1 rating model with a metadata-enriched V2 model.

Both models share one deterministic 70/30 split (SEED = 42) of the ratings in
``movielens_enriched.csv``. V1 is ordinary least squares on three smoothed
means. V2 keeps the user and movie means and adds all-genre, director, actor,
decade, and tag affinities plus log movie popularity. Every smoothed training
feature is leave-one-out. V2 coefficients are ridge, with lambda chosen on a
validation slice of the training rows only.

Run:
    python model_v2/model_v2.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
PRIOR_COUNT = 5
RECOMMEND_AT = 4.0
GOOD_MATCH_CENTS = 10
BAD_MATCH_CENTS = -50
SHOWN_VOLUME = 100_000
INNER_VAL = 0.10
INTERACTION_KEEP_DELTA = 0.001  # keep the extra term only if val RMSE falls by more than this
V2_FEATURES = (
    "user_mean",
    "movie_mean",
    "user_all_genres",
    "user_director",
    "user_actors",
    "user_decade",
    "user_tags",
    "log_movie_count",
)
# Sum-of-squares penalty. Columns are standardized, so the useful range sits
# near the training size (~7e5), not near 1.
LAMBDAS = np.concatenate([[0.0], np.logspace(0, 8, 17)])


def split_names(raw, limit):
    raw = (raw or "").strip()
    if not raw:
        return []
    names, seen = [], set()
    for part in raw.split("|"):
        name = part.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        names.append(name)
        if len(names) == limit:
            break
    return names


class PairStat:
    """Sums and counts of observed integer keys. Missing keys read as zero."""

    def __init__(self, keys, values):
        keys = np.asarray(keys, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if len(keys) == 0:
            self.uniq = np.array([], dtype=np.int64)
            self.counts = np.array([], dtype=np.float64)
            self.sums = np.array([], dtype=np.float64)
            return
        order = np.argsort(keys, kind="mergesort")
        keys = keys[order]
        values = values[order]
        uniq, start, counts = np.unique(keys, return_index=True, return_counts=True)
        self.uniq = uniq
        self.counts = counts.astype(np.float64)
        self.sums = np.add.reduceat(values, start)

    def take(self, keys):
        keys = np.asarray(keys, dtype=np.int64)
        count = np.zeros(len(keys), dtype=np.float64)
        total = np.zeros(len(keys), dtype=np.float64)
        if len(keys) == 0 or len(self.uniq) == 0:
            return count, total
        idx = np.searchsorted(self.uniq, keys)
        found = idx < len(self.uniq)
        safe = np.where(found, idx, 0)
        found &= self.uniq[safe] == keys
        count[found] = self.counts[safe[found]]
        total[found] = self.sums[safe[found]]
        return count, total


def smooth(count, total, prior):
    return (total + PRIOR_COUNT * prior) / (count + PRIOR_COUNT)


def leave_one_out(count, total, active, y):
    count = count.copy()
    total = total.copy()
    count[active] -= 1
    total[active] -= y[active]
    return count, total


class RatingModel:
    """Exact V1: intercept + smoothed user, movie, and user-primary-genre means."""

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
        self.adjusted_r2 = 1 - (np.sum((y - design @ self.beta) ** 2) / (len(y) - len(self.beta))) / y.var(ddof=1)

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

    def predict(self, u, m):
        return np.clip(self.design(u, m) @ self.beta, 1, 5)


class Data:
    def __init__(self):
        self.users = self.movies = self.y = None
        self.titles = {}
        self.primary = {}
        self.genre_count = 0
        self.director = self.actors = self.genre_mat = None
        self.tags = self.decade = None
        self.n_director = self.n_actor = 0
        self.n_tag = self.n_decade = 0
        self.blank_movies = 0
        self.blank_actor_movies = 0
        self.max_movie = 0


def load_data(path):
    """Load ratings and movie metadata from ``movielens_enriched.csv``."""
    data = Data()
    users, movies, ratings = [], [], []
    genre_index, director_index, actor_index = {}, {}, {}
    tag_index, decade_index = {}, {}
    director, actors, genre_mat, tags, decade = {}, {}, {}, {}, {}
    primary_ids = {}
    blank_director = blank_actor = 0

    def intern(table, name):
        name = name.strip()
        if not name:
            return -1
        return table.setdefault(name, len(table))

    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            user, movie = int(row["UserID"]), int(row["MovieID"])
            users.append(user)
            movies.append(movie)
            ratings.append(float(row["Rating"]))
            data.titles[movie] = row["Title"]
            primary = genre_index.setdefault(row["Primary_Genre"], len(genre_index))
            primary_ids[movie] = primary
            if movie in director:
                continue
            genre_names = split_names(row["Genres"], limit=8)
            if not genre_names:
                genre_names = [row["Primary_Genre"]]
            genre_mat[movie] = [genre_index.setdefault(name, len(genre_index)) for name in genre_names]
            director[movie] = intern(director_index, row["Director"])
            actor_ids = [intern(actor_index, name) for name in split_names(row["Actors"], 5)]
            actors[movie] = actor_ids
            tags[movie] = [intern(tag_index, name) for name in split_names(row["Tags"], 5)]
            year = int(row["Release_Year"])
            decade[movie] = decade_index.setdefault(year // 10 * 10, len(decade_index))
            if director[movie] < 0:
                blank_director += 1
            if not actor_ids:
                blank_actor += 1

    users = np.asarray(users, dtype=np.int64)
    movies = np.asarray(movies, dtype=np.int64)
    y = np.asarray(ratings, dtype=np.float64)
    if len(np.unique(users * (movies.max() + 1) + movies)) != len(y):
        raise ValueError("Expected one row per user/movie pair")
    if not np.all((1 <= y) & (y <= 5)):
        raise ValueError("Ratings must be between 1 and 5")

    max_movie = int(movies.max())
    actor_width = 5
    genre_width = max((len(v) for v in genre_mat.values()), default=1)
    tag_width = 5

    def padded(mapping, width):
        out = np.full((max_movie + 1, width), -1, dtype=np.int64)
        for movie, values in mapping.items():
            out[movie, :len(values)] = values
        return out

    data.users, data.movies, data.y = users, movies, y
    data.primary = primary_ids
    data.genre_count = len(genre_index)
    data.max_movie = max_movie
    data.primary_of = np.full(max_movie + 1, -1, dtype=np.int64)
    for movie, genre in primary_ids.items():
        data.primary_of[movie] = genre
    data.director = np.full(max_movie + 1, -1, dtype=np.int64)
    data.decade = np.full(max_movie + 1, -1, dtype=np.int64)
    for movie, value in director.items():
        data.director[movie] = value
    for movie, value in decade.items():
        data.decade[movie] = value
    data.actors = padded(actors, actor_width)
    data.genre_mat = padded(genre_mat, genre_width)
    data.tags = padded(tags, tag_width)
    data.n_director = max(len(director_index), 1)
    data.n_actor = max(len(actor_index), 1)
    data.n_tag = max(len(tag_index), 1)
    data.n_decade = max(len(decade_index), 1)
    data.blank_movies = blank_director
    data.blank_actor_movies = blank_actor
    return data


def pair_stat(user, item, y, width):
    if item.ndim == 1:
        active = item >= 0
        keys = user[active] * np.int64(width) + item[active]
        values = y[active]
    else:
        slots = item.shape[1]
        flat = item.reshape(-1)
        active = flat >= 0
        keys = np.repeat(user, slots)[active] * np.int64(width) + flat[active]
        values = np.repeat(y, slots)[active]
    return PairStat(keys, values)


def direct_smooth(stat, keys, prior, y):
    count, total = stat.take(keys)
    if y is not None:
        count, total = leave_one_out(count, total, np.ones(len(keys), dtype=bool), y)
    return smooth(count, total, prior)


def keyed_smooth(stat, user, item, width, prior, y):
    """Smoothed mean of one id per row. Missing ids (negative) stay at the prior."""
    active = item >= 0
    keys = np.where(active, user * np.int64(width) + item, 0)
    count, total = stat.take(keys)
    count[~active] = 0
    total[~active] = 0
    if y is not None:
        count, total = leave_one_out(count, total, active, y)
    return smooth(count, total, prior)


def multi_smooth(stat, user, item, width, prior, y):
    """Mean of per-id smoothed means. A row with no ids gets the prior."""
    n, slots = item.shape
    flat = item.reshape(-1)
    active = flat >= 0
    keys = np.where(active, np.repeat(user, slots) * np.int64(width) + flat, 0)
    count, total = stat.take(keys)
    count[~active] = 0
    total[~active] = 0
    if y is not None:
        repeated = np.repeat(y, slots)
        count, total = leave_one_out(count, total, active, repeated)
    prior_flat = prior if np.ndim(prior) == 0 else np.repeat(prior, slots)
    values = smooth(count, total, prior_flat).reshape(n, slots)
    active = active.reshape(n, slots)
    present = active.sum(axis=1)
    averaged = np.zeros(n, dtype=np.float64)
    has = present > 0
    averaged[has] = np.where(active, values, 0.0).sum(axis=1)[has] / present[has]
    if np.ndim(prior) == 0:
        averaged[~has] = prior
    else:
        averaged[~has] = prior[~has]
    return averaged


class FeatureState:
    """Train-only aggregates and the V2 design matrix they imply."""

    def __init__(self, data, idx):
        self.data = data
        user, movie, y = data.users[idx], data.movies[idx], data.y[idx]
        self.total = float(y.sum())
        self.n = len(y)
        self.user = PairStat(user, y)
        self.movie = PairStat(movie, y)
        self.movie_counts = np.bincount(movie, minlength=data.max_movie + 1).astype(np.float64)
        self.user_director = pair_stat(user, data.director[movie], y, data.n_director)
        self.user_actor = pair_stat(user, data.actors[movie], y, data.n_actor)
        self.user_all_genres = pair_stat(user, data.genre_mat[movie], y, data.genre_count)
        self.user_decade = pair_stat(user, data.decade[movie], y, data.n_decade)
        self.user_tag = pair_stat(user, data.tags[movie], y, data.n_tag)

    def prior(self, y):
        if y is None:
            return self.total / self.n
        return (self.total - y) / (self.n - 1)

    def matrix(self, idx, loo, interaction=False):
        data = self.data
        user, movie = data.users[idx], data.movies[idx]
        y = data.y[idx] if loo else None
        prior = self.prior(y)
        user_mean = direct_smooth(self.user, user, prior, y)
        movie_mean = direct_smooth(self.movie, movie, prior, y)
        counts = self.movie_counts[movie]
        if y is not None:
            counts = counts - 1
        columns = [
            np.ones(len(idx)),
            user_mean,
            movie_mean,
            multi_smooth(self.user_all_genres, user, data.genre_mat[movie], data.genre_count, prior, y),
            keyed_smooth(self.user_director, user, data.director[movie], data.n_director, prior, y),
            multi_smooth(self.user_actor, user, data.actors[movie], data.n_actor, prior, y),
            keyed_smooth(self.user_decade, user, data.decade[movie], data.n_decade, prior, y),
            multi_smooth(self.user_tag, user, data.tags[movie], data.n_tag, prior, y),
            np.log1p(np.clip(counts, 0, None)),
        ]
        if interaction:
            columns.append((user_mean - prior) * (movie_mean - prior))
        return np.column_stack(columns)


def fit_scaler(design):
    mu = design[:, 1:].mean(axis=0)
    sig = design[:, 1:].std(axis=0)
    sig = np.where(sig < 1e-12, 1.0, sig)
    return mu, sig


def apply_scaler(design, mu, sig):
    scaled = np.empty_like(design)
    scaled[:, 0] = 1.0
    scaled[:, 1:] = (design[:, 1:] - mu) / sig
    return scaled


def ridge_fit(design, y, lam):
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0  # keep the intercept at the rating level
    gram = design.T @ design + lam * penalty
    try:
        return np.linalg.solve(gram, design.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, design.T @ y, rcond=None)[0]


def original_scale(beta, mu, sig):
    raw = np.empty_like(beta)
    raw[1:] = beta[1:] / sig
    raw[0] = beta[0] - np.dot(beta[1:], mu / sig)
    return raw


class V2Model:
    def __init__(self, data, train, lam, interaction=False):
        self.lam = lam
        self.interaction = interaction
        self.names = V2_FEATURES + (("user_movie_interaction",) if interaction else ())
        self.state = FeatureState(data, train)
        design = self.state.matrix(train, loo=True, interaction=interaction)
        if design.shape[1] != len(self.names) + 1:
            raise ValueError(f"Expected {len(self.names) + 1} columns, got {design.shape[1]}")
        self.mu, self.sig = fit_scaler(design)
        scaled = apply_scaler(design, self.mu, self.sig)
        y = data.y[train]
        self.beta = ridge_fit(scaled, y, lam)
        self.raw_beta = original_scale(self.beta, self.mu, self.sig)
        fitted = scaled @ self.beta
        self.adjusted_r2 = 1 - (np.sum((y - fitted) ** 2) / (len(y) - len(self.beta))) / y.var(ddof=1)

    def design(self, idx, loo=False):
        return apply_scaler(self.state.matrix(idx, loo, interaction=self.interaction), self.mu, self.sig)

    def predict(self, idx):
        return np.clip(self.design(idx) @ self.beta, 1, 5)


def score_pairs(model, user, movie):
    """Score user/movie ids that are not training-row indexes (the catalog example)."""
    data = model.state.data
    user = np.asarray(user, dtype=np.int64)
    movie = np.asarray(movie, dtype=np.int64)
    state = model.state
    prior = state.prior(None)
    user_mean = direct_smooth(state.user, user, prior, None)
    movie_mean = direct_smooth(state.movie, movie, prior, None)
    columns = [
        np.ones(len(user)),
        user_mean,
        movie_mean,
        multi_smooth(state.user_all_genres, user, data.genre_mat[movie], data.genre_count, prior, None),
        keyed_smooth(state.user_director, user, data.director[movie], data.n_director, prior, None),
        multi_smooth(state.user_actor, user, data.actors[movie], data.n_actor, prior, None),
        keyed_smooth(state.user_decade, user, data.decade[movie], data.n_decade, prior, None),
        multi_smooth(state.user_tag, user, data.tags[movie], data.n_tag, prior, None),
        np.log1p(state.movie_counts[movie]),
    ]
    if model.interaction:
        columns.append((user_mean - prior) * (movie_mean - prior))
    raw = np.column_stack(columns)
    design = apply_scaler(raw, model.mu, model.sig)
    return np.clip(design @ model.beta, 1, 5), raw[0, 1:]


def tune_lambda(state, fit, val, y_fit, y_val, interaction, label):
    design_fit = state.matrix(fit, loo=True, interaction=interaction)
    mu, sig = fit_scaler(design_fit)
    x_fit = apply_scaler(design_fit, mu, sig)
    x_val = apply_scaler(state.matrix(val, loo=False, interaction=interaction), mu, sig)
    best_lam, best_rmse = None, np.inf
    print(f"  {label}:")
    for lam in LAMBDAS:
        beta = ridge_fit(x_fit, y_fit, float(lam))
        rmse = float(np.sqrt(np.mean((y_val - x_val @ beta) ** 2)))
        if rmse < best_rmse - 1e-12 or (abs(rmse - best_rmse) <= 1e-12 and (best_lam is None or lam < best_lam)):
            best_lam, best_rmse = float(lam), rmse
        print(f"    lambda {lam:10.4g}  validation RMSE {rmse:.6f}")
    print(f"  Best {label}: lambda {best_lam:g} (validation RMSE {best_rmse:.6f}).")
    return best_lam, best_rmse


def select_lambda(data, train):
    """Pick lambda on a 10% slice of train. The test split is not read."""
    perm = np.random.default_rng(SEED).permutation(len(train))
    n_val = int(INNER_VAL * len(train))
    val, fit = train[perm[:n_val]], train[perm[n_val:]]
    print(f"Tuning lambda on {len(fit):,} fit / {len(val):,} validation rows inside train.", flush=True)
    state = FeatureState(data, fit)
    print("Built validation aggregates. Scoring the 8-feature grid, then the interaction ablation...", flush=True)
    y_fit, y_val = data.y[fit], data.y[val]
    lam8, rmse8 = tune_lambda(state, fit, val, y_fit, y_val, False, "8 core features")
    lam9, rmse9 = tune_lambda(state, fit, val, y_fit, y_val, True, "8 features + user-movie interaction")
    keep = rmse8 - rmse9 > INTERACTION_KEEP_DELTA
    print(f"Interaction ablation: val RMSE {rmse8:.6f} without vs {rmse9:.6f} with "
          f"(delta {rmse9 - rmse8:+.6f}). Keep interaction: {keep}.")
    if keep:
        return lam9, True
    return lam8, False


def plot_ratings(actual, predicted, path, model_name):
    fig, ax = plt.subplots(figsize=(8, 7))
    rng = np.random.default_rng(271)
    ax.scatter(actual + rng.uniform(-.08, .08, len(actual)), predicted,
               s=1, alpha=.035, color="#146bab", linewidths=0)
    ax.plot([1, 5], [1, 5], "k--", lw=1.3, label="Perfect prediction (y = x)")
    ax.legend(loc="upper left")
    ax.set(xlim=(.8, 5.2), ylim=(.9, 5.1), xticks=range(1, 6), yticks=range(1, 6),
           xlabel="Actual rating (stars)", ylabel="Predicted rating (stars)")
    ax.set_title(f"Actual vs. predicted movie ratings ({model_name})\n{len(actual):,} held-out ratings")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparison(actual, v1, v2, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharex=True, sharey=True)
    rng = np.random.default_rng(271)
    jitter = rng.uniform(-.08, .08, len(actual))
    for ax, predicted, name in zip(axes, (v1, v2), ("V1", "V2")):
        ax.scatter(actual + jitter, predicted, s=1, alpha=.035, color="#146bab", linewidths=0)
        ax.plot([1, 5], [1, 5], "k--", lw=1.3, label="Perfect prediction (y = x)")
        ax.legend(loc="upper left")
        ax.set(xlim=(.8, 5.2), ylim=(.9, 5.1), xticks=range(1, 6), yticks=range(1, 6),
               xlabel="Actual rating (stars)", ylabel="Predicted rating (stars)")
        ax.set_title(f"{name}\n{len(actual):,} held-out ratings")
    fig.suptitle("Actual vs. predicted movie ratings", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def regression_scores(actual, predicted):
    mse = np.mean((actual - predicted) ** 2)
    return 1 - mse / actual.var(), float(np.sqrt(mse))


def summarize(actual):
    shown = len(actual)
    good = int(np.count_nonzero(actual >= 4))
    bad = int(np.count_nonzero(actual <= 2))
    net_cents = GOOD_MATCH_CENTS * good + BAD_MATCH_CENTS * bad
    projected = net_cents * SHOWN_VOLUME / (100 * shown) if shown else 0.0
    return shown, good, bad, projected


def money(value):
    sign = "-" if value < 0 else "+"
    return f"{sign}${abs(value):,.2f}"


def decide(score):
    return "Recommend" if score >= RECOMMEND_AT else "Skip"


def format_equation(beta, names):
    parts = [f"{beta[0]:+.4f}"]
    for name, coef in zip(names, beta[1:]):
        parts.append(f"{coef:+.4f}*{name}")
    return "yhat = clip(" + " ".join(parts) + ", 1, 5)"


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Fit V1 and V2 on one MovieLens split.")
    parser.add_argument("--data", type=Path, default=here / "movielens_enriched.csv")
    args = parser.parse_args()

    print("Loading ratings from the enriched file...", flush=True)
    data = load_data(args.data)
    perm = np.random.default_rng(SEED).permutation(len(data.y))
    train, test = np.split(perm, [int(0.7 * len(data.y))])
    print(f"Ratings: {len(data.y):,} from {args.data.name}; "
          f"movies: {len(data.titles):,}; users: {len(np.unique(data.users)):,}")
    print(f"Movies with blank director: {data.blank_movies:,}; "
          f"blank top-billed cast: {data.blank_actor_movies:,}")
    print(f"Split: SEED {SEED}, 70/30 on enriched rows, train {len(train):,}, test {len(test):,}")

    print("Fitting V1 (3 smoothed means, OLS)...", flush=True)
    v1 = RatingModel(data.users[train], data.movies[train], data.y[train], data.primary, data.genre_count)
    print("Fitting V2 (8 core metadata features, ridge)...", flush=True)
    lam, interaction = select_lambda(data, train)
    print("Refitting V2 on the full training split...", flush=True)
    v2 = V2Model(data, train, lam, interaction=interaction)

    user = 788
    rated = set(data.movies[data.users == user])
    movie = min(set(data.movies[train]) - rated)
    v1_inputs = v1.design(np.array([user]), np.array([movie]))[0, 1:]
    v1_score = v1.predict(np.array([user]), np.array([movie])).item()
    v2_score, v2_inputs = score_pairs(v2, np.array([user]), np.array([movie]))
    v2_score = float(v2_score[0])
    print(f"\nExample: User {user}, {data.titles[movie]} (movie ID {movie})")
    print("V1 inputs (user mean, movie mean, user-genre mean):",
          *(f"{value:.4f}" for value in v1_inputs))
    print(f"V1 prediction: {v1_score:.4f} stars | Threshold: {RECOMMEND_AT:.1f} | Decision: {decide(v1_score)}")
    print("V2 inputs:", ", ".join(f"{name}={value:.4f}" for name, value in zip(v2.names, v2_inputs)))
    print(f"V2 prediction: {v2_score:.4f} stars | Threshold: {RECOMMEND_AT:.1f} | Decision: {decide(v2_score)}")

    actual = data.y[test]
    pred_v1 = v1.predict(data.users[test], data.movies[test])
    pred_v2 = v2.predict(test)
    baseline = data.y[train].mean()
    base_r2, base_rmse = regression_scores(actual, np.full(len(actual), baseline))
    v1_r2, v1_rmse = regression_scores(actual, pred_v1)
    v2_r2, v2_rmse = regression_scores(actual, pred_v2)
    print(f"\nCoefficients V1 (intercept, user, movie, user-genre): {v1.beta}")
    print("V1 equation:")
    print(format_equation(v1.beta, ("user_mean", "movie_mean", "user_primary_genre")))
    print(f"V1 training adjusted R2: {v1.adjusted_r2:.6f}")
    print(f"V2 lambda: {lam:g}; interaction term: {'on' if v2.interaction else 'off'}")
    print("V2 coefficients on the original feature scale (intercept, then features):")
    print(f"  intercept {v2.raw_beta[0]: .6f}")
    for name, coef in zip(v2.names, v2.raw_beta[1:]):
        print(f"  {name:<28} {coef: .6f}")
    print("V2 equation:")
    print(format_equation(v2.raw_beta, v2.names))
    print(f"V2 training adjusted R2: {v2.adjusted_r2:.6f}; baseline mean: {baseline:.6f}")
    print("\nModel fit on the same held-out test set")
    print(f"{'Model':<16}{'Train adj. R2':>16}{'Test R2':>16}{'Test RMSE':>16}")
    print(f"{'Baseline':<16}{'—':>16}{base_r2:>16.9f}{base_rmse:>16.9f}")
    print(f"{'V1':<16}{v1.adjusted_r2:>16.6f}{v1_r2:>16.9f}{v1_rmse:>16.9f}")
    print(f"{'V2':<16}{v2.adjusted_r2:>16.6f}{v2_r2:>16.9f}{v2_rmse:>16.9f}")
    print(f"V2 vs V1: delta test R2 {v2_r2 - v1_r2:+.9f}; delta test RMSE {v2_rmse - v1_rmse:+.9f}")

    shown_v1 = pred_v1 >= RECOMMEND_AT
    shown_v2 = pred_v2 >= RECOMMEND_AT
    n, g0, b0, profit0 = summarize(actual)
    k1, g1, b1, profit1 = summarize(actual[shown_v1])
    k2, g2, b2, profit2 = summarize(actual[shown_v2])
    share0, share1, share2 = 1.0, k1 / n, k2 / n
    good0, good1, good2 = g0 / n, g1 / k1, g2 / k2
    bad0, bad1, bad2 = b0 / n, b1 / k1, b2 / k2
    print("\nAssumptions: +10 cents per 4-5 star match, -50 cents per 1-2 star match,")
    print("zero for 3 stars. Each policy delivers 100,000 shown recommendations.")
    print("The projection assumes the test-set mix of ratings continues.")
    print(f"{'Metric':<33}{'Unfiltered baseline':>21}{'V1':>17}{'V2':>17}{'V2 vs V1':>17}")
    rows = [
        ("Share of test pairs shown", share0, share1, share2, share2 - share1, "pct"),
        ("Good among shown (4-5 stars)", good0, good1, good2, good2 - good1, "pct"),
        ("Bad among shown (1-2 stars)", bad0, bad1, bad2, bad2 - bad1, "pct"),
    ]
    for name, base, left, right, delta, kind in rows:
        change = f"{100 * delta:+.1f} pp" if kind == "pct" else money(delta)
        print(f"{name:<33}{base:>21.1%}{left:>17.1%}{right:>17.1%}{change:>17}")
    print(f"{'Net per 100,000 shown':<33}{money(profit0):>21}{money(profit1):>17}{money(profit2):>17}{money(profit2 - profit1):>17}")
    print(f"Baseline: {n:,} shown, {g0:,} good, {b0:,} bad.")
    print(f"V1: {k1:,} shown, {g1:,} good, {b1:,} bad.")
    print(f"V2: {k2:,} shown, {g2:,} good, {b2:,} bad.")

    out = Path(__file__).resolve().parent
    plot_ratings(actual, pred_v1, out / "rating_scatter_v1_test.png", "V1")
    plot_ratings(actual, pred_v2, out / "rating_scatter_v2_test.png", "V2")
    plot_comparison(actual, pred_v1, pred_v2, out / "rating_scatter_v1_v2_test.png")
    print(f"\nWrote {out / 'rating_scatter_v1_test.png'}")
    print(f"Wrote {out / 'rating_scatter_v2_test.png'}")
    print(f"Wrote {out / 'rating_scatter_v1_v2_test.png'}")


if __name__ == "__main__":
    main()
