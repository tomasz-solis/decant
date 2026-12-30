"""Tune the expected score on public ratings. Writes web/app/crowd.json and prints the settings.

Never reads the owner's cellar. Needs the X-Wines file All-XWines_Full_100K_wines_21M_ratings.zip
(CC0, 301 MB) from https://github.com/rogerioxavier/X-Wines. Takes about two minutes and 1 GB of memory.

    python scripts/tune_expected_score.py path/to/the.zip
"""

import ast
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = Path(__file__).parents[1] / "web" / "app" / "crowd.json"
SOURCE = (
    "X-Wines 1.0 (CC0), de Azambuja, Morais and Filipe 2023, doi.org/10.3390/bdcc7010020. "
    "Made by scripts/tune_expected_score.py. "
    "Points above or below a drinker's own average, on a 10-point scale."
)
AGE_EDGES = [1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 25]
AGES = len(AGE_EDGES) + 1
STYLES = ["none", "crianza", "reserva", "gran", "young"]
STYLE_WORDS = [
    (1, r"\b(?:crianza|roble)\b"),
    (2, r"\b(?:reserva|riserva|reserve|réserve)\b"),
    (3, r"\bgran(?:de)? (?:reserva|selezione)\b"),
    (4, r"\b(?:joven|novello|nouveau|primeur)\b"),
]
TUNE, EXAM = 1, 2
RATINGS, SKIP = 60, 10
MIN_RATINGS = 300
CROWD = 1.2
SHARED = [
    "you",
    "region",
    "country",
    "producer",
    "grape",
    "style",
    "age",
    "ageAndColor",
]


def read(path):
    """The wines and the ratings, with scores doubled to a 10-point scale."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("XWines_Full_100K_wines.csv") as file:
            wines = pd.read_csv(file)
        place = np.zeros(wines.WineID.max() + 1, "int32")
        place[wines.WineID] = np.arange(len(wines))
        chunks = {name: [] for name in ("user", "wine", "vintage", "score", "day")}
        columns = {
            "UserID": "int32",
            "WineID": "int32",
            "Vintage": "string",
            "Rating": "float32",
            "Date": "string",
        }
        with archive.open("XWines_Full_21M_ratings.csv") as file:
            for part in pd.read_csv(
                file, usecols=list(columns), dtype=columns, chunksize=1_000_000
            ):
                vintage = pd.to_numeric(part.Vintage, errors="coerce").fillna(0)
                day = np.array(
                    part.Date.str.slice(0, 10).to_list(), dtype="datetime64[D]"
                )
                chunks["user"].append(part.UserID.to_numpy())
                chunks["wine"].append(place[part.WineID])
                chunks["vintage"].append(vintage.astype("int16").to_numpy())
                chunks["score"].append(
                    (part.Rating * 2).round().astype("int8").to_numpy()
                )
                chunks["day"].append(day.astype("int32"))
    return wines, {name: np.concatenate(chunks.pop(name)) for name in list(chunks)}


def describe(wines):
    """Numbers for the facts about each wine, and the names behind them."""
    names = wines.WineName.fillna("").str.lower()
    style = np.zeros(len(wines), int)
    for number, words in STYLE_WORDS:
        style[names.str.contains(words)] = number
    grapes = [
        ast.literal_eval(text) if isinstance(text, str) else [] for text in wines.Grapes
    ]
    grape_names = sorted({grape for blend in grapes for grape in blend})
    number_of = {grape: i for i, grape in enumerate(grape_names)}
    blend = np.full((len(wines), 4), -1)
    for i, one in enumerate(grapes):
        for j, grape in enumerate(sorted(set(one))[:4]):
            blend[i, j] = number_of[grape]
    region, region_names = pd.factorize(
        wines.RegionName.fillna("?") + "|" + wines.Country.fillna("?")
    )
    country, country_names = pd.factorize(wines.Country.fillna("?"))
    color, color_names = pd.factorize(wines.Type.fillna("?"))
    facts = {
        "style": style, "blend": blend, "region": region, "country": country, "color": color,
        "main": np.array([number_of[one[0]] if one else 0 for one in grapes]),
        "producer": pd.factorize(wines.WineryName.fillna("?"))[0],
    }  # fmt: skip
    return facts, {
        "region": region_names,
        "country": country_names,
        "color": color_names,
        "main": grape_names,
    }


def patterns(facts, ratings, age_group, role):
    """What age, style, place and grape add to a drinker's own average, for drinkers outside both tests."""
    user, score = ratings["user"], ratings["score"]
    count = np.bincount(user)
    average = np.bincount(user, score) / np.maximum(count, 1)
    rows = np.flatnonzero((role[user] == 0) & (count[user] >= 20))
    left = (score[rows] - average[user[rows]]).astype("float32")
    wine = ratings["wine"][rows]
    groups = {
        "age": (facts["color"][wine] * (AGES + 1) + age_group[rows], 50),
        "style": (facts["style"][wine], 50),
    }
    groups |= {name: (facts[name][wine], 200) for name in ("region", "country", "main")}
    effect = {
        name: np.zeros(group.max() + 1, "float32")
        for name, (group, _) in groups.items()
    }
    for _ in range(6):
        for name, (group, caution) in groups.items():
            size = np.bincount(group, minlength=len(effect[name]))
            total = np.bincount(group, left, len(effect[name])) + effect[name] * size
            new = (total / (size + caution)).astype("float32")
            left += effect[name][group] - new[group]
            effect[name] = new
    seen = {
        name: np.bincount(groups[name][0], minlength=len(effect[name]))
        for name in ("region", "main")
    }
    return effect, seen


def alike(d):
    """For each drinker, what every pair of wines has in common."""

    def equal(values):
        return (values[:, :, None] == values[:, None, :]).astype("float32")

    age = np.log1p(d["age"])
    known = ~np.isnan(age)
    age = np.nan_to_num(age)
    near = np.exp(-(((age[:, :, None] - age[:, None, :]) / 0.5) ** 2) / 2) * (
        known[:, :, None] & known[:, None, :]
    )
    blend = d["blend"]
    size = (blend >= 0).sum(2).clip(1)
    both = (blend[:, :, None, :, None] == blend[:, None, :, None, :]) & (
        blend[:, :, None, :, None] >= 0
    )
    grape = both.sum((3, 4)) / np.sqrt(size[:, :, None] * size[:, None, :])
    color = equal(d["color"])
    parts = [
        np.ones_like(color),
        *(equal(d[k]) for k in ("region", "country", "producer")),
    ]
    parts += [grape, equal(d["style"]), near, near * color]
    return [part.astype("float32") for part in parts]


def ahead(parts, weights, gap):
    """Each score guessed from the ones before it. One Cholesky factor gives them all."""
    total = sum(
        np.float64(weight) * part for weight, part in zip(weights, parts, strict=True)
    ) + np.eye(RATINGS)
    factor = np.linalg.cholesky(total)
    surprise = np.linalg.solve(factor, gap[..., None])[..., 0]
    return gap - surprise * np.diagonal(factor, axis1=1, axis2=2)


def report(score, guess):
    """Print how far off the guesses are, and how often the higher guess had the higher score."""
    average = (np.cumsum(score, 1) / np.arange(1, RATINGS + 1))[:, SKIP - 1 : -1]
    score, guess = score[:, SKIP:], guess[:, SKIP:]
    order = np.sign(score[:, :, None] - score[:, None, :])
    agree = order * np.sign(guess[:, :, None] - guess[:, None, :])
    ranking = ((agree.sum((1, 2)) / np.abs(order).sum((1, 2)).clip(1) + 1) / 2).mean()
    print(
        f"{len(score)} exam drinkers: off by {np.abs(score - guess).mean():.3f}, "
        f"own average off by {np.abs(score - average).mean():.3f}, ranking {ranking:.3f}"
    )


def main(path):
    """Learn the patterns, tune the settings, check them on other drinkers and write the file."""
    wines, ratings = read(path)
    facts, names = describe(wines)
    ratings["user"] -= ratings["user"].min()
    user = ratings["user"]
    count = np.bincount(user)
    chosen = np.random.default_rng(7).permutation(
        np.flatnonzero((count >= RATINGS) & (count <= 600))
    )[:3600]
    role = np.zeros(len(count), "int8")
    role[chosen[:1200]] = TUNE
    role[chosen[1200:]] = EXAM
    # The harvest is in autumn, about 0.7 of a year in.
    age = (1970 + ratings["day"] / 365.25).astype("float32") - ratings["vintage"] - 0.7
    age[(ratings["vintage"] == 0) | (age > 80)] = np.nan
    age = np.clip(age, 0, 60)
    age_group = np.where(np.isnan(age), AGES, np.digitize(age, AGE_EDGES)).astype(
        "int8"
    )
    effect, seen = patterns(facts, ratings, age_group, role)

    rows = np.flatnonzero(role[user] > 0)
    rows = rows[np.lexsort((np.arange(len(rows)), ratings["day"][rows], user[rows]))]
    rows = rows[
        pd.Series(user[rows]).groupby(user[rows]).cumcount().to_numpy() < RATINGS
    ].reshape(-1, RATINGS)
    rows = rows[ratings["score"][rows].std(1) > 0.5]

    def group(which, limit):
        mine = rows[role[user[rows[:, 0]]] == which][:limit]
        wine = ratings["wine"][mine]
        d = {name: values[wine] for name, values in facts.items()} | {"age": age[mine]}
        usual = (
            effect["age"][d["color"] * (AGES + 1) + age_group[mine]]
            + effect["style"][d["style"]]
        )
        usual = (
            usual
            + effect["region"][d["region"]]
            + effect["country"][d["country"]]
            + effect["main"][d["main"]]
        )
        return d, usual.astype(float), ratings["score"][mine].astype(float)

    d, usual, score = group(TUNE, 350)
    start = score.mean() - usual.mean()
    parts, gap, spread = alike(d), score - start - CROWD * usual, score.var(1)

    def loss(logs):
        miss = (gap - ahead(parts, np.exp(logs), gap))[:, SKIP:]
        return ((miss**2).mean(1) / spread).mean()

    options = {"maxiter": 2, "xtol": 0.15, "ftol": 1e-4}
    first = np.full(len(SHARED), -2.5)
    best = minimize(
        loss, first, method="Powell", bounds=[(-8, 2)] * len(first), options=options
    )
    weights = np.exp(best.x)
    print(
        "START",
        round(start, 2),
        "SHARED",
        dict(zip(SHARED, weights.round(3).tolist(), strict=True)),
    )

    d, usual, score = group(EXAM, 1200)
    guesses = []
    for i in range(0, len(score), 300):
        part = {name: values[i : i + 300] for name, values in d.items()}
        base = start + CROWD * usual[i : i + 300]
        guesses.append(
            np.clip(
                ahead(alike(part), weights, score[i : i + 300] - base) + base, 1, 10
            )
        )
    report(score, np.concatenate(guesses))
    write(effect, seen, names)


def write(effect, seen, names):
    """Save the patterns with two decimals. Places and grapes with few ratings are left out."""

    def short(value):
        return round(float(value), 2) + 0.0

    country = {
        str(name): short(value)
        for name, value in zip(names["country"], effect["country"], strict=True)
    }
    exact = dict(zip(names["country"], effect["country"], strict=True))
    regions, grapes = [], []
    for i in np.argsort(-seen["region"], kind="stable"):
        if seen["region"][i] >= MIN_RATINGS:
            name, _, land = names["region"][i].rpartition("|")
            regions.append([name, land, short(effect["region"][i] + exact[land])])
    for i in np.argsort(-seen["main"], kind="stable"):
        if seen["main"][i] >= MIN_RATINGS:
            grapes.append([names["main"][i], short(effect["main"][i])])
    ages = effect["age"].reshape(-1, AGES + 1)
    colors = {
        name: [short(x) for x in ages[list(names["color"]).index(name)][:AGES]]
        for name in ("Red", "White", "Rosé")
    }
    styles = {
        name: short(value - effect["style"][0])
        for name, value in zip(STYLES, effect["style"], strict=True)
    }
    fields = {
        "source": SOURCE,
        "ages": colors,
        "styles": styles,
        "countries": dict(sorted(country.items())),
    }
    lines = [
        f'  "{name}": {json.dumps(value, ensure_ascii=False)}'
        for name, value in fields.items()
    ]
    for name, table in (("grapes", grapes), ("regions", regions)):
        body = ",\n".join("    " + json.dumps(row, ensure_ascii=False) for row in table)
        lines.append(f'  "{name}": [\n{body}\n  ]')
    OUT.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
