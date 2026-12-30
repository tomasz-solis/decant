# Algorithm: centred cosine and an alignment-led verdict

The app stopped showing this score in December 2026, because it did no better than chance on real ratings. See [NEXT_STEPS.md](NEXT_STEPS.md). The rest of this page describes the engine as it still exists in the code, including screens that are gone.

Two changes to how the palate match score is computed and shown, both made after the original plain-cosine v1.

## What changed

The score used to be plain cosine similarity between a wine's feature vector and the mean of liked wines, mapped from `[-1, 1]` to `[0, 100]` with `(x + 1) / 2 * 100`.

That mapping is correct in general but wrong for this data. All five features (acidity, fruitiness, body, tannin, minerality) are positive and bounded in `[1, 10]`. Cosine between two positive 5D vectors lands roughly in `[0.5, 1]`, so the mapping produced scores in `[75, 100]`: a neutral wine read as about 85% match and a strong match as about 95%.

In v2, both vectors are centred on the population mean (the average across all rated wines) before the cosine. Centred cosine really uses the full `[-1, 1]` range, so `(x + 1) / 2` gives a meaningful `[0, 100]` spread.

## What "match" means now

| Score | Meaning |
|---|---|
| 100 | The wine differs from a typical wine in the same direction as the wines you liked |
| 50 | No relation between how this wine differs from typical and how your liked wines do |
| 0 | The wine differs in the opposite direction |

The meaning changed. In v1 a high score meant "this wine's raw feature vector points roughly the same way as your liked wines", which with all-positive features was almost always true. In v2 it means "this wine is unusual in the same way your liked wines are".

## How old scores compare

On the test fixture (5 wines: 3 liked Albariños, 1 liked Rioja, 1 disliked red):

| Wine | v1 match | v2 match |
|------------------------------|----------|----------|
| Similar Albariño-style white | ~95 | ~100 |
| Wine at the population mean | ~85 | 50 |
| Opposite style (tannic red) | ~25 | 0 |

An average wine now reads 50, not 85; an opposite style reads 0, not 25; strong matches stay high. A wine that used to score 92% and now scores 65% isn't a regression. The old 92% was inflated.

## Verdict: alignment and confidence kept apart

The verdict isn't a single threshold on `palate_match × confidence_factor`. That was the old design and it was wrong: high alignment with low confidence showed as "65% Strong Match", which looked like a regression to anyone who expects "Strong Match" to mean a high number.

The engine now treats alignment and confidence as separate facts:

| Condition | Verdict |
|---|---|
| `palate_match ≥ 70` and `confidence_factor ≥ 0.6` | Strong Match |
| `palate_match ≥ 70` and `confidence_factor < 0.6` | Promising: rate more to confirm |
| `palate_match ≥ 55` | Worth Exploring |
| `palate_match < 55` | Different Style |

The UI shows `palate_match` as the headline number, with confidence described in words ("moderate, based on 3 wines") in a breakdown panel. The multiplied figure isn't shown anywhere; it mixed two things the user is better off reading separately.

`palate_match ≥ 70` corresponds to a centred cosine of at least 0.4, clearly positive alignment with the liked pattern. `confidence_factor ≥ 0.6` is roughly 3 or more liked wines under the exponential confidence formula.

`likelihood_score` (the product) is still computed and exposed on the `PalateScore` dataclass for backward compatibility, but the UI doesn't read it. The `Verdict` enum in `constants.py` is marked legacy for the same reason: no live code uses it.

The thresholds come from reasoning, not calibration. With a labelled dataset ("the app said Strong Match; was it?") they should be retuned. Until then, treat them as defensible but uncertified.

## Cold start

Centring needs a meaningful population mean. With fewer than 3 rated wines the mean is too noisy, and centring would add variance instead of removing baseline bias. In that case the engine falls back to plain cosine. This is documented in `_centred_cosine` and tested in `test_falls_back_to_plain_cosine_with_small_history`.

The fallback depends on the total number of rated wines (`n_total >= 3`), not on how many are liked (`n_liked`).

## What this doesn't fix

The centring point is your own history's mean, which is noisy until a few dozen wines are rated. Centring on a reference population (a corpus of typical wines) would be better long term, but isn't in scope for v2.

The exponential confidence factor (`1 - e^(-0.4N)`) is unchanged and still damps scores when the sample is small. Its α=0.4 isn't calibrated either: it gives moderate confidence around N=5 and high around N=10, which feels right for a household tool but isn't derived from anything.

## Where it lives

| Location | What |
|---|---|
| `palate_engine.py:_compute_ideal_profile` | Stores `population_mean` and `n_total` next to the per-colour ideal vectors |
| `palate_engine.py:_centred_cosine` | The v2 similarity. Falls back to plain cosine when `n_total < 3`. |
| `palate_engine.py:cosine_similarity` | Kept for the fallback; its docstring warns about the positive-vector caveat |
| `palate_engine.py:calculate_match` | Uses `_centred_cosine`; builds the verdict from `palate_match` and `confidence_factor` separately, not from `likelihood_score` |
| `ui/tab_add_wine.py` | Headline number is `palate_match`; the breakdown panel shows alignment and confidence side by side |
| `constants.py:Verdict` | Marked legacy; not read anywhere |
| `tests/test_palate_engine.py` | `TestCentredCosine` and `TestPopulationMean` pin the v2 maths; the verdict tests pin "high alignment and low confidence gives Promising, not Strong" |

## Score stability across repeated extractions

Two parts of the scoring path react differently to non-determinism.

The engine maths is deterministic. Given the same candidate features and history, `calculate_match` returns a bit-identical score every time. `TestScoreDeterminism` pins this: 5 calls on the same inputs give one value, and the order of history rows doesn't change the result.

The candidate features are only as stable as the LLM that produced them. For wines entered as text, the five flavour features come from one OpenAI call in `predictor.extract_wine_data`, with `temperature=0` and `seed=OPENAI_SEED`. OpenAI says the seed is best effort: the `system_fingerprint` can change between requests and the output can vary. Centred cosine measures the angle between (candidate − population mean) and (ideal − population mean), so for a wine near the population mean, a small change in features swings the angle non-linearly and the score moves a few percent.

To limit this, `extract_wine_data` is cached by wine name (a file-based SHA256 of the prompt and model). The first extraction is frozen; later calls with the same name return the cached features exactly, so the score can't drift while the cache entry lives.

The remaining instability: when the cache is cold (the first extraction of a wine, after the 24-hour TTL expires, or any fresh LLM call), the score reflects whatever that call returned. Two cold extractions hours apart can give slightly different features (for example acidity 7.2 vs 7.6) and scores a few points apart; about 3 to 4 points was observed on a Burgundy white near the population mean. That's upstream of the algorithm and can't be fixed here without a deterministic feature source, or OpenAI shipping deterministic outputs.

In practice: within one Streamlit session, after the first extraction, the score doesn't move, because every rerun reads cached features. Across full reloads or after the cache expires it can drift a few percent. The headline is rounded to one decimal and the verdict bands are wide ("Strong Match" covers about 75 to 100), so a 3-point swing rarely changes the verdict, even when the digits move.

Why keep the LLM path: people often enter wines they saw on a list or in a restaurant, with no photo. Without LLM inference they'd have to upload a photo or set five sliders by hand, which defeats the point. Accepting a few percent of jitter for "type a name, get a score" is the right trade for a household tool. A system with stricter stability needs would want a deterministic feature source, such as a vetted producer and region lookup table, or a fine-tuned model served through batch inference.
