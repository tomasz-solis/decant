# Which wines are alike

The model is built in [alike.ts](../web/app/alike.ts), but it failed its first test, so the app does not use it. The app still matches on colour, producer, grape and region only.

## The idea

Compare how two wines taste and how they were made. Use the place, grape and producer as hints for what is not known.

Today's rule fails on wines like these two from the sample file: Prada a Tope's carbonic maceration red and its Selección. They share producer, region and grape, so the app calls them as close as two wines can be. One is a light, jammy young red. The other is full-bodied with a long finish.

## What is compared

The points are a starting judgement, not a result. About 30 wines are too few to learn this many numbers.

| Group | What | Points |
|---|---|---:|
| Taste | Aroma families: citrus, stone fruit, tropical, red fruit, black fruit, dried fruit, flowers, herbs, spice, smoke, earth, leather, nuts, salt or stone | 15 |
| Taste | Body | 8 |
| Taste | Acidity | 7 |
| Taste | Tannin | 7 |
| Taste | Alcohol | 4 |
| Taste | Sweetness | 4 |
| Making | Oak: none, old or new, and months in it | 10 |
| Making | Skins: contact time for whites, carbonic maceration or whole bunches for reds | 5 |
| Making | Time on the lees | 4 |
| Making | Contact with air, or ageing under flor as in Manzanilla | 4 |
| Making | Low intervention: wild yeast, little sulphur, unfiltered | 2 |
| Age | Years between harvest and drinking | 8 |
| Origin | Grape or blend, with related grapes counted as partly alike | 10 |
| Origin | Producer | 5 |
| Origin | Climate: cool or warm, altitude, distance to the sea | 4 |
| Origin | Region | 2 |
| Origin | Soil | 1 |

These are left out of the points:

| What | Why |
|---|---|
| Price | It says nothing about taste. It belongs in "worth buying?" |
| Critic scores | They measure quality, not likeness |
| Weather of the year | It matters, but it is hard to find per wine. Alcohol, acidity and age catch part of it |
| Food, glass, temperature, mood | They change a rating, not the wine |

## How it is counted

1. Some differences decide on their own. A red is never close to a white, a sparkling wine to a still one, a fortified wine to a normal one, or a sweet wine to a dry one. Orange wine can be close to a white.
2. Each line gives 0 to 1 for how alike the two wines are, times its points.
3. Unknown facts are left out, never guessed. The result is the points scored divided by the points that could be compared.
4. If fewer than 50 of the 100 points can be compared, the app says it knows too little.
5. A wine is compared with the ratings of whoever gave them. The first 40 are shared by both owners.
6. The app shows reasons instead of a percentage, for example "Both unoaked, light and salty" or "Different: this one had 12 months in new oak".

Each fact needs a source: the producer's page, the label, a shop, or "typical for this style". A typical value counts for half.

## Why these points

Rows marked "page read" were checked on the page itself. The others come from search summaries.

| Finding | Effect on the model |
|---|---|
| In 19 young Riojas, 6 of 24 attributes changed with the winemaking process. Carbonic maceration gave [more red berry and more perceived acidity](https://wineserver.ucdavis.edu/sites/g/files/dgvnsk2676/files/research-summaries/213%20carbonic%20maceration%20and%20white%20grape%20addition.pdf) (one year, page read) | Making gets 25 points |
| Barrels, staves and steel gave [different Chenin blancs](https://pmc.ncbi.nlm.nih.gov/articles/PMC7555073), and the difference changed over time (one wine, small panel, page read) | Oak gets the most points in its group, and age counts |
| Preferences for Ontario whites followed [style, such as oak and sweetness](https://de.slideshare.net/ilesschaeve/nzwbs-sensory-preferences) | Style ranks above region |
| Pennsylvania's regional differences came most likely from [how much the winemakers sweetened](https://agriculture.pa.gov/Food/ag-commodity-marketing-boards/Documents/Do%20Pennsylvanian%20Riesling%20and%20Vidal%20Blanc%20Wines%20Differ%20in%20their%20Sensory%20Properties%20Across%20Different%20Regions.pdf) | Region is a hint only |
| In Bordeaux, vintage, soil and grape all [changed the grapes](https://www.frontiersin.org/articles/10.3389/fenvs.2020.00012/full), partly through the water a vine gets | Soil is real, but acts through ripeness, acidity and tannin, which are counted already |
| Tasters found more differences between Rieslings, mostly in minerality, [after they were told the soil](https://doaj.org/article/1337b35bb7db48d7bd885871ba0bdbbf) | Soil gets 1 point. "Salty or stony" counts as an aroma |
| For 108 red wines, review text alone agreed with people's sense of likeness [82% of the time](https://ar5iv.labs.arxiv.org/html/2308.16900), against 50% for chance (page read) | Aroma words from descriptions are useful |
| For Sangiovese, 150 drinkers' liking went with [a mouth-coating, full-bodied feel](https://pmc.ncbi.nlm.nih.gov/articles/PMC7911570) (page read) | Body and tannin get 15 points together |

No study found splits taste into shares for grape, place, year and making. So nobody can say these points are the best ones.

## How it is tested

Hide one wine, guess whether it was liked from the most similar others, and repeat for every wine. Compare four rules:

1. Always say "liked".
2. Today's rule: producer, grape and region.
3. This model.
4. This model without one group at a time.

The points are fixed before the test. With 30 to 40 wines the test can show that the model is bad, but it cannot prove that it is good. It becomes the way to pick similar bottles if it is no worse than today's rule and you both agree with its closest pairs. A predicted score still has to pass step 6 of [NEXT_STEPS.md](NEXT_STEPS.md).

## First result, 2026-12-30

Run on the 40 wines and their existing scores, which both owners gave together. So the test treats them as one shared taste.

| Rule | "Liked" right, out of 40 |
|---|---:|
| Always the usual answer | 25 |
| Today's rule | 19 |
| This model | 18 |

The model had enough facts to answer for 26 wines. For the rest it fell back to the usual answer.

The first 15 wines have a stricter "liked" than the later ones: scores of 7 and 7.5 were stored as not liked, and later scores of 7 as liked. When every score from 7 up counts as liked, the results are 27, 22 and 21. The order stays the same.

Only 155 of 326 pairs of the same kind had enough facts, and many of those facts are typical values. The model also still puts Prada a Tope's carbonic red close to its Selección (0.74), because little is known about how the Selección was made.

The points were not changed after this result. Fitting them to 40 wines would only hide the problem. Run the test again when more facts are known.

The five flavour numbers stored in the database are not used. An AI guessed them from the label or name.

To repeat it, in `web/`:

```bash
node scripts/try-alike.ts together
```

It reads `data/wines.csv`, `data/old_ratings.csv` and `data/wine_facts.json`, which Git ignores.

## Get the data

1. Run [sql/export_wines.sql](../sql/export_wines.sql) in the Supabase SQL editor and download the CSV.
2. Save it as `data/wines.csv`. The four empty rating columns are not needed.
3. Run [sql/export_old_ratings.sql](../sql/export_old_ratings.sql) and save it as `data/old_ratings.csv`. It holds the scores.

Both only read, and work before and after the move in [DATABASE.md](DATABASE.md). Git ignores CSV files. The database has no facts about oak, lees, skins, soil or alcohol, so those have to be looked up per wine.
