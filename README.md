# How Similar Are Philippine Languages? Character 4-gram Clustering

Which Philippine languages look most alike on the page, and does a purely text-based
method recover the groupings that linguists draw? This project compares **16 Philippine
languages** using character 4-gram profiles of Bible translations, cosine similarity and
hierarchical clustering, then scores the clusters against a hand-labelled reference grouping.

![Dendrogram of 16 Philippine languages](figures/language_dendrogram.png)

## Method

1. **Extract** text from one Bible translation PDF per language (`pdfplumber`, with an
   OCR fallback via `pytesseract` when little text comes out).
2. **Clean** it: remove copyright and licence blocks, fix spacing, normalise Unicode and whitespace.
3. **Featurise**: count character 4-grams per language (16 profiles, 11k to 30k distinct 4-grams each).
4. **Compare**: cosine similarity between every pair of language profiles gives a 16 x 16 matrix.
5. **Cluster**: average-linkage hierarchical clustering on `1 - similarity`.
6. **Evaluate**: cut the tree into *k* clusters and compute the Adjusted Rand Index (ARI)
   against a reference grouping of the 16 languages.
7. **Extension**: blend the text similarity (80%) with a geographic similarity (20%) built
   from approximate language-area coordinates, and cluster again.

Code: `DataProcessor.py` (steps 1-4) and `Project1.ipynb` (steps 5-7, with explanations).

## Results

| What | Finding |
|---|---|
| Closest pair | Kinaray-a and Caluyanun (cosine 0.92) |
| Visayan-area cluster | Caluyanun, Kinaray-a, Romblomanon, Cebuano and Tagalog join at low distance (Romblomanon-Caluyanun 0.84, Cebuano-Kinaray-a 0.80, Cebuano-Tagalog 0.78) |
| Batanic pair | Ibatan and Yami pair up (0.66), apart from the mainland languages |
| Outliers | Ilocano is the last language to join the tree (lowest similarity, 0.12 with Dibabawon Manobo) |
| Text-only clustering, k = 6 | ARI = 0.462 against the reference grouping |
| Text + geography, k = 3 | ARI = 0.230 |

![Similarity matrix](figures/similarity_matrix_heatmap.png)

## How to read these numbers (limits)

- **The two ARI scores are not comparable.** They use different cluster counts (6 vs 3),
  and the reference grouping has 6 groups. With 16 items, ARI also moves a lot when a single
  language changes cluster.
- **The geographic term barely matters in this setup.** The notebook converts distance to
  similarity as `1 / (1 + km)` and then min-max scales it, which squeezes almost every
  off-diagonal value toward 0 (the printed matrix shows values around 0.001 to 0.02).
  The combined dendrogram therefore looks like the text-only one, shifted upward. Treat the
  "combined" model as an exploratory sketch, not evidence about geography. Weights of
  80/20 were chosen by hand.
- **The reference grouping is coarse and hand-assigned** (for example, eight languages sit in
  one "Central Philippine" group). Treat ARI as a rough sanity check, not ground truth.
- **Translations are not neutral samples of a language.** Bible text has its own vocabulary,
  translation style and orthography, and corpus sizes differ (about 1.0M to 4.6M cleaned
  characters). High similarity can reflect a shared translation tradition or spelling
  convention as much as a close linguistic relationship.
- Character n-grams capture spelling overlap, not meaning, grammar or sound.

## Reproduce it

```bash
pip install -r requirements.txt     # OCR fallback also needs the Tesseract binary
# put one PDF per language in data/raw_pdfs/ (e.g. Tagalog.pdf, Cebuano.pdf, ...)
jupyter notebook Project1.ipynb     # the first cell runs the full pipeline (slow: hours with OCR)
```

## Data

The source texts are published Bible translations (several are SIL/Wycliffe translations;
the preprocessing strips their Wycliffe, Haiola and Creative Commons notices). They are
**not redistributed here**, because their licences vary. The extracted text, token files
and intermediate outputs are also left out for the same reason. The figures in `figures/`
are the project's outputs.

## Languages

Bantoanon, Caluyanun, Cebuano, Dibabawon Manobo, Ibaloi, Ibatan, Ilocano, Isnag,
Kinaray-a, Mamanwa, Mansaka, Romblomanon, Sambal, Tagalog, Tausug, Yami.

*Graduate course project, MS Data Science, De La Salle University.*
