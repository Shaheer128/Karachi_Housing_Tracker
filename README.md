# Take-Home Exercise: Karachi Housing Finder (Week 2 Portfolio Project)

## Problem Statement
> A Karachi property portal receives raw housing listings (`data/raw/listings_raw.csv`) with inconsistent neighborhood spellings (`" dha phase 6 "`, `"DHA-6"`, `"gulshan"`), a duplicate listing (`H101`), broken prices (`-2.5` Cr and a `999.0` Cr typo), and blank `year_built` fields.
>
> Homebuyers want a clean web app where they can pick their preferred **Bedrooms, Sq Ft, and Budget (PKR Crore)** and instantly see the closest matching homes, compare honest neighborhood and bedroom price charts, and inspect which neighborhoods currently have zero listings.

---

## Data Dictionary (`data/raw/` — Keep Untouched!)
- **`areas.csv` (6 rows):** `area_id`, `area_name`, `zone` (includes `A06 Bahria Town`, which intentionally has **0** listings).
- **`listings_raw.csv` (23 rows -> 20 clean homes):** `listing_id`, `title`, `area_raw` (messy casing/spaces/aliases), `bedrooms`, `baths`, `sqft`, `price_crore` (contains `-2.5` and `999.0`), `year_built` (4 blank cells — optional, do **NOT** drop!).

---

## Implemented Features

### Task 1: Repeatable ETL Pipeline (`housing_service.py` -> `run_housing_etl`)
- [x] Remove duplicate `listing_id` rows, standardize neighborhood names, and attach area IDs.
- [x] Drop non-positive prices and extreme outliers above `Q3 + 1.5 * IQR`.
- [x] Preserve all 4 missing `year_built` values.
- [x] Write the cleaned tables to `data/cleaned/karachi_housing.db` and the quality report to `data/cleaned/quality_report.json`.

### Task 2: SQLite Joins & `HAVING` (`housing_service.py`)
- [x] Join listings to areas, summarize areas with a parameterized `HAVING` clause, and find areas with no listings (`Bahria Town`).

### Task 3: Closest Home Matcher (`housing_service.py` -> `find_similar_homes`)
- [x] Min-max scale bedrooms, square footage, and price; rank homes by Euclidean distance from the buyer's target.
- [x] Return the closest matches with a percentage score and price per square foot.

### Task 4: Honest Charts & "How to Read" Captions (`app.py`)
- [x] Show median neighborhood and bedroom prices with zero-based y-axes.
- [x] Plot square footage against price, colored by neighborhood.
- [x] Include plain-English "How to read" captions under all charts.

---

## Quick Start & Verification
```bash
# Run the automated tests
.\.venv\Scripts\python.exe -m pytest -v tests\test_housing.py

# Launch the Streamlit app
.\.venv\Scripts\python.exe -m streamlit run app.py
```

All 3 automated tests pass.

## Optional Stretch Ideas (For Your GitHub Portfolio)
- Reuse this exact cleaned SQLite database next weekend in **Module 3** to train a Linear Regression model predicting Karachi home prices!
