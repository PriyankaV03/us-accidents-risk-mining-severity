
# Mining Driving Risk Patterns and Predicting Accident Severity at Scale

**CIS 5570 – Introduction to Big Data**

## Project Overview

This project analyzes the US Accidents (2016–2023) dataset using PySpark to discover frequent driving-condition patterns, find locations with similar accident-condition patterns, examine how these conditions relate to accident severity, and evaluate the scalability of different data mining techniques.

The project includes:

- **Apriori:** Frequent itemset mining and association rule generation.
- **PCY:** Hash-based candidate reduction for frequent pair mining.
- **SON:** Partition-based frequent itemset mining using local Apriori and global counting.
- **Spark MLlib:** Accident severity prediction using Decision Tree classifiers.
- **MinHash and LSH:** Finding locations with similar accident-condition profiles, compared with exact Jaccard similarity across all location pairs.

The mining experiments evaluate support thresholds, candidate generation, correctness, execution time, and scalability across different dataset sizes.

A separate classification experiment investigates the relationship between driving conditions and reported accident severity.

A location-similarity experiment uses MinHash and locality-sensitive hashing (LSH) to find grid cells and cities with similar unusual conditions, and measures when LSH becomes faster than exact comparison.

**Severity interpretation:** The dataset's `Severity` field represents the reported impact on traffic flow, not injury severity. The analysis focuses on patterns among recorded accidents and does not estimate the probability of an accident occurring.

## Dataset

The project uses the [US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) dataset by Sobhan Moosavi et al.

The original dataset contains 7,728,394 accident records. Data quality checks, cleaning, and feature engineering were performed using PySpark.

The cleaned dataset contains 38 columns. Three reproducible, nested samples were generated for the mining experiments.

### Dataset Downloads

[Download the cleaned Parquet datasets from Google Drive](https://drive.google.com/drive/folders/11vfvV9l98wXilwkDosCFOJJduXqUXoCj)

| Dataset | Filename | Records |
|---|---|---:|
| 100K sample | `us_accidents_sample_100k.parquet` | 99,643 |
| 500K sample | `us_accidents_sample_500k.parquet` | 500,602 |
| 1M sample | `us_accidents_sample_1m.parquet` | 1,000,216 |
| Full cleaned dataset | `us_accidents_cleaned_v1.parquet` | 7,728,394 |

All four files contain the same 38 columns.

The samples were selected deterministically using accident IDs and seed 42. They are nested, meaning the 100K sample is contained in the 500K sample, which is contained in the 1M sample.

The cleaned data is stored in Parquet format for efficient processing with Spark.

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_Accident_Severity_Prediction.ipynb
│   ├── 03_SON_Frequent_Itemsets.ipynb
│   ├── 04_Apriori_PCY_Implementation.ipynb
│   └── 05_minhash_lsh.ipynb
│
├── results/
│   ├── Apriori_PCY_Results/
│   ├── son/
│   ├── ml/
│   └── minhash_lsh/
│
└── README.md
```

## Notebooks

| Notebook | Description |
|---|---|
| [Data Analysis](notebooks/01_data_analysis.ipynb) | Examines data quality, missing values, reporting patterns, and accident severity distributions. |
| [Data Cleaning](notebooks/02_data_cleaning.ipynb) | Performs preprocessing, creates derived features, and generates the cleaned Parquet datasets and samples. |
| [Apriori and PCY](notebooks/04_Apriori_PCY_Implementation.ipynb) | Implements frequent itemset mining, hash-based candidate pruning, association rules, and performance comparisons. |
| [SON Frequent Itemset Mining](notebooks/03_SON_Frequent_Itemsets.ipynb) | Implements two-pass SON, validates results, and evaluates support thresholds, scalability, and partition configurations. |
| [Accident Severity Prediction](notebooks/03_Accident_Severity_Prediction.ipynb) | Implements a majority-class baseline, Decision Tree, and class-weighted Decision Tree using Spark MLlib. |
| [MinHash and LSH Location Similarity](notebooks/05_minhash_lsh.ipynb) | Builds location profiles, computes exact Jaccard similarity for all location pairs, and evaluates MinHash/LSH banding, Spark's `approxSimilarityJoin`, scaling up to the full dataset, and a Michigan case study. |

## Environment and Dependencies

The project uses Python and PySpark for distributed-data processing and mining.

Main libraries include:

- PySpark
- Pandas
- NumPy
- Matplotlib
- Seaborn

The saved Apriori/PCY, SON, and ML experiments record Apache Spark version 4.0.5.

The MinHash/LSH notebook was run on Kaggle with Apache Spark 4.0.4 (`local[*]`, 4 cores, 24 GB driver memory) and uses PySpark, Pandas, NumPy and Matplotlib.

The notebooks contain their own PySpark installation cells. A compatible environment can also be prepared using:

```bash
pip install pyspark==4.0.5 pandas numpy matplotlib seaborn
```

Spark requires a compatible Java runtime.

The data-analysis, cleaning and MinHash/LSH notebooks were developed in Kaggle Notebooks, while the Apriori/PCY, SON and ML notebooks support Google Colab or a compatible Jupyter environment. Instructions for running the MinHash/LSH sample experiments in Colab are given below.

## Running the Notebooks

### 1. Data Analysis and Cleaning

The following notebooks use the original dataset:

- `01_data_analysis.ipynb`
- `02_data_cleaning.ipynb`

They were developed for Kaggle Notebooks.

To reproduce the preprocessing:

1. Download or attach the original US Accidents dataset from Kaggle.
2. Ensure `US_Accidents_March23.csv` is available under `/kaggle/input`.
3. Run `01_data_analysis.ipynb` to reproduce the data exploration.
4. Run `02_data_cleaning.ipynb` to generate the cleaned dataset and samples.

The notebooks use local Spark execution with `local[*]`. The analysis notebook configures 20 GB of driver memory, and the cleaning notebook configures 24 GB.

Generated files are written under `/kaggle/working`. The cleaning notebook exports its Parquet datasets under `/kaggle/working/downloads/`.

The cleaned Parquet datasets can also be downloaded directly using the Google Drive link above. Reprocessing the original CSV is not necessary to run the mining, similarity and ML experiments.

### 2. Apriori, PCY, and SON

The Apriori/PCY and SON notebooks require these three cleaned datasets:

```text
us_accidents_sample_100k.parquet
us_accidents_sample_500k.parquet
us_accidents_sample_1m.parquet
```

The datasets can be placed in a `data/` directory within the working environment.

For example, in Google Colab:

```text
/content/data/
├── us_accidents_sample_100k.parquet
├── us_accidents_sample_500k.parquet
└── us_accidents_sample_1m.parquet
```

Both notebooks search for datasets in the working directory, a `data/` subdirectory, common Colab paths, and the configured Google Drive location.

For a custom dataset directory, set the `CIS5570_DATA_DIR` environment variable before loading the data:

```python
import os

os.environ["CIS5570_DATA_DIR"] = "/path/to/data"
```

Alternatively, the notebooks support Google Drive access through:

```text
/content/drive/MyDrive/CIS5570_Project/data/
```

After configuring the dataset location, run either notebook from the beginning.

The Apriori/PCY and SON notebooks are independent and generate their own transaction representations from the cleaned Parquet data.

### 3. Accident Severity Prediction

The ML notebook uses only the cleaned 100K sample:

```text
us_accidents_sample_100k.parquet
```

It searches common local and Colab dataset locations, including `data/` and `/content/data/`.

The dataset location can also be specified in the notebook's data-loading cell:

```python
DATA_PATH = "/path/to/us_accidents_sample_100k.parquet"
```

Running the notebook from the beginning reproduces the feature preparation, train/test split, model training, and evaluation.

The mining and ML notebooks can be executed independently using the cleaned datasets.

### 4. MinHash and LSH Location Similarity

The notebook uses all four cleaned datasets from the [project Google Drive folder](https://drive.google.com/drive/folders/11vfvV9l98wXilwkDosCFOJJduXqUXoCj):

```text
us_accidents_sample_100k.parquet
us_accidents_sample_500k.parquet
us_accidents_sample_1m.parquet
us_accidents_cleaned_v1.parquet
```

The notebook was developed and run on Kaggle Notebooks:

1. Download the four Parquet files from the Google Drive folder.
2. Upload them to Kaggle as a private dataset and attach it to the notebook. The notebook searches all folders under `/kaggle/input`, so the dataset name does not matter.
3. Run all cells from the beginning. Use **Save Version → Save & Run All** for the full run, because the full-dataset scaling step is long.
4. Results are written to `lsh_results/` in the working directory (CSV tables, `figures/`, `settings.json`) and zipped as `minhash_lsh_results.zip`.

To run in another environment, set `DATA_ROOT` to the folder containing the Parquet files and `RESULTS_DIR` to an output folder in the settings cell. 

To run the 100K–1M experiments in Google Colab:

1. Place the four Parquet files in a Google Drive folder, for example `MyDrive/CIS5570_Project/data/`.
2. In the Spark setup cell, install the same Spark version and lower the driver memory to fit the Colab machine:

   ```python
   !pip install -q pyspark==4.0.4
   ```

   ```python
   .config("spark.driver.memory", "10g")
   ```

3. In the settings cell, mount Google Drive and set the data and output folders:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")

   DATA_ROOT = Path("/content/drive/MyDrive/CIS5570_Project/data")
   RESULTS_DIR = Path("/content/drive/MyDrive/CIS5570_Project/lsh_results")
   ```

4. Limit scaling to the samples:

   ```python
   SCALING_PLAN = {"items": ["100K", "500K", "1M"], "pairs": ["100K", "500K", "1M"]}
   ```

5. Run Sections 1–7. Section 8 (Michigan case study) and full-dataset scaling read the full cleaned dataset and were run on Kaggle with 24 GB driver memory, which may exceed a standard Colab session.

## Transaction Preparation

For frequent itemset mining, each accident is converted into a transaction containing categorical driving-condition items.

The shared feature definitions are:

| Feature | Categories |
|---|---|
| Weather | Clear/Fair, Cloudy, Rain/Storm, Snow/Ice, Fog/Haze, Other |
| Time | Overnight (00–05), Morning (06–11), Afternoon (12–17), Evening (18–23) |
| Visibility | Low (<2 miles), Moderate (2–<5 miles), Good (≥5 miles) |
| Lighting | Day, Night |
| Road conditions | Junction, Crossing, Traffic Signal, Stop |

Road-condition items are included when their respective flags are true. Unknown values are omitted from the corresponding transaction items.

An example transaction is:

```text
[
  "Weather=Cloudy",
  "Time=Morning",
  "Visibility=Good",
  "Light=Day",
  "Road=Junction"
]
```

The original severity, reporting source, year, and location are excluded from the initial condition-only transactions and retained separately for further analysis.

The same transaction definitions are used in Apriori, PCY, and SON to support consistent comparisons.

The MinHash/LSH notebook uses its own condition items, described in its section below.

## Experiments and Results

### 1. Apriori and PCY

Apriori and PCY were implemented using PySpark to identify frequent itemsets and compare candidate generation, pruning efficiency, and runtime.

Experiments were conducted on the 100K, 500K, and 1M samples at 1% and 2% minimum support.

PCY applies hash-based bucket counting and bitmap filtering to reduce the number of candidate pairs requiring exact counting.

**Results at 1% minimum support:**

| Dataset | Apriori Pair Candidates | PCY Pair Candidates | Frequent Pairs |
|---|---:|---:|---:|
| 100K | 153 | 131 | 80 |
| 500K | 153 | 130 | 78 |
| 1M | 153 | 130 | 78 |

PCY reduced the number of candidate pairs while preserving the same frequent pairs as Apriori.

However, its additional hashing and bitmap operations increased execution time in the recorded experiments, showing that candidate reduction does not necessarily translate into faster processing.

Apriori was also used to generate larger frequent itemsets and association rules.

The association-rule analysis evaluates support, confidence, interest, and lift to investigate relationships among driving conditions and reported severity.

**Results:** [Apriori and PCY](results/Apriori_PCY_Results/)

### 2. SON Frequent Itemset Mining

The SON algorithm was implemented using two passes:

1. **Local candidate generation:** Apriori identifies locally frequent itemsets within each Spark partition using an adjusted support threshold.
2. **Global counting:** Locally generated candidates are combined, counted across the complete dataset, and filtered using the global minimum support.

The implementation was validated using a small reference dataset and independent exact counting.

At 1% support, SON and Apriori produced identical frequent itemsets and support counts for itemset sizes 1–3 across the 100K, 500K, and 1M samples.

#### Scalability

The SON scalability experiments used 1% minimum support, a maximum itemset size of three, and four Spark partitions.

| Dataset | Candidates | Frequent Itemsets | Median Runtime |
|---|---:|---:|---:|
| 100K | 214 | 207 | 3.29 s |
| 500K | 211 | 204 | 15.38 s |
| 1M | 208 | 204 | 31.02 s |

Execution time increased with dataset size, while the number of frequent itemsets remained relatively stable.

The reported runtimes are medians of three runs and include the two SON mining passes. Initial data loading, transaction preparation, repartitioning, and cache materialization are excluded.

#### Support Threshold Comparison

On the 100K sample, increasing minimum support from 1% to 2% reduced the number of frequent itemsets from 207 to 151.

Frequent singletons remained at 18, while pairs decreased from 80 to 60 and triples from 109 to 73.

#### Partition Comparison

The 1M sample was evaluated using different Spark partition counts.

| Partitions | Frequent Itemsets | Median Runtime |
|---|---:|---:|
| 4 | 204 | 31.02 s |
| 8 | 204 | 31.90 s |
| 16 | 204 | 34.30 s |

All partition configurations produced the same frequent itemsets and support counts. Increasing the number of partitions did not improve total execution time in the local Spark environment.

#### Severity-Related Patterns

Frequent accident-condition combinations were further examined in relation to Severity 3–4.

Accidents with a junction flag had a higher proportion of Severity 3–4 records (26.77%) compared with accidents without the flag (18.91%).

The Junction + Cloudy pattern had a Severity 3–4 rate of 29.31%, compared with the overall rate of 19.49%.

These associations varied across reporting sources and should not be interpreted as causal relationships.

**Results:** [SON](results/son/)

### 3. Accident Severity Prediction

A binary classification experiment was conducted using the cleaned 100K sample and Spark MLlib.

The target was defined as:

- **Class 0:** Severity 1–2 (lower traffic impact)
- **Class 1:** Severity 3–4 (higher traffic impact)

The dataset was divided into training (80%) and testing (20%) sets using seed 42.

The models used weather, time, visibility, lighting, and road-condition features. Reporting source was excluded from the predictive features and retained for separate evaluation.

Three approaches were evaluated:

- Majority-class baseline
- Decision Tree
- Class-weighted Decision Tree

#### Model Performance

Precision, recall, and F1-score refer to the higher-impact class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority Baseline | 80.43% | 0.00% | 0.00% | 0.00% |
| Decision Tree | 80.43% | 0.00% | 0.00% | 0.00% |
| Weighted Decision Tree | 58.86% | 25.63% | 57.96% | 35.54% |

The original Decision Tree predicted only the majority class, reflecting the effect of class imbalance.

Class weighting improved the detection of higher-impact accidents, achieving 57.96% recall. However, this improvement came with lower accuracy and a substantial number of false positives.

The weighted model also showed considerable performance differences across reporting sources.

**Results:** [Accident Severity Prediction](results/ml/)

### 4. MinHash and LSH Location Similarity

Each 0.01° grid cell or City_State location needs at least 20 reports. A condition or condition pair enters its profile when it occurs in at least three reports and its local share is at least 1.5 times its overall share in the dataset being analyzed. Each report is turned into 28 condition items (road flags, highway-name flag, time of day, weekend, weather groups, windy, freezing). These items are defined separately from the Apriori/PCY/SON transactions.

Exact Jaccard similarity over all location pairs is the ground truth (similar = Jaccard ≥ 0.5). MinHash signatures are split into bands of rows; candidate pairs are verified exactly, so LSH can miss pairs but never reports a wrong one. Lift 1.5, the 20-report minimum and the 0.5 threshold are design choices; 0.7 and minimums of 10, 25 and 50 were also tested.

**Full dataset, grid-cell pair profiles (1.76 billion location pairs):**

| Method | Median Time | Speed vs Exact | Recall | Pairs Checked |
|---|---:|---:|---:|---:|
| Exact | 347.8 s | 1.00× | 100% | 100% |
| LSH 10 × 2 | 355.7 s | 0.98× | 96.40% | 12.51% |
| LSH 20 × 3 | 122.3 s | 2.84× | 94.11% | 6.72% |
| LSH 25 × 3 | 187.7 s | 1.85× | 96.70% | 7.66% |
| LSH 30 × 3 | 252.4 s | 1.38× | 98.64% | 8.29% |

- At the 1M sample and below, exact comparison was faster than every LSH setting; LSH became faster only on the full dataset's grid-cell pairs.
- For single-item grid-cell profiles in the 1M sample, using the same 20 hash values, banding (10 × 2) checked 21% of pairs at 98.65% recall, compared with 49% for Spark-style one-row tables (20 × 1).
- Spark's `approxSimilarityJoin` with 5 tables found exactly the same pairs as our 5 × 1 banding.
- **Michigan case study:** against national shares, winter conditions make up 43% of a Michigan grid-cell profile and 26,761 grid-cell pairs are similar; against Michigan's own shares, 26% and 5,418 pairs.

Timings are medians of two runs; they measure the similarity search over prepared, cached profiles. 335 automatic checks passed.

**Results:** [MinHash and LSH](results/minhash_lsh/)

## Experimental Outputs

The repository contains exported experiment results in four directories:

| Directory | Contents |
|---|---|
| [Apriori and PCY](results/Apriori_PCY_Results/) | Frequent itemsets, frequent pairs, association rules, candidate statistics, runtime comparisons, and figures |
| [SON](results/son/) | Frequent itemsets, correctness and support comparisons, scalability results, partition experiments, severity analysis, and figures |
| [ML](results/ml/) | Model evaluation metrics, confusion matrices, feature importance, reporting-source performance, and figures |
| [MinHash and LSH](results/minhash_lsh/) | Location profiles, exact and LSH results, banding comparison, threshold and minimum-records sensitivity, scaling runs, Michigan case study, checks, settings and figures |

The notebooks also generate output files when executed.

| Notebook | Generated output directory |
|---|---|
| Apriori and PCY | `results/apriori_pcy/` |
| SON | `son_results/` |
| Severity Prediction | `ml_results/` |
| MinHash and LSH | `lsh_results/` |

These paths are relative to the notebook's working directory. The exported results are organized under the repository's `results/` directory.

## Reproducibility and Limitations

The mining and prediction experiments use the same cleaned dataset samples and documented feature definitions.

SON and Apriori were validated by comparing frequent itemsets and their support counts for sizes 1–3.

Execution times may vary with hardware, Spark configuration, caching, and available resources.

The Apriori/PCY performance measurements use single-run timings, while the SON scalability and partition summaries report medians of three runs. Full Apriori also explores larger itemsets than the SON benchmarks, so total runtime figures should not be interpreted as a direct comparison of equivalent workloads.

The Spark experiments were performed in local execution environments rather than on a multi-node cluster.

The severity prediction experiment uses a random train/test split on the 100K sample. It does not establish performance on future accident records or unseen locations.

Differences in reporting sources, class distributions, and dataset coverage may affect the observed severity patterns and prediction results.

The MinHash/LSH results use one MinHash seed (328) and two timing repeats on one machine; the size at which LSH overtakes exact comparison lies between the 1M sample and the full dataset and was not measured exactly. Location profiles describe recorded accidents, not causes or accident risk.

## Team Contributions

### Priyanka Vaishnaw

- Conducted exploratory data analysis and data-quality checks on the complete accident dataset (7.7M reports, 46 columns).
- Analyzed missing values, sources, severity, durations, extreme readings and possible duplicates.
- Cleaned the data in PySpark (46 → 38 columns), removed leakage columns and added time, highway and audit flags.
- Created the cleaned Parquet dataset and nested 100K, 500K and 1M samples (seed 42).
- Implemented MinHash/LSH location similarity with an exact Jaccard baseline, banding, a Spark comparison and hand-worked tests.
- Evaluated recall, false negatives and runtime across settings, and scaled the experiments to the full dataset.
- Conducted a Michigan case study comparing national and state baselines.

### Shreyanka Saggidi

- Implemented Apriori and PCY frequent itemset mining using PySpark.
- Evaluated candidate generation, hash-based pruning, support thresholds, and execution time.
- Generated and analyzed association rules using support, confidence, interest, and lift.
- Compared mining results and performance across different dataset sizes.

### Tejaswi Kasipally

- Implemented the SON frequent itemset mining algorithm using partition-level Apriori and global counting.
- Validated SON using a reference dataset, independent exact counting, and comparisons with Apriori.
- Conducted support-threshold, dataset scalability, and Spark partition experiments.
- Analyzed frequent accident-condition patterns and their associations with reported severity.
- Implemented and evaluated Spark MLlib Decision Tree classifiers for accident severity prediction.
- Compared baseline and class-weighted model performance, including source-specific evaluations.

## References

1. S. Moosavi et al., [US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents), Kaggle.

2. R. Agrawal and R. Srikant, [Fast Algorithms for Mining Association Rules in Large Databases](https://www.vldb.org/dblp/db/conf/vldb/vldb94-487.html), VLDB, 1994.

3. J. S. Park, M.-S. Chen, and P. S. Yu, [An Effective Hash-Based Algorithm for Mining Association Rules](https://doi.org/10.1145/223784.223813), ACM SIGMOD, 1995.

4. A. Savasere, E. Omiecinski, and S. B. Navathe, [An Efficient Algorithm for Mining Association Rules in Large Databases](https://www.vldb.org/conf/1995/P432.PDF), VLDB, 1995.

5. A. Z. Broder, [On the Resemblance and Containment of Documents](https://doi.org/10.1109/SEQUEN.1997.666900), SEQUENCES, 1997.

6. P. Indyk and R. Motwani, "Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality," ACM STOC, 1998.

7. J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*, 3rd ed., ch. 3, Cambridge University Press, 2020.

8. Apache Spark, [MinHash for Jaccard Distance](https://spark.apache.org/docs/latest/ml-features.html), MLlib documentation.
