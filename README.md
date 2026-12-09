
# Mining Driving Risk Patterns and Predicting Accident Severity at Scale

**CIS 5570 – Introduction to Big Data**

## Project Overview

This project analyzes the US Accidents (2016–2023) dataset using PySpark to discover frequent driving-condition patterns, examine their relationships with accident severity, and evaluate the scalability of different data mining techniques.

The project includes:

- **Apriori:** Frequent itemset mining and association rule generation.
- **PCY:** Hash-based candidate reduction for frequent pair mining.
- **SON:** Partition-based frequent itemset mining using local Apriori and global counting.
- **Spark MLlib:** Accident severity prediction using Decision Tree classifiers.

The mining experiments evaluate support thresholds, candidate generation, correctness, execution time, and scalability across different dataset sizes.

A separate classification experiment investigates the relationship between driving conditions and reported accident severity.

**Severity interpretation:** The dataset's `Severity` field represents the reported impact on traffic flow, not injury severity. The analysis focuses on patterns among recorded accidents and does not estimate the probability of an accident occurring.

## Dataset

The project uses the [US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) dataset by Sobhan Moosavi et al.

The original dataset contains 7,728,394 accident records. Data quality checks, cleaning, and feature engineering were performed using PySpark.

The cleaned dataset contains 38 columns. Three reproducible, nested samples were generated for the mining experiments.

### Dataset Downloads

[Download the cleaned Parquet datasets from Google Drive](https://drive.google.com/drive/folders/17W10DOZikR6-5uJqKmB7UkmKI1WYJzJ0)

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
│   ├── 01-data-analysis.ipynb
│   ├── 02-data-cleaning.ipynb
│   ├── 03_Accident_Severity_Prediction.ipynb
│   ├── 03_SON_Frequent_Itemsets.ipynb
│   └── 04_Apriori_PCY_Implementation.ipynb
│
├── results/
│   ├── Apriori_PCY_Results/
│   ├── son/
│   └── ml/
│
└── README.md
```

## Notebooks

| Notebook | Description |
|---|---|
| [Data Analysis](notebooks/01-data-analysis.ipynb) | Examines data quality, missing values, reporting patterns, and accident severity distributions. |
| [Data Cleaning](notebooks/02-data-cleaning.ipynb) | Performs preprocessing, creates derived features, and generates the cleaned Parquet datasets and samples. |
| [Apriori and PCY](notebooks/04_Apriori_PCY_Implementation.ipynb) | Implements frequent itemset mining, hash-based candidate pruning, association rules, and performance comparisons. |
| [SON Frequent Itemset Mining](notebooks/03_SON_Frequent_Itemsets.ipynb) | Implements two-pass SON, validates results, and evaluates support thresholds, scalability, and partition configurations. |
| [Accident Severity Prediction](notebooks/03_Accident_Severity_Prediction.ipynb) | Implements a majority-class baseline, Decision Tree, and class-weighted Decision Tree using Spark MLlib. |

## Environment and Dependencies

The project uses Python and PySpark for distributed-data processing and mining.

Main libraries include:

- PySpark
- Pandas
- NumPy
- Matplotlib
- Seaborn

The saved Apriori/PCY, SON, and ML experiments record Apache Spark version 4.0.5.

The notebooks contain their own PySpark installation cells. A compatible environment can also be prepared using:

```bash
pip install pyspark==4.0.5 pandas numpy matplotlib seaborn
```

Spark requires a compatible Java runtime.

The data-analysis and cleaning notebooks were developed in Kaggle Notebooks, while the mining and ML notebooks support Google Colab or a compatible Jupyter environment.

## Running the Notebooks

### 1. Data Analysis and Cleaning

The following notebooks use the original dataset:

- `01-data-analysis.ipynb`
- `02-data-cleaning.ipynb`

They were developed for Kaggle Notebooks.

To reproduce the preprocessing:

1. Download or attach the original US Accidents dataset from Kaggle.
2. Ensure `US_Accidents_March23.csv` is available under `/kaggle/input`.
3. Run `01-data-analysis.ipynb` to reproduce the data exploration.
4. Run `02-data-cleaning.ipynb` to generate the cleaned dataset and samples.

The notebooks use local Spark execution with `local[*]`. The analysis notebook configures 20 GB of driver memory, and the cleaning notebook configures 24 GB.

Generated files are written under `/kaggle/working`. The cleaning notebook exports its Parquet datasets under `/kaggle/working/downloads/`.

The cleaned Parquet datasets can also be downloaded directly using the Google Drive link above. Reprocessing the original CSV is not necessary to run the mining and ML experiments.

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

## Experimental Outputs

The repository contains exported experiment results in three directories:

| Directory | Contents |
|---|---|
| [Apriori and PCY](results/Apriori_PCY_Results/) | Frequent itemsets, frequent pairs, association rules, candidate statistics, runtime comparisons, and figures |
| [SON](results/son/) | Frequent itemsets, correctness and support comparisons, scalability results, partition experiments, severity analysis, and figures |
| [ML](results/ml/) | Model evaluation metrics, confusion matrices, feature importance, reporting-source performance, and figures |

The notebooks also generate output files when executed.

| Notebook | Generated output directory |
|---|---|
| Apriori and PCY | `results/apriori_pcy/` |
| SON | `son_results/` |
| Severity Prediction | `ml_results/` |

These paths are relative to the notebook's working directory. The exported results are organized under the repository's `results/` directory.

## Reproducibility and Limitations

The mining and prediction experiments use the same cleaned dataset samples and documented feature definitions.

SON and Apriori were validated by comparing frequent itemsets and their support counts for sizes 1–3.

Execution times may vary with hardware, Spark configuration, caching, and available resources.

The Apriori/PCY performance measurements use single-run timings, while the SON scalability and partition summaries report medians of three runs. Full Apriori also explores larger itemsets than the SON benchmarks, so total runtime figures should not be interpreted as a direct comparison of equivalent workloads.

The Spark experiments were performed in local execution environments rather than on a multi-node cluster.

The severity prediction experiment uses a random train/test split on the 100K sample. It does not establish performance on future accident records or unseen locations.

Differences in reporting sources, class distributions, and dataset coverage may affect the observed severity patterns and prediction results.

## Team Contributions

### Priyanka Vaishnaw

- Conducted exploratory data analysis and data-quality checks on the complete accident dataset.
- Examined missing values, reporting patterns, and severity distributions.
- Implemented data cleaning, feature engineering, and quality checks using PySpark.
- Generated the cleaned Parquet dataset and reproducible samples for the mining experiments.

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
