## Notebooks

1. [Data analysis](notebooks/01-data-analysis.ipynb) — examines missing values, reporting patterns, and the distribution of accident severity.
2. [Data cleaning](notebooks/02-data-cleaning.ipynb) — prepares the cleaned dataset and creates three reproducible samples.

## Dataset downloads

[Download the Parquet files from Google Drive](https://drive.google.com/drive/folders/17W10DOZikR6-5uJqKmB7UkmKI1WYJzJ0)

| Dataset | File | Records |
|---|---|---:|
| 100K sample | `us_accidents_sample_100k.parquet` | 99,643 |
| 500K sample | `us_accidents_sample_500k.parquet` | 500,602 |
| 1M sample | `us_accidents_sample_1m.parquet` | 1,000,216 |
| Full cleaned dataset | `us_accidents_cleaned_v1.parquet` | 7,728,394 |

All four files have the same 38 columns. Start with the 100K sample for development. Each larger sample includes all records from the smaller sample.

To load the 100K sample in PySpark, download the file and use its local path:

```python
df = spark.read.parquet("path/to/us_accidents_sample_100k.parquet")
```

## Source data

The project uses the [US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) dataset by Sobhan Moosavi et al. The dataset page provides the license and citation.