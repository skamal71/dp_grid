import pandas as pd
import math

file_path = 'taxi_february.txt' # Update this if your file has a different name

# 1. Count the total rows efficiently without loading the data into memory
print("Counting total rows... (this might take a few seconds)")
with open(file_path, 'r') as f:
    total_rows = sum(1 for line in f)
c
print(f"Total rows in dataset: {total_rows:,}")

# 2. Calculate exactly 1/6th
selected_rows = math.floor(total_rows / 10)
print(f"Loading the first {selected_rows:,} rows...")

df_fraction = pd.read_csv(
    file_path, 
    sep=';', 
    names=['taxi_id', 'timestamp', 'point'],
    nrows=selected_rows # Stops reading after 1/6th of the file
)

output_file = 'rome_taxi_small.csv'
df_fraction.to_csv(output_file, sep=';', header=False, index=False)
print(f"Success! Saved smaller dataset to {output_file}")