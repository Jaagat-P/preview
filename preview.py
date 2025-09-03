import numpy as np
import pandas as pd

# Load the synthetic data
synthetic_data = np.load() # load npy file here for synthetic data

print(f"Synthetic data shape: {synthetic_data.shape}")
print(f"Number of samples: {synthetic_data.shape[0]}")
print(f"Number of features: {synthetic_data.shape[1]}")
print(f"Data type: {synthetic_data.dtype}")
print(f"Value range: [{synthetic_data.min():.4f}, {synthetic_data.max():.4f}]")
print(f"Mean: {synthetic_data.mean():.4f}")
print()

# Convert to DataFrame for easier viewing
df = pd.DataFrame(synthetic_data)

# Show first 10 rows and first 10 columns
print("First 10 rows and 10 columns:")
print(df.iloc[:10, :10].to_string())
print()

# Show basic statistics for first 10 features
print("Basic statistics for first 10 features:")
print(df.iloc[:, :10].describe())

# Save preview to CSV (first 100 rows, all columns)
preview_df = df.head(100)
preview_df.to_csv('synthetic_preview.csv', index=False)
print(f"\nSaved first 100 rows to 'synthetic_preview.csv'")

# Check for binary-like values (since your data type is binary)
print(f"\nChecking if data looks binary:")
print(f"Unique values in first feature: {sorted(np.unique(synthetic_data[:, 0]))[:10]}")
print(f"Values between 0 and 1: {np.all((synthetic_data >= 0) & (synthetic_data <= 1))}")

# Show distribution of values in first few features
print(f"\nValue distributions for first 5 features:")
for i in range(min(5, synthetic_data.shape[1])):
    unique_vals = np.unique(synthetic_data[:, i])
    print(f"Feature {i}: {len(unique_vals)} unique values, range [{unique_vals.min():.4f}, {unique_vals.max():.4f}]")
