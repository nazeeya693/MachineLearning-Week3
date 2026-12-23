
# Step 1: Import Pandas
import pandas as pd

# Step 2: Load the dataset
df = pd.read_csv("Mall_Customers.csv")

# Step 3: Display first 5 rows
print(df.head())

# Step 4: Check dataset shape
print("Dataset Shape:", df.shape)

# Step 5: Check dataset information
df.info()
