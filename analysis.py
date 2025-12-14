# ============================================
# PART A: DATA LOADING & PREPROCESSING
# ============================================

# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("PART A: DATA LOADING & PREPROCESSING")
print("="*60)

# --------------------------
# 1. Load the dataset and display the first 10 rows
# --------------------------
print("\n📂 STEP 1: LOADING DATASET")
print("-" * 40)

try:
    # Load the Excel file
    df = pd.read_excel('Nigerian_E-Commerce_Dataset.xlsx', sheet_name='Raw data')
    print("✅ Dataset loaded successfully!")
    
    # Display the first 10 rows
    print(f"\n📄 First 10 rows of the dataset:")
    print(df.head(10))
    
    # Show dataset information
    print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
except FileNotFoundError:
    print("❌ ERROR: File not found!")
    print("Please make sure:")
    print("1. The file is named 'Nigerian E-Commerce Dataset.xlsx'")
    print("2. It's in the same folder as this Python script")
    exit()

# Display basic information about the dataset
print("\n🔍 Dataset Information:")
print(df.info())

# Show column names with their data types
print("\n📋 Column Names and Data Types:")
for col in df.columns:
    print(f"  • {col}: {df[col].dtype}")

# --------------------------
# 2. Remove duplicates and handle missing values
# --------------------------
print("\n\n🧹 STEP 2: DATA CLEANING")
print("-" * 40)

# Check for duplicate rows
initial_rows = df.shape[0]
duplicate_rows = df.duplicated().sum()

print(f"Initial number of rows: {initial_rows:,}")
print(f"Number of duplicate rows: {duplicate_rows:,}")

if duplicate_rows > 0:
    # Remove duplicate rows
    df = df.drop_duplicates()
    print(f"✅ Removed {duplicate_rows:,} duplicate rows")
    print(f"Rows after removing duplicates: {df.shape[0]:,}")
else:
    print("✅ No duplicate rows found")

# Check for missing values
print("\n🔍 Checking for missing values...")
missing_values = df.isnull().sum()

print("\n📊 Missing Values Report:")
print("-" * 30)
for column in missing_values.index:
    missing_count = missing_values[column]
    if missing_count > 0:
        percentage = (missing_count / len(df)) * 100
        print(f"{column}: {missing_count:,} missing values ({percentage:.2f}%)")
    else:
        print(f"{column}: ✅ No missing values")

# Handle missing values
print("\n🛠️ Handling missing values...")

# Strategy for different columns:
# 1. For categorical columns: Fill with mode (most common value)
# 2. For numerical columns: Fill with median (less sensitive to outliers)

categorical_cols = df.select_dtypes(include=['object']).columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Check which columns have missing values
missing_categorical = missing_values[categorical_cols][missing_values[categorical_cols] > 0]
missing_numerical = missing_values[numerical_cols][missing_values[numerical_cols] > 0]

if len(missing_categorical) > 0:
    print("\nCategorical columns with missing values:")
    for col in missing_categorical.index:
        mode_value = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
        df[col].fillna(mode_value, inplace=True)
        print(f"  • {col}: Filled with mode ('{mode_value}')")

if len(missing_numerical) > 0:
    print("\nNumerical columns with missing values:")
    for col in missing_numerical.index:
        median_value = df[col].median()
        df[col].fillna(median_value, inplace=True)
        print(f"  • {col}: Filled with median ({median_value:,.2f})")

# Verify no missing values remain
print(f"\n✅ Missing values after cleaning: {df.isnull().sum().sum()}")

# --------------------------
# 3. Normalize purchase value and order frequency variables
# --------------------------
print("\n\n📈 STEP 3: NORMALIZATION")
print("-" * 40)

# First, let's understand what we're normalizing
print("\n🔍 Understanding numerical columns:")
for col in numerical_cols:
    min_val = df[col].min()
    max_val = df[col].max()
    mean_val = df[col].mean()
    print(f"\n{col}:")
    print(f"  Min: {min_val:,.2f}")
    print(f"  Max: {max_val:,.2f}")
    print(f"  Mean: {mean_val:,.2f}")
    print(f"  Range: {max_val - min_val:,.2f}")

# Identify key variables to normalize
# Based on the dataset, likely candidates are:
# - Item Price (purchase value)
# - Total Price (total purchase value)
# - Quantity (order frequency component)

# Let's create a purchase value column if it doesn't exist
if 'Purchase_Value' not in df.columns:
    # Use 'Total Price' as purchase value
    df['Purchase_Value'] = df['Total Price']
    print("\n✅ Created 'Purchase_Value' column using 'Total Price'")

# For order frequency, we need to calculate it
# Order frequency = how many times each customer orders
# But we don't have customer ID, so let's use Order ID frequency

print("\n📊 Calculating order frequency...")
# Count how many times each order appears (some orders have multiple items)
order_frequency = df['Order ID'].value_counts().reset_index()
order_frequency.columns = ['Order ID', 'Order_Frequency']

# Merge this back to the original dataframe
df = df.merge(order_frequency, on='Order ID', how='left')
print("✅ Created 'Order_Frequency' column")

# Now let's normalize these two columns
print("\n🔄 Normalizing Purchase_Value and Order_Frequency...")

# Initialize the MinMaxScaler
scaler = MinMaxScaler()

# Select columns to normalize
columns_to_normalize = ['Purchase_Value', 'Order_Frequency']

# Check if columns exist
for col in columns_to_normalize:
    if col not in df.columns:
        print(f"⚠️ Warning: {col} not found in dataframe")
        # Remove from list if not found
        columns_to_normalize.remove(col)

if columns_to_normalize:
    # Create normalized columns
    normalized_data = scaler.fit_transform(df[columns_to_normalize])
    
    # Create new column names for normalized values
    normalized_columns = [f'{col}_Normalized' for col in columns_to_normalize]
    
    # Add normalized columns to dataframe
    for i, col in enumerate(normalized_columns):
        df[col] = normalized_data[:, i]
    
    print(f"\n✅ Normalized columns created:")
    for orig_col, norm_col in zip(columns_to_normalize, normalized_columns):
        print(f"  • {orig_col} → {norm_col}")
        
    # Show before and after comparison
    print("\n📊 Before Normalization:")
    for col in columns_to_normalize:
        print(f"{col}: Min={df[col].min():.2f}, Max={df[col].max():.2f}")
    
    print("\n📊 After Normalization:")
    for col in normalized_columns:
        print(f"{col}: Min={df[col].min():.2f}, Max={df[col].max():.2f}")
else:
    print("⚠️ No columns available for normalization")

# --------------------------
# 4. Encode categorical features using suitable techniques
# --------------------------
print("\n\n🔤 STEP 4: CATEGORICAL ENCODING")
print("-" * 40)

# Identify categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"\n📋 Found {len(categorical_cols)} categorical columns:")
for i, col in enumerate(categorical_cols, 1):
    unique_values = df[col].nunique()
    print(f"{i:2}. {col:30} ({unique_values:4} unique values)")

# Separate columns based on number of unique values
low_cardinality_cols = []  # Few unique values (good for one-hot encoding)
high_cardinality_cols = [] # Many unique values (use label encoding)

for col in categorical_cols:
    if df[col].nunique() <= 10:
        low_cardinality_cols.append(col)
    else:
        high_cardinality_cols.append(col)

print(f"\n🔹 Low Cardinality (≤10 unique values): {len(low_cardinality_cols)} columns")
print(f"🔹 High Cardinality (>10 unique values): {len(high_cardinality_cols)} columns")

# Create a copy of the dataframe for encoding
df_encoded = df.copy()

# Strategy 1: One-Hot Encoding for low cardinality columns
print("\n🔄 Applying One-Hot Encoding to low cardinality columns...")

for col in low_cardinality_cols:
    print(f"\n  Encoding '{col}':")
    print(f"    Unique values: {df[col].unique()}")
    
    # Perform one-hot encoding
    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
    
    # Add to dataframe
    df_encoded = pd.concat([df_encoded, dummies], axis=1)
    
    # Drop original column (optional)
    df_encoded.drop(col, axis=1, inplace=True)
    
    print(f"    Created {dummies.shape[1]} new binary columns")

# Strategy 2: Label Encoding for high cardinality columns
print("\n🔄 Applying Label Encoding to high cardinality columns...")

# Initialize label encoder
label_encoder = LabelEncoder()

for col in high_cardinality_cols:
    print(f"\n  Encoding '{col}':")
    print(f"    Unique values: {df[col].nunique()}")
    
    # Apply label encoding
    df_encoded[f'{col}_Encoded'] = label_encoder.fit_transform(df[col].astype(str))
    
    # Store mapping for reference
    mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(f"    Created '{col}_Encoded' with {len(mapping)} unique codes")
    
    # Show sample of mapping
    sample_items = list(mapping.items())[:3]  # Show first 3
    print(f"    Sample mapping: {sample_items}")

# Verify encoding results
print("\n✅ ENCODING COMPLETE!")
print(f"\n📊 Dataframe shape after encoding:")
print(f"   Original: {df.shape}")
print(f"   Encoded: {df_encoded.shape}")

print(f"\n🔍 Encoded columns added:")
new_cols = [col for col in df_encoded.columns if col not in df.columns]
for col in new_cols:
    print(f"  • {col}")

# --------------------------
# 5. Save the processed data
# --------------------------
print("\n\n💾 SAVING PROCESSED DATA")
print("-" * 40)

# Save original cleaned data
df.to_csv('cleaned_ecommerce_data.csv', index=False)
print("✅ Saved cleaned data to 'cleaned_ecommerce_data.csv'")

# Save encoded data
df_encoded.to_csv('encoded_ecommerce_data.csv', index=False)
print("✅ Saved encoded data to 'encoded_ecommerce_data.csv'")

# Create a summary report
with open('data_preprocessing_report.txt', 'w') as f:
    f.write("DATA PREPROCESSING REPORT\n")
    f.write("="*50 + "\n\n")
    
    f.write(f"Original Dataset Shape: {initial_rows} rows × {df.shape[1]} columns\n")
    f.write(f"After Cleaning: {df.shape[0]} rows × {df.shape[1]} columns\n")
    f.write(f"Duplicates Removed: {duplicate_rows}\n\n")
    
    f.write("ENCODING SUMMARY:\n")
    f.write(f"One-Hot Encoded Columns: {len(low_cardinality_cols)}\n")
    f.write(f"Label Encoded Columns: {len(high_cardinality_cols)}\n\n")
    
    f.write("NORMALIZED COLUMNS:\n")
    for col in columns_to_normalize:
        f.write(f"  • {col}\n")

print("✅ Saved preprocessing report to 'data_preprocessing_report.txt'")

print("\n" + "="*60)
print("🎉 PART A COMPLETED SUCCESSFULLY!")
print("="*60)

# Show final dataframe information
print("\n📊 FINAL DATAFRAME INFO:")
print(df_encoded.info())

# Display a few rows of the encoded dataframe
print("\n👀 Sample of Encoded Data (first 5 rows):")
print(df_encoded.head())