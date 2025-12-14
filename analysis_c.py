# ============================================
# PART C: FEATURE ENGINEERING (FIXED VERSION)
# ============================================

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set up visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*60)
print("PART C: FEATURE ENGINEERING (FIXED VERSION)")
print("="*60)

# Load the data
print("\n📂 Loading processed data...")
try:
    df = pd.read_csv('cleaned_ecommerce_data.csv')
    print(f"✅ Data loaded successfully! Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    # Convert Order Date to datetime
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    
except FileNotFoundError:
    print("❌ Processed data not found. Running Part A first...")
    exit()

# Set analysis date
analysis_date = df['Order Date'].max() + pd.Timedelta(days=1)

print("\n" + "="*60)
print("STEP 1: CREATING CUSTOMER-LEVEL AGGREGATIONS")
print("="*60)

# Group by Business Name (customer)
customer_data = df.groupby('Business Name').agg({
    'Order ID': 'nunique',           # Frequency
    'Order Date': ['min', 'max'],    # First and last order dates
    'Total Price': ['sum', 'mean'],  # Monetary value
    'Item ID': 'count'               # Total items purchased
}).reset_index()

# Flatten column names
customer_data.columns = ['Business_Name', 
                         'Order_Frequency', 
                         'First_Order_Date',
                         'Last_Order_Date',
                         'Total_Revenue',
                         'Average_Order_Value',
                         'Total_Items_Purchased']

print(f"✅ Created customer-level data for {len(customer_data):,} businesses")

print("\n" + "="*60)
print("STEP 2: CREATING DERIVED FEATURES (FIXED)")
print("="*60)

# -------------------------------------------------
# FEATURE 1: LOYALTY INDEX (FIXED VERSION)
# -------------------------------------------------
print("\n🎯 Creating Feature 1: LOYALTY INDEX")
print("-" * 40)

# Calculate customer lifetime in days
customer_data['Customer_Lifetime_Days'] = (
    customer_data['Last_Order_Date'] - customer_data['First_Order_Date']
).dt.days + 1  # Add 1 to avoid division by zero

# Calculate purchase consistency (simpler method)
customer_data['Purchase_Consistency'] = np.where(
    customer_data['Customer_Lifetime_Days'] > 7,  # More than a week
    customer_data['Order_Frequency'] / customer_data['Customer_Lifetime_Days'] * 30,  # Monthly rate
    0.5  # Default for new/single purchase customers
)

# Calculate Loyalty Index
customer_data['Loyalty_Index'] = (
    customer_data['Order_Frequency'] * 
    customer_data['Average_Order_Value'] * 
    customer_data['Purchase_Consistency']
)

# Normalize to 0-100 scale
if customer_data['Loyalty_Index'].max() > customer_data['Loyalty_Index'].min():
    customer_data['Loyalty_Index_Normalized'] = (
        (customer_data['Loyalty_Index'] - customer_data['Loyalty_Index'].min()) / 
        (customer_data['Loyalty_Index'].max() - customer_data['Loyalty_Index'].min()) * 100
    )
else:
    customer_data['Loyalty_Index_Normalized'] = 50  # Default if all values are same

print(f"   ✅ Created Loyalty Index")
print(f"   Range: {customer_data['Loyalty_Index_Normalized'].min():.2f} to {customer_data['Loyalty_Index_Normalized'].max():.2f}")

# -------------------------------------------------
# FEATURE 2: RECENCY SCORE
# -------------------------------------------------
print("\n🎯 Creating Feature 2: RECENCY SCORE")
print("-" * 40)

# Calculate days since last purchase
customer_data['Days_Since_Last_Purchase'] = (analysis_date - customer_data['Last_Order_Date']).dt.days

# Create Recency Score (higher = more recent)
max_days = max(customer_data['Days_Since_Last_Purchase'].max(), 1)  # Avoid division by zero
customer_data['Recency_Score'] = 100 * (1 - customer_data['Days_Since_Last_Purchase'] / max_days)

print(f"   ✅ Created Recency Score")
print(f"   Days since last purchase range: {customer_data['Days_Since_Last_Purchase'].min()} to {customer_data['Days_Since_Last_Purchase'].max()} days")

# -------------------------------------------------
# FEATURE 3: CUSTOMER VALUE TIER
# -------------------------------------------------
print("\n🎯 Creating Feature 3: CUSTOMER VALUE TIER")
print("-" * 40)

# Calculate RFM score (Recency, Frequency, Monetary)
customer_data['Recency_Score_Normalized'] = customer_data['Recency_Score'] / 100
customer_data['Frequency_Score_Normalized'] = customer_data['Order_Frequency'] / customer_data['Order_Frequency'].max()
customer_data['Monetary_Score_Normalized'] = customer_data['Total_Revenue'] / customer_data['Total_Revenue'].max()

# Weighted RFM score
customer_data['RFM_Score'] = (
    0.4 * customer_data['Recency_Score_Normalized'] +
    0.3 * customer_data['Frequency_Score_Normalized'] +
    0.3 * customer_data['Monetary_Score_Normalized']
) * 100

# Create tiers based on RFM score
def assign_tier(score):
    if score >= 75:
        return 'Platinum'
    elif score >= 50:
        return 'Gold'
    elif score >= 25:
        return 'Silver'
    else:
        return 'Bronze'

customer_data['Customer_Value_Tier'] = customer_data['RFM_Score'].apply(assign_tier)

print(f"   ✅ Created Customer Value Tiers")
print("\n   Tier Distribution:")
print(customer_data['Customer_Value_Tier'].value_counts())

# -------------------------------------------------
# FEATURE 4: ENGAGEMENT SCORE
# -------------------------------------------------
print("\n🎯 Creating Feature 4: ENGAGEMENT SCORE")
print("-" * 40)

# Calculate variety of items (proxy for engagement)
item_variety = df.groupby('Business Name')['Item Name'].nunique().reset_index()
item_variety.columns = ['Business_Name', 'Unique_Items_Count']
customer_data = customer_data.merge(item_variety, left_on='Business_Name', right_on='Business_Name', how='left')

# Fill NaN values for businesses with no item variety data
customer_data['Unique_Items_Count'] = customer_data['Unique_Items_Count'].fillna(1)

# Calculate normalized engagement components
customer_data['Freq_Component'] = customer_data['Order_Frequency'] / max(customer_data['Order_Frequency'].max(), 1)
customer_data['Recency_Component'] = customer_data['Recency_Score'] / 100
customer_data['Variety_Component'] = customer_data['Unique_Items_Count'] / max(customer_data['Unique_Items_Count'].max(), 1)
customer_data['Monetary_Component'] = customer_data['Total_Revenue'] / max(customer_data['Total_Revenue'].max(), 1)

# Calculate comprehensive engagement score
customer_data['Engagement_Score'] = (
    0.3 * customer_data['Freq_Component'] +
    0.3 * customer_data['Recency_Component'] +
    0.2 * customer_data['Variety_Component'] +
    0.2 * customer_data['Monetary_Component']
) * 100

# Create engagement levels
def assign_engagement_level(score):
    if score >= 75:
        return 'Very High'
    elif score >= 50:
        return 'High'
    elif score >= 25:
        return 'Medium'
    else:
        return 'Low'

customer_data['Engagement_Level'] = customer_data['Engagement_Score'].apply(assign_engagement_level)

print(f"   ✅ Created Engagement Score")
print(f"   Score Range: {customer_data['Engagement_Score'].min():.2f} to {customer_data['Engagement_Score'].max():.2f}")
print("\n   Engagement Level Distribution:")
print(customer_data['Engagement_Level'].value_counts())

# -------------------------------------------------
# SAVE RESULTS
# -------------------------------------------------
print("\n" + "="*60)
print("STEP 3: SAVING RESULTS")
print("="*60)

import os
if not os.path.exists('feature_engineering'):
    os.makedirs('feature_engineering')

# Save customer-level data with all features
customer_data.to_csv('feature_engineering/customer_features_fixed.csv', index=False)
print("✅ Saved customer features to 'feature_engineering/customer_features_fixed.csv'")

# Merge features back to transaction data
df_with_features = df.merge(customer_data[['Business_Name', 
                                          'Loyalty_Index_Normalized', 
                                          'Recency_Score', 
                                          'Customer_Value_Tier',
                                          'Engagement_Score',
                                          'Engagement_Level']], 
                           left_on='Business Name', 
                           right_on='Business_Name', 
                           how='left')

df_with_features.drop('Business_Name', axis=1, inplace=True)
df_with_features.to_csv('feature_engineering/transactions_with_features_fixed.csv', index=False)
print("✅ Saved transactions with features to 'feature_engineering/transactions_with_features_fixed.csv'")

# Create a simple visualization of the new features
try:
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    customer_data['Loyalty_Index_Normalized'].hist(bins=30, color='skyblue', edgecolor='black')
    plt.title('Loyalty Index Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Loyalty Index')
    plt.ylabel('Count')
    
    plt.subplot(2, 2, 2)
    customer_data['Recency_Score'].hist(bins=30, color='lightgreen', edgecolor='black')
    plt.title('Recency Score Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Recency Score')
    plt.ylabel('Count')
    
    plt.subplot(2, 2, 3)
    tier_counts = customer_data['Customer_Value_Tier'].value_counts()
    colors = ['gold', 'silver', '#CD7F32', '#8B4513']
    tier_counts.plot(kind='bar', color=colors)
    plt.title('Customer Value Tier Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Value Tier')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    
    plt.subplot(2, 2, 4)
    engagement_counts = customer_data['Engagement_Level'].value_counts()
    engagement_counts.plot(kind='bar', color=['green', 'yellow', 'orange', 'red'])
    plt.title('Engagement Level Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Engagement Level')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig('feature_engineering/features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved feature distributions visualization")
except Exception as e:
    print(f"⚠️ Could not create visualization: {e}")

# Display summary
print("\n📊 FEATURE SUMMARY:")
print("-" * 30)
print(f"Total customers: {len(customer_data):,}")
print(f"Average Loyalty Index: {customer_data['Loyalty_Index_Normalized'].mean():.2f}")
print(f"Average Recency Score: {customer_data['Recency_Score'].mean():.2f}")
print(f"Average Engagement Score: {customer_data['Engagement_Score'].mean():.2f}")

print("\n" + "="*60)
print("🎉 PART C COMPLETED SUCCESSFULLY!")
print("="*60)
print("\n📁 Files Created:")
print("   1. feature_engineering/customer_features_fixed.csv")
print("   2. feature_engineering/transactions_with_features_fixed.csv")
print("   3. feature_engineering/features_distribution.png")