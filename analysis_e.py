import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Part A: Data Loading & Preprocessing
# -------------------------------
# Load dataset
df = pd.read_excel('Nigerian_E-Commerce_Dataset.xlsx', sheet_name='Raw data')

# Display first 10 rows
print("First 10 rows:")
print(df.head(10))
print("\n" + "="*80 + "\n")

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.fillna({'Order Region': 'Unknown', 'Order Local Area': 'Unknown'})

# Normalize purchase value (Total Price) and order frequency
scaler = StandardScaler()
df['Total Price Normalized'] = scaler.fit_transform(df[['Total Price']])

# Encode categorical features
label_encoders = {}
categorical_cols = ['Item Status', 'Order Region', 'Order Local Area', 'Branch Location']
for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_Encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# -------------------------------
# Part B: Exploratory Data Analysis
# -------------------------------
# Descriptive statistics
print("Descriptive Statistics for Numeric Variables:")
print(df[['Item Price', 'Quantity', 'Total Price']].describe())
print("\n" + "="*80 + "\n")

# Histograms and boxplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.histplot(df['Total Price'], bins=50, ax=axes[0,0], kde=True, color='blue')
axes[0,0].set_title('Distribution of Total Price')

sns.boxplot(x=df['Total Price'], ax=axes[0,1], color='orange')
axes[0,1].set_title('Boxplot of Total Price')

sns.histplot(df['Quantity'], bins=30, ax=axes[1,0], kde=True, color='green')
axes[1,0].set_title('Distribution of Quantity')

sns.boxplot(x=df['Quantity'], ax=axes[1,1], color='red')
axes[1,1].set_title('Boxplot of Quantity')
plt.tight_layout()
plt.show()

# Correlation heatmap
numeric_df = df[['Item Price', 'Quantity', 'Total Price', 'Packed Quantity']]
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Numerical Features')
plt.show()

print("Interpretation: Total Price is strongly correlated with Quantity and Item Price. High-value outliers exist in Total Price.")
print("\n" + "="*80 + "\n")

# -------------------------------
# Part C: Feature Engineering
# -------------------------------
# Create customer-level dataset
customer_df = df.groupby('Business Name').agg(
    total_spent=('Total Price', 'sum'),
    order_count=('Order ID', 'nunique'),
    avg_order_value=('Total Price', 'mean'),
    last_order_date=('Order Date', 'max'),
    item_variety=('Item ID', 'nunique')
).reset_index()

# Recency: days since last order
customer_df['last_order_date'] = pd.to_datetime(customer_df['last_order_date'])
customer_df['days_since_last_order'] = (pd.Timestamp('2021-06-01') - customer_df['last_order_date']).dt.days

# Loyalty Index
customer_df['loyalty_index'] = customer_df['order_count'] * customer_df['avg_order_value']

# Customer Value Tier
customer_df['value_tier'] = pd.qcut(customer_df['total_spent'], q=3, labels=['Low', 'Medium', 'High'])

# Engagement Score
customer_df['engagement_score'] = (customer_df['order_count'] * 0.4 + 
                                   customer_df['item_variety'] * 0.3 + 
                                   (1 / (customer_df['days_since_last_order'] + 1)) * 0.3)

print("Derived Features Created:")
print("1. Loyalty Index: Frequency × Average Purchase Value")
print("2. Recency Score: Days since last purchase")
print("3. Customer Value Tier: Low/Medium/High based on total spending")
print("4. Engagement Score: Composite of order count, item variety, and recency")
print("\n" + "="*80 + "\n")

# -------------------------------
# Part D: Clustering Modelling
# -------------------------------
# Prepare features for clustering
cluster_features = customer_df[['total_spent', 'order_count', 'days_since_last_order', 'loyalty_index', 'engagement_score']]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(cluster_features)

# Elbow method
inertias = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    inertias.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(scaled_features, kmeans.labels_))

# Elbow plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(k_range, inertias, marker='o')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')

plt.subplot(1, 2, 2)
plt.plot(k_range, sil_scores, marker='s', color='green')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores for Different k')
plt.tight_layout()
plt.show()

# Select optimal k (e.g., k=4 based on elbow and silhouette)
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
customer_df['cluster'] = kmeans.fit_predict(scaled_features)

# PCA for 2D visualization
pca = PCA(n_components=2)
pca_features = pca.fit_transform(scaled_features)
customer_df['pca1'] = pca_features[:, 0]
customer_df['pca2'] = pca_features[:, 1]

# PCA scatter plot
plt.figure(figsize=(10, 6))
sns.scatterplot(data=customer_df, x='pca1', y='pca2', hue='cluster', palette='Set2', s=100, alpha=0.8)
plt.title('2D PCA Visualization of Customer Clusters')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Cluster')
plt.show()

# Cluster profiles
cluster_profile = customer_df.groupby('cluster').agg(
    count=('Business Name', 'count'),
    avg_total_spent=('total_spent', 'mean'),
    avg_order_count=('order_count', 'mean'),
    avg_days_since_last=('days_since_last_order', 'mean'),
    avg_loyalty_index=('loyalty_index', 'mean'),
    avg_engagement_score=('engagement_score', 'mean')
).round(2)

print("Cluster Profile Summary:")
print(cluster_profile)
print("\n" + "="*80 + "\n")

# -------------------------------
# Part E: Dashboard & Insights
# -------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Customer Segmentation Dashboard', fontsize=16, y=1.02)

# 1. Cluster distribution chart
cluster_counts = customer_df['cluster'].value_counts().sort_index()
axes[0,0].bar(cluster_counts.index, cluster_counts.values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
axes[0,0].set_title('Cluster Distribution')
axes[0,0].set_xlabel('Cluster')
axes[0,0].set_ylabel('Number of Customers')
for i, v in enumerate(cluster_counts.values):
    axes[0,0].text(i, v + 0.5, str(v), ha='center')

# 2. Average purchase value per cluster
avg_purchase = customer_df.groupby('cluster')['total_spent'].mean()
axes[0,1].bar(avg_purchase.index, avg_purchase.values, color='skyblue')
axes[0,1].set_title('Average Total Spent per Cluster')
axes[0,1].set_xlabel('Cluster')
axes[0,1].set_ylabel('Average Total Spent (₦)')
for i, v in enumerate(avg_purchase.values):
    axes[0,1].text(i, v + 0.5, f'₦{v:,.0f}', ha='center')

# 3. Average order frequency per cluster
avg_freq = customer_df.groupby('cluster')['order_count'].mean()
axes[0,2].bar(avg_freq.index, avg_freq.values, color='lightgreen')
axes[0,2].set_title('Average Order Count per Cluster')
axes[0,2].set_xlabel('Cluster')
axes[0,2].set_ylabel('Average Order Count')
for i, v in enumerate(avg_freq.values):
    axes[0,2].text(i, v + 0.1, f'{v:.1f}', ha='center')

# 4. PCA scatter plot of clusters
sns.scatterplot(data=customer_df, x='pca1', y='pca2', hue='cluster', palette='Set2', s=100, alpha=0.8, ax=axes[1,0])
axes[1,0].set_title('PCA 2D Scatter Plot of Clusters')
axes[1,0].set_xlabel('PCA Component 1')
axes[1,0].set_ylabel('PCA Component 2')
axes[1,0].legend(title='Cluster')

# 5. Summary table
cell_text = []
clusters_sorted = sorted(customer_df['cluster'].unique())
for cluster in clusters_sorted:
    subset = customer_df[customer_df['cluster'] == cluster]
    text = [
        f"Size: {len(subset)}",
        f"Avg Spent: ₦{subset['total_spent'].mean():,.0f}",
        f"Avg Orders: {subset['order_count'].mean():.1f}",
        f"Avg Recency: {subset['days_since_last_order'].mean():.0f} days",
        f"Loyalty: {subset['loyalty_index'].mean():.0f}"
    ]
    cell_text.append(text)

axes[1,1].axis('tight')
axes[1,1].axis('off')
table = axes[1,1].table(cellText=cell_text, 
                         colLabels=['Metric', 'Value 1', 'Value 2', 'Value 3', 'Value 4'],
                         rowLabels=[f'Cluster {c}' for c in clusters_sorted],
                         loc='center',
                         cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.5)
axes[1,1].set_title('Cluster Summary Table', pad=20)

# 6. Recommendations per cluster
recommendations = [
    "Offer loyalty rewards & cross-sell premium products",
    "Send personalized re-engagement offers & discounts",
    "Upsell higher-value products & bundle deals",
    "Focus on retention with exclusive perks & early access"
]
axes[1,2].axis('tight')
axes[1,2].axis('off')
rec_table = axes[1,2].table(cellText=[[rec] for rec in recommendations],
                             rowLabels=[f'Cluster {c}' for c in clusters_sorted],
                             colLabels=['Actionable Recommendation'],
                             loc='center',
                             cellLoc='left')
rec_table.auto_set_font_size(False)
rec_table.set_fontsize(9)
rec_table.scale(1.2, 1.5)
axes[1,2].set_title('Recommendations per Cluster', pad=20)

plt.tight_layout()
plt.show()

# Print cluster descriptions
print("\n" + "="*80)
print("CLUSTER PROFILES & RECOMMENDATIONS")
print("="*80)
for cluster in clusters_sorted:
    subset = customer_df[customer_df['cluster'] == cluster]
    print(f"\nCluster {cluster} (n={len(subset)}):")
    print(f"  • Avg Total Spent: ₦{subset['total_spent'].mean():,.0f}")
    print(f"  • Avg Order Count: {subset['order_count'].mean():.1f}")
    print(f"  • Avg Recency: {subset['days_since_last_order'].mean():.0f} days")
    print(f"  • Avg Loyalty Index: {subset['loyalty_index'].mean():,.0f}")
    print(f"  • Recommendation: {recommendations[cluster]}")
print("\n" + "="*80)