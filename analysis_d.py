# ============================================
# PART D: CLUSTERING MODELING
# ============================================

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set up visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 12

print("="*60)
print("PART D: CLUSTERING MODELING")
print("="*60)

# Load the customer features from Part C
print("\n📂 Loading customer features...")
try:
    customer_data = pd.read_csv('feature_engineering/customer_features_fixed.csv')
    print(f"✅ Customer data loaded: {customer_data.shape[0]:,} customers × {customer_data.shape[1]:,} features")
    
    # Display first few rows
    print("\n👀 Sample of customer data:")
    print(customer_data.head())
    
except FileNotFoundError:
    print("❌ Customer features not found. Please run Part C first.")
    exit()

print("\n" + "="*60)
print("STEP 1: DATA PREPARATION FOR CLUSTERING")
print("="*60)

# Select features for clustering
# We'll use the derived features we created
print("\n🔍 Selecting features for clustering...")

clustering_features = [
    'Loyalty_Index_Normalized',
    'Recency_Score',
    'Engagement_Score',
    'Order_Frequency',
    'Total_Revenue',
    'Average_Order_Value',
    'Unique_Items_Count'
]

# Check which features exist in our data
available_features = [feat for feat in clustering_features if feat in customer_data.columns]
print(f"✅ Available features for clustering: {len(available_features)}")
print("Features:", available_features)

# Create feature matrix
X = customer_data[available_features].copy()

# Check for missing values
print(f"\n🔍 Checking for missing values...")
missing_values = X.isnull().sum()
if missing_values.sum() > 0:
    print("Missing values found:")
    for col, count in missing_values[missing_values > 0].items():
        print(f"  • {col}: {count} missing ({count/len(X)*100:.1f}%)")
    
    # Fill missing values with median
    X = X.fillna(X.median())
    print("✅ Filled missing values with median")
else:
    print("✅ No missing values found")

# Standardize the features (very important for K-Means)
print("\n🔄 Standardizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Data prepared for clustering:")
print(f"   Shape: {X_scaled.shape}")
print(f"   Features standardized: {X_scaled.shape[1]}")

# Display statistics before and after scaling
print("\n📊 Feature statistics (before scaling):")
print(pd.DataFrame(X, columns=available_features).describe().loc[['mean', 'std', 'min', 'max']].round(2))

print("\n" + "="*60)
print("STEP 2: APPLYING K-MEANS CLUSTERING")
print("="*60)

# Initialize variables to store results
inertia_values = []
silhouette_scores = []
models = {}
k_range = range(2, 11)  # k from 2 to 10

print(f"\n🔢 Running K-Means for k = 2 to 10...")

for k in k_range:
    print(f"\n  Processing k = {k}...")
    
    # Initialize and fit K-Means
    kmeans = KMeans(
        n_clusters=k,
        init='k-means++',
        n_init=10,  # Run 10 times with different initializations
        max_iter=300,
        random_state=42,
        verbose=0
    )
    
    kmeans.fit(X_scaled)
    
    # Store model
    models[k] = kmeans
    
    # Calculate inertia (within-cluster sum of squares)
    inertia = kmeans.inertia_
    inertia_values.append(inertia)
    
    # Calculate silhouette score
    if k > 1:  # Silhouette score requires at least 2 clusters
        silhouette_avg = silhouette_score(X_scaled, kmeans.labels_)
        silhouette_scores.append(silhouette_avg)
        print(f"    Inertia: {inertia:,.2f}")
        print(f"    Silhouette Score: {silhouette_avg:.3f}")
    else:
        print(f"    Inertia: {inertia:,.2f}")

print("\n✅ K-Means clustering completed for all k values")

print("\n" + "="*60)
print("STEP 3: GENERATING ELBOW PLOT")
print("="*60)

# Create visualization directory
import os
if not os.path.exists('clustering_results'):
    os.makedirs('clustering_results')

# Create figure with subplots
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: Elbow Method (Inertia)
axes[0].plot(k_range, inertia_values, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
axes[0].set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Add annotations for each point
for i, (k, inertia) in enumerate(zip(k_range, inertia_values)):
    axes[0].annotate(f'{inertia:,.0f}', 
                    xy=(k, inertia),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9,
                    color='blue')

# Plot 2: Silhouette Scores
axes[1].plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Analysis for Optimal k', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

# Add annotations for each point
for i, (k, score) in enumerate(zip(k_range, silhouette_scores)):
    axes[1].annotate(f'{score:.3f}', 
                    xy=(k, score),
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center',
                    fontsize=9,
                    color='red')

plt.tight_layout()
plt.savefig('clustering_results/elbow_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Elbow plot saved to 'clustering_results/elbow_plot.png'")

print("\n" + "="*60)
print("STEP 4: SELECTING OPTIMAL NUMBER OF CLUSTERS")
print("="*60)

# Analyze the elbow plot to find optimal k
print("\n🔍 ANALYZING ELBOW PLOT RESULTS:")

# Method 1: Elbow point detection (find where the rate of decrease slows down)
print("\n1. 📉 ELBOW POINT ANALYSIS:")

# Calculate the percentage decrease in inertia
decrease_percentages = []
for i in range(1, len(inertia_values)):
    decrease = (inertia_values[i-1] - inertia_values[i]) / inertia_values[i-1] * 100
    decrease_percentages.append(decrease)

print("   Percentage decrease in inertia:")
for k, decrease in zip(k_range[1:], decrease_percentages):
    print(f"   k={k}: {decrease:.1f}% decrease")

# Find the elbow point (where decrease becomes less significant)
elbow_threshold = 10  # If decrease is less than 10%, we might have found the elbow
elbow_candidates = []

for i, decrease in enumerate(decrease_percentages):
    if decrease < elbow_threshold:
        elbow_candidates.append(k_range[i+1])

if elbow_candidates:
    optimal_k_elbow = min(elbow_candidates)
    print(f"\n   🎯 Suggested k from elbow method: {optimal_k_elbow}")
else:
    optimal_k_elbow = 4  # Default if no clear elbow
    print(f"\n   ⚠️ No clear elbow found, defaulting to k={optimal_k_elbow}")

# Method 2: Silhouette score analysis
print("\n2. 📊 SILHOUETTE SCORE ANALYSIS:")

# Find k with highest silhouette score
max_silhouette_idx = np.argmax(silhouette_scores)
optimal_k_silhouette = k_range[max_silhouette_idx]
max_silhouette = silhouette_scores[max_silhouette_idx]

print(f"   Highest silhouette score: {max_silhouette:.3f} at k={optimal_k_silhouette}")

# Interpret silhouette scores
print("\n   Silhouette Score Interpretation:")
print(f"   k=2: {silhouette_scores[0]:.3f} - {'Good' if silhouette_scores[0] > 0.5 else 'Fair' if silhouette_scores[0] > 0.25 else 'Poor'} structure")
print(f"   k=3: {silhouette_scores[1]:.3f} - {'Good' if silhouette_scores[1] > 0.5 else 'Fair' if silhouette_scores[1] > 0.25 else 'Poor'} structure")
print(f"   k=4: {silhouette_scores[2]:.3f} - {'Good' if silhouette_scores[2] > 0.5 else 'Fair' if silhouette_scores[2] > 0.25 else 'Poor'} structure")

# Method 3: Business context consideration
print("\n3. 💼 BUSINESS CONTEXT CONSIDERATION:")

# Determine optimal k based on all methods
print("\n   Considering all methods:")
print(f"   • Elbow method suggests: k={optimal_k_elbow}")
print(f"   • Silhouette method suggests: k={optimal_k_silhouette}")

# Choose optimal k (you can modify this logic)
if optimal_k_elbow == optimal_k_silhouette:
    optimal_k = optimal_k_elbow
    print(f"   ✅ Both methods agree on k={optimal_k}")
elif abs(optimal_k_elbow - optimal_k_silhouette) <= 2:
    # If they're close, choose the one with better silhouette
    optimal_k = optimal_k_silhouette
    print(f"   ⚖️ Methods are close, choosing k={optimal_k} (better silhouette)")
else:
    # Default to a reasonable value
    optimal_k = 4
    print(f"   ⚠️ Methods disagree significantly, choosing k={optimal_k} (balanced choice)")

print(f"\n🎯 FINAL DECISION: Optimal number of clusters = {optimal_k}")
print(f"   Reason: {'Clear elbow point at k=' + str(optimal_k_elbow) if optimal_k == optimal_k_elbow else 'Highest silhouette score at k=' + str(optimal_k_silhouette)}")

# Save optimal k for later use
with open('clustering_results/optimal_k.txt', 'w') as f:
    f.write(f"Optimal number of clusters: {optimal_k}\n")
    f.write(f"Selected based on: {'Elbow method' if optimal_k == optimal_k_elbow else 'Silhouette method'}\n")
    f.write(f"Inertia at k={optimal_k}: {inertia_values[optimal_k-2]:,.0f}\n")
    f.write(f"Silhouette score at k={optimal_k}: {silhouette_scores[optimal_k-2]:.3f}\n")

print("✅ Optimal k saved to 'clustering_results/optimal_k.txt'")

print("\n" + "="*60)
print("STEP 5: FINAL CLUSTERING WITH OPTIMAL K")
print("="*60)

# Get the final model with optimal k
final_model = models[optimal_k]
labels = final_model.labels_

# Add cluster labels to customer data
customer_data['Cluster'] = labels
customer_data['Cluster_Name'] = customer_data['Cluster'].apply(lambda x: f'Cluster_{x+1}')

print(f"\n✅ Final clustering completed with k={optimal_k}")
print(f"   Cluster distribution:")

# Display cluster sizes
cluster_counts = customer_data['Cluster'].value_counts().sort_index()
for cluster, count in cluster_counts.items():
    percentage = count / len(customer_data) * 100
    print(f"   Cluster {cluster}: {count:,} customers ({percentage:.1f}%)")

# Save clustered data
customer_data.to_csv('clustering_results/customers_clustered.csv', index=False)
print("\n✅ Clustered customer data saved to 'clustering_results/customers_clustered.csv'")

print("\n" + "="*60)
print("STEP 6: PCA 2D VISUALIZATION")
print("="*60)

print("\n🔍 Performing PCA for 2D visualization...")

# Apply PCA to reduce to 2 dimensions
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# Add PCA components to customer data
customer_data['PCA_1'] = X_pca[:, 0]
customer_data['PCA_2'] = X_pca[:, 1]

print(f"✅ PCA completed:")
print(f"   Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"   Total variance explained: {sum(pca.explained_variance_ratio_):.2%}")

# Create the PCA visualization
plt.figure(figsize=(14, 10))

# Create a scatter plot with cluster colors
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                     c=customer_data['Cluster'], 
                     cmap='tab20',
                     s=50, 
                     alpha=0.6, 
                     edgecolors='w', 
                     linewidth=0.5)

# Add centroids
centroids_pca = pca.transform(final_model.cluster_centers_)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
           marker='X', s=300, c='red', edgecolors='black',
           linewidth=2, label='Cluster Centroids')

# Add labels and title
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
plt.title(f'Customer Segments Visualization (PCA 2D)\n{optimal_k} Clusters Identified', 
          fontsize=16, fontweight='bold')

# Add legend
legend1 = plt.legend(*scatter.legend_elements(), 
                    title="Clusters", 
                    loc="upper right",
                    bbox_to_anchor=(1.15, 1))
plt.gca().add_artist(legend1)
plt.legend(loc="upper left")

# Add grid
plt.grid(True, alpha=0.3)

# Add explanatory text
plt.figtext(0.02, 0.02, 
           f"Note: PCA reduces {X_scaled.shape[1]} features to 2 dimensions for visualization.\n"
           f"Total variance explained: {sum(pca.explained_variance_ratio_):.1%}",
           fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('clustering_results/pca_2d_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ PCA 2D visualization saved to 'clustering_results/pca_2d_visualization.png'")

# Additional: 3D visualization if you want (optional)
print("\n🔄 Creating 3D visualization (optional)...")
try:
    from mpl_toolkits.mplot3d import Axes3D
    
    # Apply PCA to 3 components
    pca_3d = PCA(n_components=3, random_state=42)
    X_pca_3d = pca_3d.fit_transform(X_scaled)
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2],
                        c=customer_data['Cluster'], 
                        cmap='tab20',
                        s=50, 
                        alpha=0.6, 
                        edgecolors='w', 
                        linewidth=0.5)
    
    ax.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]:.1%})')
    ax.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]:.1%})')
    ax.set_title('Customer Segments (PCA 3D)', fontsize=14, fontweight='bold')
    
    plt.legend(*scatter.legend_elements(), title="Clusters")
    plt.savefig('clustering_results/pca_3d_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ 3D visualization saved")
except ImportError:
    print("⚠️ 3D visualization skipped (mpl_toolkits not available)")
except Exception as e:
    print(f"⚠️ 3D visualization failed: {e}")

print("\n" + "="*60)
print("STEP 7: CLUSTER PROFILE SUMMARY")
print("="*60)

print("\n🔍 Analyzing cluster characteristics...")

# Calculate mean values for each cluster
cluster_profiles = customer_data.groupby('Cluster')[available_features].mean()

# Calculate additional statistics
cluster_sizes = customer_data['Cluster'].value_counts().sort_index()
cluster_percentages = (cluster_sizes / len(customer_data) * 100).round(1)

# Create comprehensive profile
print(f"\n📊 CLUSTER PROFILES (k={optimal_k})")
print("-" * 60)

# Define feature importance for naming clusters
feature_importance = {
    'Loyalty_Index_Normalized': 'Loyalty',
    'Recency_Score': 'Recency',
    'Engagement_Score': 'Engagement',
    'Total_Revenue': 'Revenue',
    'Order_Frequency': 'Frequency',
    'Average_Order_Value': 'AOV'
}

# Analyze each cluster
cluster_names = []
cluster_descriptions = []

for cluster_id in sorted(cluster_profiles.index):
    profile = cluster_profiles.loc[cluster_id]
    
    print(f"\n🧩 CLUSTER {cluster_id}:")
    print(f"   Size: {cluster_sizes[cluster_id]:,} customers ({cluster_percentages[cluster_id]}%)")
    
    # Find top characteristics
    top_features = profile.nlargest(3)
    bottom_features = profile.nsmallest(2)
    
    print(f"\n   📈 TOP CHARACTERISTICS:")
    for feature, value in top_features.items():
        feature_name = feature_importance.get(feature, feature)
        print(f"   • {feature_name}: {value:.2f} (above average)")
    
    print(f"\n   📉 LOWEST CHARACTERISTICS:")
    for feature, value in bottom_features.items():
        feature_name = feature_importance.get(feature, feature)
        print(f"   • {feature_name}: {value:.2f} (below average)")
    
    # Generate cluster name based on characteristics
    if profile['Loyalty_Index_Normalized'] > 60 and profile['Total_Revenue'] > cluster_profiles['Total_Revenue'].mean():
        cluster_name = "High-Value Loyalists"
    elif profile['Recency_Score'] > 70 and profile['Order_Frequency'] > 2:
        cluster_name = "Active Regulars"
    elif profile['Average_Order_Value'] > cluster_profiles['Average_Order_Value'].mean():
        cluster_name = "Big Spenders"
    elif profile['Engagement_Score'] < 30:
        cluster_name = "At-Risk Customers"
    elif profile['Order_Frequency'] == 1:
        cluster_name = "One-Time Buyers"
    else:
        cluster_name = "Standard Customers"
    
    cluster_names.append(cluster_name)
    
    # Create description
    description = f"Cluster {cluster_id} ({cluster_name}): "
    if profile['Loyalty_Index_Normalized'] > cluster_profiles['Loyalty_Index_Normalized'].mean():
        description += "Loyal customers who "
    else:
        description += "Customers who "
    
    if profile['Total_Revenue'] > cluster_profiles['Total_Revenue'].mean():
        description += "generate high revenue"
    else:
        description += "generate moderate revenue"
    
    if profile['Recency_Score'] > cluster_profiles['Recency_Score'].mean():
        description += ", purchase recently"
    else:
        description += ", haven't purchased recently"
    
    cluster_descriptions.append(description)
    
    print(f"\n   🏷️  Suggested Name: {cluster_name}")
    print(f"   📝 Description: {description}")

# Create a summary table
print("\n" + "="*80)
print("SUMMARY TABLE: CLUSTER CHARACTERISTICS (Normalized 0-100 where applicable)")
print("="*80)

summary_table = pd.DataFrame()

for feature in available_features:
    if feature in ['Loyalty_Index_Normalized', 'Recency_Score', 'Engagement_Score']:
        # Already normalized 0-100
        summary_table[feature] = cluster_profiles[feature].round(1)
    else:
        # Normalize other features for comparison
        min_val = cluster_profiles[feature].min()
        max_val = cluster_profiles[feature].max()
        if max_val > min_val:
            normalized = (cluster_profiles[feature] - min_val) / (max_val - min_val) * 100
            summary_table[feature] = normalized.round(1)
        else:
            summary_table[feature] = 50.0  # Default if all same

# Add cluster names and sizes
summary_table['Cluster_Name'] = cluster_names
summary_table['Size'] = cluster_sizes.values
summary_table['Percentage'] = cluster_percentages.values

print(summary_table)

# Save cluster profiles
summary_table.to_csv('clustering_results/cluster_profiles_summary.csv', index=True)
print("\n✅ Cluster profiles saved to 'clustering_results/cluster_profiles_summary.csv'")

# Create a radar chart for cluster comparison
print("\n📈 Creating radar chart for cluster comparison...")

try:
    # Prepare data for radar chart
    features_for_radar = ['Loyalty_Index_Normalized', 'Recency_Score', 'Engagement_Score', 
                          'Total_Revenue', 'Order_Frequency']
    
    # Filter to available features
    features_for_radar = [f for f in features_for_radar if f in available_features]
    
    if len(features_for_radar) >= 3:
        from math import pi
        
        # Normalize all features to same scale (0-100)
        radar_data = pd.DataFrame()
        for feature in features_for_radar:
            min_val = cluster_profiles[feature].min()
            max_val = cluster_profiles[feature].max()
            if max_val > min_val:
                radar_data[feature] = (cluster_profiles[feature] - min_val) / (max_val - min_val) * 100
            else:
                radar_data[feature] = 50
        
        # Number of variables
        categories = list(radar_data.columns)
        N = len(categories)
        
        # Create radar chart
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Compute angle for each axis
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]  # Close the loop
        
        # Plot each cluster
        for idx, cluster_id in enumerate(radar_data.index):
            values = radar_data.loc[cluster_id].values.tolist()
            values += values[:1]  # Close the loop
            
            ax.plot(angles, values, linewidth=2, linestyle='solid', 
                   label=f'Cluster {cluster_id} ({cluster_names[idx]})')
            ax.fill(angles, values, alpha=0.1)
        
        # Add labels
        plt.xticks(angles[:-1], categories, size=12)
        ax.set_rlabel_position(0)
        plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="grey", size=10)
        plt.ylim(0, 100)
        
        # Add title and legend
        plt.title('Cluster Comparison Radar Chart', size=16, fontweight='bold', y=1.1)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig('clustering_results/cluster_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Radar chart saved")
    else:
        print("⚠️ Not enough features for radar chart")
except Exception as e:
    print(f"⚠️ Radar chart creation failed: {e}")

print("\n" + "="*60)
print("STEP 8: BUSINESS RECOMMENDATIONS")
print("="*60)

print("\n💡 BUSINESS RECOMMENDATIONS BY CLUSTER:")
print("-" * 50)

# Generate actionable recommendations for each cluster
recommendations = []

for cluster_id in sorted(cluster_profiles.index):
    profile = cluster_profiles.loc[cluster_id]
    cluster_name = cluster_names[cluster_id]
    
    print(f"\n🎯 {cluster_name} (Cluster {cluster_id}):")
    
    # Generate recommendations based on characteristics
    cluster_recs = []
    
    # Recommendation based on loyalty
    if profile['Loyalty_Index_Normalized'] > 70:
        cluster_recs.append("Implement VIP loyalty program with exclusive benefits")
    elif profile['Loyalty_Index_Normalized'] < 30:
        cluster_recs.append("Create win-back campaign with special offers")
    
    # Recommendation based on recency
    if profile['Recency_Score'] < 30:
        cluster_recs.append("Send re-engagement emails with personalized offers")
    elif profile['Recency_Score'] > 80:
        cluster_recs.append("Encourage repeat purchase with loyalty points")
    
    # Recommendation based on revenue
    if profile['Total_Revenue'] > cluster_profiles['Total_Revenue'].quantile(0.75):
        cluster_recs.append("Assign dedicated account manager for personalized service")
    elif profile['Total_Revenue'] < cluster_profiles['Total_Revenue'].quantile(0.25):
        cluster_recs.append("Introduce entry-level products to increase engagement")
    
    # Recommendation based on frequency
    if profile['Order_Frequency'] > 3:
        cluster_recs.append("Offer subscription model for regular purchases")
    elif profile['Order_Frequency'] == 1:
        cluster_recs.append("Send follow-up offer for second purchase discount")
    
    # Print recommendations
    for i, rec in enumerate(cluster_recs, 1):
        print(f"   {i}. {rec}")
    
    recommendations.append({
        'cluster': cluster_id,
        'name': cluster_name,
        'size': cluster_sizes[cluster_id],
        'percentage': cluster_percentages[cluster_id],
        'recommendations': cluster_recs
    })

# Create final report
print("\n" + "="*60)
print("FINAL CLUSTERING ANALYSIS REPORT")
print("="*60)

with open('clustering_results/final_clustering_report.txt', 'w') as f:
    f.write("CUSTOMER SEGMENTATION ANALYSIS REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("EXECUTIVE SUMMARY:\n")
    f.write("-" * 30 + "\n")
    f.write(f"• Total customers analyzed: {len(customer_data):,}\n")
    f.write(f"• Optimal number of segments: {optimal_k}\n")
    f.write(f"• Segmentation method: K-Means clustering\n")
    f.write(f"• Key features used: {', '.join(available_features[:3])}...\n\n")
    
    f.write("SEGMENT OVERVIEW:\n")
    f.write("-" * 30 + "\n")
    for rec in recommendations:
        f.write(f"\n{rec['name']} (Cluster {rec['cluster']}):\n")
        f.write(f"  Size: {rec['size']:,} customers ({rec['percentage']}%)\n")
        f.write(f"  Key Recommendations:\n")
        for i, rec_text in enumerate(rec['recommendations'], 1):
            f.write(f"    {i}. {rec_text}\n")
    
    f.write("\n\nNEXT STEPS:\n")
    f.write("-" * 30 + "\n")
    f.write("1. Implement targeted marketing campaigns for each segment\n")
    f.write("2. Monitor segment migration over time\n")
    f.write("3. Refine segments with additional behavioral data\n")
    f.write("4. Test segment-specific pricing strategies\n")
    f.write("5. Integrate segmentation into CRM system\n")

print("✅ Final report saved to 'clustering_results/final_clustering_report.txt'")

print("\n" + "="*60)
print("SUMMARY: FILES CREATED")
print("="*60)

print("""
📁 CLUSTERING_RESULTS FOLDER CONTAINS:
   1. elbow_plot.png                 - Elbow method and silhouette analysis
   2. optimal_k.txt                  - Documentation of optimal k selection
   3. customers_clustered.csv        - Customer data with cluster assignments
   4. pca_2d_visualization.png       - 2D visualization of clusters
   5. pca_3d_visualization.png       - 3D visualization (if created)
   6. cluster_profiles_summary.csv   - Detailed cluster characteristics
   7. cluster_radar_chart.png        - Radar chart comparing clusters
   8. final_clustering_report.txt    - Complete analysis report

📊 KEY INSIGHTS:
   • Customers segmented into {optimal_k} meaningful groups
   • Each segment has distinct characteristics and behaviors
   • Business recommendations provided for each segment
   • Visualizations help understand cluster relationships

🎯 NEXT STEPS FOR YOUR BUSINESS:
   1. Review cluster profiles and business recommendations
   2. Design targeted marketing strategies for each segment
   3. Monitor customer migration between segments
   4. Measure ROI of segment-specific campaigns
   5. Refine segmentation with new data

⏱️  TIME TO COMPLETE: Approximately 2-5 minutes depending on data size
""")

print("="*60)
print("🎉 PART D: CLUSTERING MODELING COMPLETED!")
print("="*60)