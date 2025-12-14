# ============================================
# PART B: EXPLORATORY DATA ANALYSIS (OPTIMIZED)
# ============================================

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CRITICAL: PREVENT PLOTS FROM OPENING
# ============================================
import matplotlib
matplotlib.use('Agg')  # Run matplotlib in background mode
plt.ioff()  # Turn off interactive mode

# Set up visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

print("="*60)
print("PART B: EXPLORATORY DATA ANALYSIS (OPTIMIZED)")
print("="*60)

# Load data efficiently
print("\n📂 Loading data...")
try:
    df = pd.read_csv('encoded_ecommerce_data.csv', low_memory=False)
    print(f"✅ Data loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns")
except:
    print("❌ Data not found. Running Part A first...")
    exit()

# ============================================
# 1. DESCRIPTIVE STATISTICS (FAST)
# ============================================
print("\n\n📊 STEP 1: DESCRIPTIVE STATISTICS (BATCH PROCESSING)")
print("-" * 50)

# Identify numeric columns efficiently
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Get descriptive stats for ALL numeric columns at once
print("\nComputing statistics for all numeric columns...")
desc_stats = df[numeric_cols].describe().T
desc_stats['skewness'] = df[numeric_cols].skew()
desc_stats['kurtosis'] = df[numeric_cols].kurtosis()

# Save to CSV
desc_stats.to_csv('descriptive_statistics_all.csv')
print(f"✅ Saved statistics for {len(numeric_cols)} columns")

# Show summary of key columns
key_columns = ['Purchase_Value', 'Item Price', 'Total Price', 'Quantity', 'Order_Frequency']
available_keys = [col for col in key_columns if col in df.columns]

print(f"\n📋 Key Columns Summary:")
for col in available_keys[:5]:  # Limit to 5 for brevity
    print(f"\n{col}:")
    print(f"  Mean: {df[col].mean():,.2f}")
    print(f"  Median: {df[col].median():,.2f}")
    print(f"  Std Dev: {df[col].std():,.2f}")
    print(f"  Range: {df[col].min():,.2f} to {df[col].max():,.2f}")

# ============================================
# 2. EFFICIENT VISUALIZATION FUNCTION
# ============================================
print("\n\n📈 STEP 2: EFFICIENT VISUALIZATION GENERATION")
print("-" * 50)

def create_visualizations_batch(features_list, data, max_features=5):
    """
    Create all visualizations in batch without displaying
    """
    import os
    
    # Create directory if it doesn't exist
    if not os.path.exists('visualizations'):
        os.makedirs('visualizations')
    
    results = []
    
    # Limit number of features to avoid too many plots
    features_to_plot = features_list[:max_features]
    
    print(f"\n📊 Creating visualizations for {len(features_to_plot)} features...")
    
    for i, feature in enumerate(features_to_plot, 1):
        if feature not in data.columns:
            continue
            
        print(f"  [{i}/{len(features_to_plot)}] Processing: {feature}")
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # --- Histogram ---
        n, bins, patches = ax1.hist(data[feature].dropna(), bins=30, 
                                   color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(data[feature].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {data[feature].mean():,.2f}')
        ax1.axvline(data[feature].median(), color='green', linestyle='--', 
                   linewidth=2, label=f'Median: {data[feature].median():,.2f}')
        ax1.set_title(f'Histogram of {feature}', fontsize=14, fontweight='bold')
        ax1.set_xlabel(feature)
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # --- Boxplot ---
        boxplot = ax2.boxplot(data[feature].dropna(), vert=False, patch_artist=True)
        boxplot['boxes'][0].set_facecolor('lightgreen')
        ax2.set_title(f'Boxplot of {feature}', fontsize=14, fontweight='bold')
        ax2.set_xlabel(feature)
        
        # Add statistics
        stats_text = f"""Statistics:
        Min: {data[feature].min():,.2f}
        Q1: {data[feature].quantile(0.25):,.2f}
        Median: {data[feature].median():,.2f}
        Q3: {data[feature].quantile(0.75):,.2f}
        Max: {data[feature].max():,.2f}"""
        
        ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
                fontsize=9, verticalalignment='top', 
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # Save and close
        fig.savefig(f'visualizations/{feature}_hist_box.png', dpi=150, bbox_inches='tight')
        plt.close(fig)  # CRITICAL: Close to free memory
        
        # Collect statistics
        results.append({
            'feature': feature,
            'mean': data[feature].mean(),
            'median': data[feature].median(),
            'std': data[feature].std(),
            'skewness': data[feature].skew(),
            'has_outliers': (data[feature].max() > data[feature].quantile(0.75) + 1.5*(data[feature].quantile(0.75) - data[feature].quantile(0.25)))
        })
    
    return results

# Run batch visualization
print("\n🚀 Creating visualizations in batch mode (no display)...")
visualization_results = create_visualizations_batch(available_keys, df, max_features=5)

print("\n✅ Visualizations saved to 'visualizations/' folder")

# ============================================
# 3. CORRELATION HEATMAP (FAST)
# ============================================
print("\n\n🔗 STEP 3: CORRELATION ANALYSIS (OPTIMIZED)")
print("-" * 50)

# Select only key numeric columns for correlation
correlation_cols = [col for col in available_keys if col in df.columns]

if len(correlation_cols) > 1:
    print(f"\nCalculating correlations for {len(correlation_cols)} features...")
    
    # Calculate correlation matrix
    corr_matrix = df[correlation_cols].corr()
    
    # Save to CSV
    corr_matrix.to_csv('visualizations/correlation_matrix_key_features.csv')
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use seaborn for better heatmap
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    
    ax.set_title('Correlation Heatmap of Key Features', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    fig.savefig('visualizations/correlation_heatmap_key.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("✅ Correlation heatmap saved")
    
    # Quick interpretation
    print("\n🔍 Quick Correlation Insights:")
    strong_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr = corr_matrix.iloc[i, j]
            if abs(corr) > 0.7:
                strong_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr))
    
    if strong_pairs:
        for col1, col2, corr in strong_pairs:
            print(f"  • {col1} ↔ {col2}: {corr:.3f} (STRONG)")
    else:
        print("  No very strong correlations found")
else:
    print("⚠️ Not enough columns for correlation analysis")

# ============================================
# 4. QUICK INTERPRETATION (NO VISUALIZATION)
# ============================================
print("\n\n🔎 STEP 4: AUTOMATED INTERPRETATION")
print("-" * 50)

def generate_quick_insights(data, features):
    """Generate insights without creating plots"""
    
    insights = []
    
    for feature in features[:3]:  # Limit to 3 features
        if feature not in data.columns:
            continue
            
        # Basic statistics
        mean_val = data[feature].mean()
        median_val = data[feature].median()
        skew_val = data[feature].skew()
        zero_pct = (data[feature] == 0).mean() * 100
        
        # Create insight
        insight = f"\n📊 {feature}:"
        
        # Skewness insight
        if abs(skew_val) > 1:
            if skew_val > 0:
                insight += f"\n  • Highly right-skewed (skewness: {skew_val:.2f})"
                insight += "\n  → Mean > Median, many low values with few high outliers"
            else:
                insight += f"\n  • Highly left-skewed (skewness: {skew_val:.2f})"
                insight += "\n  → Median > Mean, distribution shifted left"
        else:
            insight += f"\n  • Approximately symmetric (skewness: {skew_val:.2f})"
        
        # Zero values insight
        if zero_pct > 10:
            insight += f"\n  • ⚠️ High zero values: {zero_pct:.1f}%"
            insight += "\n  → Possible data quality issue or many free items"
        
        # Range insight
        range_val = data[feature].max() - data[feature].min()
        if range_val > 100 * median_val:  # Extreme range
            insight += f"\n  • Extreme range: {data[feature].min():,.2f} to {data[feature].max():,.2f}"
            insight += "\n  → Consider log transformation for analysis"
        
        insights.append(insight)
    
    return insights

# Generate insights
print("\nGenerating automated insights...")
insights = generate_quick_insights(df, available_keys)

for insight in insights:
    print(insight)

# ============================================
# 5. SUMMARY REPORT (FAST)
# ============================================
print("\n\n📄 CREATING SUMMARY REPORT")
print("-" * 50)

# Create a simple text report
report_lines = [
    "EXPLORATORY DATA ANALYSIS - SUMMARY REPORT",
    "="*60,
    f"\nDataset: {df.shape[0]:,} rows × {df.shape[1]:,} columns",
    f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "\nKEY FINDINGS:",
    "-"*30,
]

# Add key statistics
for feature in available_keys[:3]:
    if feature in df.columns:
        report_lines.append(f"\n{feature}:")
        report_lines.append(f"  • Mean: {df[feature].mean():,.2f}")
        report_lines.append(f"  • Median: {df[feature].median():,.2f}")
        report_lines.append(f"  • Std Dev: {df[feature].std():,.2f}")
        report_lines.append(f"  • Skewness: {df[feature].skew():.2f}")

# Add recommendations
report_lines.extend([
    "\nRECOMMENDATIONS:",
    "-"*30,
    "1. Check for outliers in high-value transactions",
    "2. Consider log transformation for skewed variables",
    "3. Investigate zero values in price columns",
    "4. Explore customer segments based on purchase behavior",
    "\nFILES CREATED:",
    "-"*30,
    "• descriptive_statistics_all.csv",
    "• visualizations/*.png (histograms & boxplots)",
    "• visualizations/correlation_heatmap_key.png",
    "• visualizations/correlation_matrix_key_features.csv"
])

# Save report
with open('eda_summary_report.txt', 'w') as f:
    f.write("\n".join(report_lines))

print("✅ Summary report saved as 'eda_summary_report.txt'")

# ============================================
# 6. TIME-SAVING TIPS & NEXT STEPS
# ============================================
print("\n\n⏱️ TIME-SAVING TIPS FOR FUTURE EDA")
print("-" * 50)

tips = [
    "💡 TIP 1: Use `.sample(10000)` on large datasets for quick EDA",
    "💡 TIP 2: Create visualizations in batch without displaying",
    "💡 TIP 3: Use `plt.close()` after saving each figure",
    "💡 TIP 4: Limit visualizations to key variables only",
    "💡 TIP 5: Use `low_memory=False` when reading CSV files",
    "💡 TIP 6: Parallelize calculations with `swifter` library",
    "💡 TIP 7: Cache intermediate results with `joblib`",
    "💡 TIP 8: Use `.describe()` on all columns at once"
]

for tip in tips:
    print(tip)

# ============================================
# FINAL OUTPUT
# ============================================
print("\n" + "="*60)
print("🎉 PART B COMPLETED!")
print("="*60)

print(f"""
📁 FILES CREATED:
   1. descriptive_statistics_all.csv
   2. visualizations/ (folder with all plots)
   3. correlation_heatmap_key.png
   4. eda_summary_report.txt

⏱️  TIME SAVED: 
   • No manual plot closing required
   • Batch processing of visualizations
   • Automated insight generation

🎯 NEXT STEPS:
   1. Open 'eda_summary_report.txt' for key findings
   2. Check 'visualizations/' folder for plots
   3. Proceed to Part C: Feature Engineering
""")