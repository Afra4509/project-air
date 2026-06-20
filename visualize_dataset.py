import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def main():
    print("Loading clean dataset...")
    if not os.path.exists("clean_dataset.csv"):
        print("Error: clean_dataset.csv not found. Please run the processing pipeline first.")
        return
        
    df = pd.read_csv("clean_dataset.csv")
    
    # Create directory for visuals
    os.makedirs("visuals", exist_ok=True)
    
    # Set seaborn style
    sns.set_theme(style="whitegrid", palette="muted")
    
    # 1. Correlation Heatmap
    print("Generating Correlation Heatmap...")
    plt.figure(figsize=(12, 10))
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64', 'bool'])
    corr = numeric_df.corr()
    
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, 
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.title("Feature Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.savefig("visuals/1_correlation_heatmap.png", dpi=300)
    plt.close()
    
    # 2. Pairplot by Classification
    print("Generating Pairplot (this might take a minute)...")
    # Select key original features and classification for pairplot to keep it readable
    pairplot_cols = ['ph_original', 'turbidity_ntu_original', 'tds_ppm_original', 'temperature_c_original', 'classification']
    
    if all(col in df.columns for col in pairplot_cols):
        plot_df = df[pairplot_cols].sample(min(1000, len(df))) # Sample to speed up plotting
        pair_plot = sns.pairplot(plot_df, hue="classification", 
                                 palette={"Excellent":"#2ecc71", "Good":"#3498db", 
                                          "Fair":"#f1c40f", "Poor":"#e67e22", "Dangerous":"#e74c3c"},
                                 plot_kws={'alpha': 0.6})
        pair_plot.fig.suptitle("Pairplot of Key Water Quality Parameters", y=1.02, fontsize=16)
        plt.savefig("visuals/2_pairplot_classification.png", dpi=300)
        plt.close()
        
    # 3. Distribution of Water Quality Index by Classification
    print("Generating WQI Distribution Boxplot...")
    if 'water_quality_index' in df.columns:
        plt.figure(figsize=(10, 6))
        order = ["Dangerous", "Poor", "Fair", "Good", "Excellent"]
        sns.boxplot(x="classification", y="water_quality_index", data=df, order=order, palette="viridis")
        sns.stripplot(x="classification", y="water_quality_index", data=df, order=order, color="black", alpha=0.1, size=2)
        plt.title("Water Quality Index (WQI) by Classification", fontsize=16)
        plt.xlabel("Classification")
        plt.ylabel("Water Quality Index")
        plt.tight_layout()
        plt.savefig("visuals/3_wqi_boxplot.png", dpi=300)
        plt.close()

    # 4. Linear Regression Plot (Turbidity vs Clarity Score)
    print("Generating Regression Plot...")
    if 'turbidity_ntu_original' in df.columns and 'clarity_score' in df.columns:
        plt.figure(figsize=(10, 6))
        sns.regplot(x="turbidity_ntu_original", y="clarity_score", data=df, 
                    scatter_kws={'alpha':0.3, 'color': '#3498db'}, line_kws={'color': '#e74c3c'})
        plt.title("Linear Regression: Turbidity vs Clarity Score", fontsize=16)
        plt.xlabel("Turbidity (NTU)")
        plt.ylabel("Clarity Score (0-100)")
        plt.tight_layout()
        plt.savefig("visuals/4_regression_turbidity_clarity.png", dpi=300)
        plt.close()

    # 5. Class Distribution Bar Chart
    print("Generating Class Distribution Plot...")
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x="classification", data=df, 
                       order=["Excellent", "Good", "Fair", "Poor", "Dangerous"],
                       palette="Set2")
    plt.title("Balanced Class Distribution", fontsize=16)
    plt.xlabel("Classification")
    plt.ylabel("Count")
    # Add count labels
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig("visuals/5_class_distribution.png", dpi=300)
    plt.close()

    print("\nSuccess! All visuals have been saved in the 'visuals/' folder:")
    print("- visuals/1_correlation_heatmap.png")
    print("- visuals/2_pairplot_classification.png")
    print("- visuals/3_wqi_boxplot.png")
    print("- visuals/4_regression_turbidity_clarity.png")
    print("- visuals/5_class_distribution.png")

if __name__ == "__main__":
    main()
