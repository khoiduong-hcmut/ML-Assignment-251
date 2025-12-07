import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os
from .config import REPORTS_DIR

def perform_eda(df):
    print("--- Performing EDA & Saving Report ---")
    report_path = os.path.join(REPORTS_DIR, 'eda_report.pdf')
    
    with PdfPages(report_path) as pdf:
        # 1. Target Distribution
        plt.figure(figsize=(8, 5))
        sns.countplot(x='is_successful', hue='is_successful', legend=False, data=df, palette='viridis')
        plt.title('Distribution of Target (Success vs Non-Success)')
        pdf.savefig()  # Save chart to PDF
        plt.close()

        # 2. Missing Values
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            plt.figure(figsize=(10, 5))
            missing.plot(kind='bar', color='salmon')
            plt.title('Missing Values Count')
            plt.tight_layout()
            pdf.savefig()
            plt.close()

        # 3. Numerical Distributions
        num_cols = ['startYear', 'runtimeMinutes', 'averageRating', 'numVotes']
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for i, col in enumerate(num_cols):
            sns.boxplot(x='is_successful', y=col, hue='is_successful', legend=False, data=df, ax=axes[i//2, i%2], palette='Set2')
            axes[i//2, i%2].set_title(f'{col} Distribution by Target')
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 4. Correlation Matrix
        plt.figure(figsize=(10, 8))
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Feature Correlation Matrix')
        pdf.savefig()
        plt.close()
    
    print(f"EDA Report saved to: {report_path}")