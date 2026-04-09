import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------
# ⚙️ CONFIGURATION
# ---------------------------------------------------------
@dataclass
class AnalyzerConfig:
    """Configuration settings for the Data Analyzer."""
    input_file: str
    output_dir: Path = Path("plots")
    plot_style: str = "whitegrid"
    color_palette: str = "husl"
    dpi: int = 300
    features_to_correlate: List[str] = field(
        default_factory=lambda: ['SR-B', 'AVE', 'SIXERS', 'SOLD PRICE']
    )


# ---------------------------------------------------------
# 🚀 CORE ANALYZER CLASS
# ---------------------------------------------------------
class CricketDataAnalyzer:
    """Advanced EDA Pipeline for Cricket Auction Data."""

    def __init__(self, config: AnalyzerConfig):
        self.config = config
        self.df: Optional[pd.DataFrame] = None
        self._setup_environment()

    def _setup_environment(self) -> None:
        """Configures logging, styling, and directories."""
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        self.logger = logging.getLogger(__name__)
        
        sns.set_style(self.config.plot_style)
        sns.set_palette(self.config.color_palette)
        
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Output directory ready: {self.config.output_dir.resolve()}")

    def load_data(self) -> None:
        """Loads dataset with robust error handling."""
        file_path = Path(self.config.input_file)
        if not file_path.exists():
            self.logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"Missing file: {file_path}")

        try:
            self.df = pd.read_csv(file_path)
            self.logger.info(f"Dataset loaded successfully ✅ Shape: {self.df.shape}")
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            raise

    def inspect_data(self) -> None:
        """Logs basic statistical insights and missing values."""
        if self.df is None:
            return

        self.logger.info("--- Data Inspection ---")
        self.logger.info(f"\nMissing Values:\n{self.df.isnull().sum()[self.df.isnull().sum() > 0]}")
        self.logger.info(f"\nStatistical Summary:\n{self.df.describe().T}")

    def preprocess(self) -> None:
        """Applies data cleaning and creates new engineered features."""
        self.logger.info("Starting preprocessing phase...")
        
        # Use pandas method chaining and .assign() for clean functional mutations
        columns_to_drop = [col for col in ['Sl.NO.', 'Unnamed: 0'] if col in self.df.columns]
        
        self.df = (
            self.df.drop(columns=columns_to_drop)
                   .assign(Premium=lambda x: x['SOLD PRICE'] - x['BASE PRICE'])
        )

    def _save_plot(self, fig: plt.Figure, filename: str) -> None:
        """Internal helper to save plots cleanly."""
        file_path = self.config.output_dir / filename
        fig.savefig(file_path, bbox_inches='tight', dpi=self.config.dpi)
        plt.close(fig)
        self.logger.info(f"Saved visualization: {filename} 📊")

    def generate_visualizations(self) -> None:
        """Orchestrates the creation and saving of all analytical plots."""
        self.logger.info("Generating advanced visualizations...")

        self._plot_age_price_bar()
        self._plot_age_role_grouped()
        self._plot_price_distribution()
        self._plot_captaincy_kde()
        self._plot_role_boxplot()
        self._plot_batsman_regression()
        self._plot_pairplot()
        self._plot_masked_heatmap()

    # --- Individual Plotting Methods ---

    def _plot_age_price_bar(self) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x='AGE', y='SOLD PRICE', data=self.df, ax=ax, errorbar=None)
        ax.set_title("Average Sold Price by Age Bracket", weight='bold')
        self._save_plot(fig, "01_avg_price_age.png")

    def _plot_age_role_grouped(self) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            x='AGE', y='SOLD PRICE', hue='PLAYING ROLE', 
            data=self.df, ax=ax, errorbar=None
        )
        ax.set_title("Sold Price Segmentation: Age vs. Role", weight='bold')
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))
        self._save_plot(fig, "02_age_role.png")

    def _plot_price_distribution(self) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(self.df['SOLD PRICE'], bins=30, kde=True, ax=ax, color='teal')
        ax.set_title("Distribution of Auction Sold Prices", weight='bold')
        self._save_plot(fig, "03_price_distribution.png")

    def _plot_captaincy_kde(self) -> None:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.kdeplot(
            data=self.df, x='SOLD PRICE', hue='CAPTAINCY EXP', 
            fill=True, common_norm=False, palette="crest", alpha=0.5, ax=ax
        )
        ax.set_title("Density Estimation: Impact of Captaincy Experience", weight='bold')
        self._save_plot(fig, "04_captaincy_kde.png")

    def _plot_role_boxplot(self) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(x='PLAYING ROLE', y='SOLD PRICE', data=self.df, ax=ax)
        sns.stripplot(x='PLAYING ROLE', y='SOLD PRICE', data=self.df, 
                      color=".3", alpha=0.4, size=4, ax=ax) # Adds underlying data points
        ax.set_title("Price Variance Across Playing Roles", weight='bold')
        self._save_plot(fig, "05_role_boxplot.png")

    def _plot_batsman_regression(self) -> None:
        batsmen_df = self.df[self.df['PLAYING ROLE'] == 'Batsman']
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.regplot(
            x='SIXERS', y='SOLD PRICE', data=batsmen_df, 
            ax=ax, scatter_kws={'alpha':0.6}, line_kws={'color': 'red'}
        )
        ax.set_title("Regression: Sixers vs. Sold Price (Batsmen)", weight='bold')
        self._save_plot(fig, "06_batsman_regression.png")

    def _plot_pairplot(self) -> None:
        pairplot = sns.pairplot(
            self.df[self.config.features_to_correlate], 
            diag_kind="kde", corner=True
        )
        pairplot.fig.suptitle("Pairwise Feature Relationships", y=1.02, weight='bold')
        self._save_plot(pairplot.fig, "07_feature_pairplot.png")

    def _plot_masked_heatmap(self) -> None:
        corr_matrix = self.df[self.config.features_to_correlate].corr()
        
        # Generate a mask for the upper triangle for a cleaner look
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            corr_matrix, mask=mask, annot=True, fmt=".2f", 
            cmap="coolwarm", vmin=-1, vmax=1, center=0, 
            square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax
        )
        ax.set_title("Feature Correlation Matrix", weight='bold')
        self._save_plot(fig, "08_masked_heatmap.png")

    def run_pipeline(self) -> None:
        """Executes the full analytical workflow."""
        self.logger.info("🚀 Initiating Analysis Pipeline...")
        self.load_data()
        self.inspect_data()
        self.preprocess()
        self.generate_visualizations()
        self.logger.info("🎉 Pipeline completed successfully!")


# ---------------------------------------------------------
# ▶️ EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":
    # Define configuration
    config = AnalyzerConfig(
        input_file="YOUR_FILE_PATH_HERE.csv",
        output_dir=Path("advanced_plots")
    )
    
    # Initialize and run
    analyzer = CricketDataAnalyzer(config)
    analyzer.run_pipeline()
