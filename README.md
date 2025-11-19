# IPL Auction Data Analysis

This project analyzes IPL auction data using Python, pandas, seaborn, and matplotlib. It generates multiple visualizations such as bar charts, KDE plots, boxplots, heatmaps, and more. All plots are automatically saved inside a **plots/** directory.

## 📌 Features

* Load and inspect IPL auction dataset
* Clean and preprocess columns
* Create a new **Premium** column comparing sold price and base price
* Group-based analysis on AGE and PLAYING ROLE
* Merge and compute price change based on role and age
* Generate a wide variety of charts (barplot, histogram, KDE, boxplot, scatter, heatmap, pairplot)
* Save plots as PNG inside the `plots/` folder

## 📂 Folder Structure

```
project/
│-- plots/               # All generated PNG plots will be saved here
│-- edaa_part_2.py   # Your Python script
│-- README.md
│-- dataset.csv
```

## 🚀 How to Run

This code is designed to run smoothly on **Google Colab** or **Jupyter Notebook**.
Make sure to update:

```python
file_path = r"enter your file location"
```

with the correct dataset location.

Then run the full script. All graphs will be available in the `plots/` folder.

## 🛠️ Requirements

Install necessary libraries:

```bash
pip install pandas matplotlib seaborn
```

## 📊 Output Graphs

The script will generate the following:

* Average Sold Price by Age
* Sold Price by Age & Playing Role
* Sold Price Distribution (Histogram)
* Price Density (KDE)
* Captaincy Experience vs Sold Price
* Sold Price by Playing Role (Boxplot)
* Sixers vs Sold Price (Regression)
* Pairplot of influencing features
* Correlation Heatmap

## ✨ Notes

* Ensure the dataset contains the required columns such as `SOLD PRICE`, `BASE PRICE`, `AGE`, `PLAYING ROLE`, etc.
* Some plots may take extra time due to seaborn pairplot.
* Works best in **Google Colab** or **Jupyter Notebook**.

Happy analyzing! 🏏📊
