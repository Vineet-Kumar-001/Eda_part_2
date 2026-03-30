import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 📁 Create folder for saving PNGs
# ---------------------------------------------------------
output_path = os.path.join(os.getcwd(), "plots")
os.makedirs(output_path, exist_ok=True)

# ---------------------------------------------------------
# 📌 Load dataset
# ---------------------------------------------------------
file_path = r"enter your file location "
ipl_auction_df = pd.read_csv(file_path)

# ---------------------------------------------------------
# 📌 Basic inspection
# ---------------------------------------------------------
print(ipl_auction_df.info())
print(ipl_auction_df.head())
print(ipl_auction_df.describe())
print(ipl_auction_df.isnull().sum())


# ---------------------------------------------------------
# 📌 Clean a column
# ---------------------------------------------------------
ipl_auction_df.drop('Sl.NO.', axis=1, inplace=True)

# ---------------------------------------------------------
# 📌 Create premium column
# ---------------------------------------------------------
ipl_auction_df['Premium'] = (
    ipl_auction_df['SOLD PRICE'] - ipl_auction_df['BASE PRICE']
)

# ---------------------------------------------------------
# 📌 Grouping
# ---------------------------------------------------------
Soldprice_by_age = (
    ipl_auction_df.groupby('AGE')['SOLD PRICE']
    .mean()
    .reset_index()
)

Soldprice_by_age_role = (
    ipl_auction_df.groupby(['AGE', 'PLAYING ROLE'])['SOLD PRICE']
    .mean()
    .reset_index()
)

# ---------------------------------------------------------
# 📌 Merge & compute change
# ---------------------------------------------------------
Soldprice_Comparison = Soldprice_by_age_role.merge(
    Soldprice_by_age, on='AGE', how='outer'
)
Soldprice_Comparison.rename(
    columns={
        'SOLD PRICE_x': 'SOLD_PRICE_AGE_ROLE',
        'SOLD PRICE_y': 'SOLD_PRICE_AGE'
    },
    inplace=True
)

Soldprice_Comparison['Change'] = (
    (Soldprice_Comparison['SOLD_PRICE_AGE_ROLE'] -
     Soldprice_Comparison['SOLD_PRICE_AGE']) /
    Soldprice_Comparison['SOLD_PRICE_AGE']
)

# ---------------------------------------------------------
# 🎨 PLOTS + saving as PNG
# ---------------------------------------------------------

# 1 — Barplot: Age vs Avg Sold Price
plt.figure(figsize=(8,5))
sns.barplot(x='AGE', y='SOLD PRICE', data=Soldprice_by_age)
plt.title("Average Sold Price by Age")
plt.savefig(os.path.join(output_path, "avg_sold_price_by_age.png"))
plt.close()

# 2 — Barplot: Age + Role
plt.figure(figsize=(10,6))
sns.barplot(x='AGE', y='SOLD_PRICE_AGE_ROLE', hue='PLAYING ROLE',
            data=Soldprice_Comparison)
plt.title("Sold Price by Age & Playing Role")
plt.savefig(os.path.join(output_path, "sold_price_age_role.png"))
plt.close()

# 3 — Histogram
plt.figure(figsize=(7,5))
plt.hist(ipl_auction_df['SOLD PRICE'], bins=20)
plt.title("Sold Price Distribution")
plt.savefig(os.path.join(output_path, "sold_price_histogram.png"))
plt.close()

# 4 — KDE (distplot replacement)
plt.figure(figsize=(7,5))
sns.kdeplot(ipl_auction_df['SOLD PRICE'], fill=True)
plt.title("Price Density")
plt.savefig(os.path.join(output_path, "sold_price_kde.png"))
plt.close()

# 5 — Captaincy comparison
plt.figure(figsize=(7,5))
sns.kdeplot(
    ipl_auction_df[ipl_auction_df['CAPTAINCY EXP'] == 1]['SOLD PRICE'],
    fill=True, label='Captaincy Exp'
)
sns.kdeplot(
    ipl_auction_df[ipl_auction_df['CAPTAINCY EXP'] == 0]['SOLD PRICE'],
    fill=True, label='No Captaincy Exp'
)
plt.legend()
plt.title("Captaincy Experience vs Sold Price")
plt.savefig(os.path.join(output_path, "captaincy_vs_price.png"))
plt.close()

# 6 — Boxplot
plt.figure(figsize=(10,6))
sns.boxplot(x='PLAYING ROLE', y='SOLD PRICE', data=ipl_auction_df)
plt.title("Sold Price by Playing Role")
plt.savefig(os.path.join(output_path, "boxplot_price_by_role.png"))
plt.close()

# 7 — Scatter + Regression (Batsmen)
ipl_batsman_df = ipl_auction_df[
    ipl_auction_df['PLAYING ROLE'] == 'Batsman'
]

plt.figure(figsize=(7,5))
sns.regplot(x='SIXERS', y='SOLD PRICE', data=ipl_batsman_df)
plt.title("Sixers vs Sold Price (Batsmen)")
plt.savefig(os.path.join(output_path, "sixers_vs_price_batsmen.png"))
plt.close()

# 8 — Pairplot
influential_features = ['SR-B', 'AVE', 'SIXERS', 'SOLD PRICE']
sns.pairplot(ipl_auction_df[influential_features])
plt.savefig(os.path.join(output_path, "pairplot_features.png"))
plt.close()

# 9 — Correlation Heatmap
plt.figure(figsize=(7,5))
sns.heatmap(
    ipl_auction_df[influential_features].corr(),
    annot=True
)
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(output_path, "correlation_heatmap.png"))
plt.close()

print("🎉 All graphs generated & saved in:", output_path)
