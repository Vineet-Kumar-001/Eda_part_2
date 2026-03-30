import os
import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# ⚙️ CONFIGURATION
# ---------------------------------------------------------
sns.set_style("whitegrid")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ---------------------------------------------------------
# 📁 Create output folder
# ---------------------------------------------------------
def create_output_folder(folder_name="plots"):
    path = os.path.join(os.getcwd(), folder_name)
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------
# 📌 Load dataset
# ---------------------------------------------------------
def load_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        logging.info("Dataset loaded successfully ✅")
        return df
    except Exception as e:
        logging.error(f"Error loading dataset ❌: {e}")
        raise


# ---------------------------------------------------------
# 📌 Basic inspection
# ---------------------------------------------------------
def inspect_data(df: pd.DataFrame):
    logging.info("\n" + str(df.info()))
    logging.info("\n" + str(df.head()))
    logging.info("\n" + str(df.describe()))
    logging.info("\nMissing values:\n" + str(df.isnull().sum()))


# ---------------------------------------------------------
# 📌 Data preprocessing
# ---------------------------------------------------------
def preprocess(df: pd.DataFrame) -> pd.DataFrame:

    # Drop unnecessary column
    if 'Sl.NO.' in df.columns:
        df = df.drop(columns=['Sl.NO.'])

    # Create Premium column
    df['Premium'] = df['SOLD PRICE'] - df['BASE PRICE']

    return df


# ---------------------------------------------------------
# 📊 Feature Engineering
# ---------------------------------------------------------
def create_grouped_data(df):

    age_price = df.groupby('AGE')['SOLD PRICE'].mean().reset_index()

    age_role_price = (
        df.groupby(['AGE', 'PLAYING ROLE'])['SOLD PRICE']
        .mean()
        .reset_index()
    )

    comparison = age_role_price.merge(age_price, on='AGE')

    comparison.columns = [
        'AGE', 'PLAYING ROLE',
        'SOLD_PRICE_AGE_ROLE',
        'SOLD_PRICE_AGE'
    ]

    comparison['Change'] = (
        (comparison['SOLD_PRICE_AGE_ROLE'] - comparison['SOLD_PRICE_AGE'])
        / comparison['SOLD_PRICE_AGE']
    )

    return age_price, age_role_price, comparison


# ---------------------------------------------------------
# 🎨 Generic Plot Saver
# ---------------------------------------------------------
def save_plot(fig, filename, output_path):
    full_path = os.path.join(output_path, filename)
    fig.savefig(full_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    logging.info(f"Saved: {filename} 📊")


# ---------------------------------------------------------
# 🎨 Plot Functions
# ---------------------------------------------------------
def plot_all(df, age_price, comparison, output_path):

    # 1️⃣ Barplot
    fig = plt.figure(figsize=(8, 5))
    sns.barplot(x='AGE', y='SOLD PRICE', data=age_price)
    plt.title("Average Sold Price by Age")
    save_plot(fig, "avg_price_age.png", output_path)

    # 2️⃣ Age + Role
    fig = plt.figure(figsize=(10, 6))
    sns.barplot(
        x='AGE', y='SOLD_PRICE_AGE_ROLE',
        hue='PLAYING ROLE', data=comparison
    )
    plt.title("Sold Price by Age & Role")
    save_plot(fig, "age_role.png", output_path)

    # 3️⃣ Histogram
    fig = plt.figure(figsize=(7, 5))
    sns.histplot(df['SOLD PRICE'], bins=20, kde=True)
    plt.title("Price Distribution")
    save_plot(fig, "histogram.png", output_path)

    # 4️⃣ KDE Captaincy
    fig = plt.figure(figsize=(7, 5))
    sns.kdeplot(
        df[df['CAPTAINCY EXP'] == 1]['SOLD PRICE'],
        fill=True, label='Captain'
    )
    sns.kdeplot(
        df[df['CAPTAINCY EXP'] == 0]['SOLD PRICE'],
        fill=True, label='Non-Captain'
    )
    plt.legend()
    plt.title("Captaincy Impact")
    save_plot(fig, "captaincy.png", output_path)

    # 5️⃣ Boxplot
    fig = plt.figure(figsize=(10, 6))
    sns.boxplot(x='PLAYING ROLE', y='SOLD PRICE', data=df)
    plt.title("Role vs Price")
    save_plot(fig, "boxplot.png", output_path)

    # 6️⃣ Regression (Batsmen)
    batsman = df[df['PLAYING ROLE'] == 'Batsman']
    fig = plt.figure(figsize=(7, 5))
    sns.regplot(x='SIXERS', y='SOLD PRICE', data=batsman)
    plt.title("Sixers vs Price")
    save_plot(fig, "regression.png", output_path)

    # 7️⃣ Pairplot
    features = ['SR-B', 'AVE', 'SIXERS', 'SOLD PRICE']
    pairplot = sns.pairplot(df[features])
    pairplot.savefig(os.path.join(output_path, "pairplot.png"))
    plt.close()
    logging.info("Saved: pairplot 📊")

    # 8️⃣ Heatmap
    fig = plt.figure(figsize=(7, 5))
    sns.heatmap(df[features].corr(), annot=True)
    plt.title("Correlation Heatmap")
    save_plot(fig, "heatmap.png", output_path)


# ---------------------------------------------------------
# 🚀 MAIN PIPELINE
# ---------------------------------------------------------
def main(file_path):

    output_path = create_output_folder()

    df = load_data(file_path)
    inspect_data(df)

    df = preprocess(df)

    age_price, age_role_price, comparison = create_grouped_data(df)

    plot_all(df, age_price, comparison, output_path)

    logging.info(f"\n🎉 All plots saved at: {output_path}")


# ---------------------------------------------------------
# ▶️ RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    file_path = r"YOUR_FILE_PATH_HERE"
    main(file_path)
