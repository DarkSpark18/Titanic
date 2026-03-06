import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def titanic_dashboard(df):

    # Professional theme
    sns.set_theme(style="whitegrid")
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2)

    fig.suptitle(
        "Titanic Dataset Exploratory Dashboard",
        fontsize=22,
        fontweight="bold"
    )

    # -----------------------------
    # Missing Values
    # -----------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    missing = df.isnull().sum().sort_values(ascending=False)

    sns.barplot(
        x=missing.values,
        y=missing.index,
        palette="viridis",
        ax=ax1
    )

    ax1.set_title("Missing Values per Column", fontsize=14)
    ax1.set_xlabel("Count")
    ax1.set_ylabel("Features")

    # -----------------------------
    # Survival Distribution
    # -----------------------------
    ax2 = fig.add_subplot(gs[0, 1])

    sns.countplot(
        data=df,
        x="Survived",
        palette="Set2",
        ax=ax2
    )

    ax2.set_title("Survival Distribution", fontsize=14)
    ax2.set_xlabel("Survived (0 = No, 1 = Yes)")
    ax2.set_ylabel("Passenger Count")

    for container in ax2.containers:
        ax2.bar_label(container)

    # -----------------------------
    # Age Distribution
    # -----------------------------
    ax3 = fig.add_subplot(gs[1, 0])

    sns.histplot(
        df["Age"].dropna(),
        bins=30,
        kde=True,
        color="skyblue",
        ax=ax3
    )

    ax3.set_title("Age Distribution", fontsize=14)
    ax3.set_xlabel("Age")
    ax3.set_ylabel("Count")

    # -----------------------------
    # Survival by Gender
    # -----------------------------
    ax4 = fig.add_subplot(gs[1, 1])

    sns.countplot(
        data=df,
        x="Sex",
        hue="Survived",
        palette="coolwarm",
        ax=ax4
    )

    ax4.set_title("Survival by Gender", fontsize=14)
    ax4.set_xlabel("Gender")
    ax4.set_ylabel("Passenger Count")

    # -----------------------------
    # Survival by Passenger Class
    # -----------------------------
    ax5 = fig.add_subplot(gs[2, 0])

    sns.countplot(
        data=df,
        x="Pclass",
        hue="Survived",
        palette="Set1",
        ax=ax5
    )

    ax5.set_title("Survival by Passenger Class", fontsize=14)
    ax5.set_xlabel("Passenger Class")
    ax5.set_ylabel("Passenger Count")

    # -----------------------------
    # Correlation Heatmap
    # -----------------------------
    ax6 = fig.add_subplot(gs[2, 1])

    corr = df.corr(numeric_only=True)

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax6
    )

    ax6.set_title("Feature Correlation Heatmap", fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()