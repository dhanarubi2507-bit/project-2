import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


st.set_page_config(
    page_title="DataAnalysis Dashboard",
    page_icon="📊",
    layout="wide"
)


st.title("📊 DataAnalysis - Exploratory Data Analysis Dashboard")

st.write("Upload a CSV dataset to perform Data Cleaning, EDA, Visualization, and Reporting.")


uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

   
    df = pd.read_csv(uploaded_file)

    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    
    st.subheader("Dataset Shape")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    
    st.subheader("Column Data Types")
    st.write(df.dtypes)

    
    st.subheader("Missing Values Before Cleaning")
    st.write(df.isnull().sum())

   
    numeric_columns = df.select_dtypes(include=np.number).columns

    for col in numeric_columns:
        df[col].fillna(df[col].mean(), inplace=True)

    categorical_columns = df.select_dtypes(include="object").columns

    for col in categorical_columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

    st.success("Data Cleaning Completed")

    
    st.subheader("Missing Values After Cleaning")
    st.write(df.isnull().sum())

    
    st.subheader("Statistical Summary")
    st.write(df.describe())


    st.subheader("Top 5 Rows")
    st.dataframe(df.head())


    st.subheader("Bottom 5 Rows")
    st.dataframe(df.tail())


    st.subheader("Dataset Columns")
    st.write(list(df.columns))


    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

    
    st.subheader("Distribution Analysis")

    if len(numeric_df.columns) > 0:

        selected_column = st.selectbox(
            "Select Numerical Column",
            numeric_df.columns
        )

        fig2, ax2 = plt.subplots(figsize=(8, 4))

        sns.histplot(
            df[selected_column],
            kde=True,
            ax=ax2
        )

        ax2.set_title(
            f"Distribution of {selected_column}"
        )

        st.pyplot(fig2)

       
        st.subheader("Outlier Detection")

        fig3, ax3 = plt.subplots(figsize=(8, 3))

        sns.boxplot(
            x=df[selected_column],
            ax=ax3
        )

        st.pyplot(fig3)

    
    st.subheader("📑 Analytical Report")

    report = f"""
    • Total Records : {df.shape[0]}

    • Total Features : {df.shape[1]}

    • Missing values were identified and handled.

    • Statistical summary generated successfully.

    • Correlation analysis performed.

    • Distribution patterns analyzed.

    • Outliers visualized using boxplots.

    • Dataset is cleaned and ready for Machine Learning.
    """

    st.success(report)

    # Download Cleaned Dataset
    csv = df.to_csv(index=False)

    st.download_button(
        label="⬇ Download Cleaned Dataset",
        data=csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

else:
    st.info("Please upload a CSV dataset to begin analysis.")