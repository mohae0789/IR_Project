
import os
import sys
import re
import math
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st

from pyspark.sql import SparkSession
from pyspark import StorageLevel

from ir_system.positional_index import build_positional_index

from ir_system.term_statistics import (
    calculate_tf,
    calculate_df,
    calculate_idf,
    calculate_tfidf,
    calculate_document_lengths,
    normalize_tfidf
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="IR System | Technology",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DARK THEME
# =========================================================

st.markdown(
    """
    <style>
    /* Main application */
    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }

    /* Main content area */
    section.main > div {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    section[data-testid="stSidebar"] * {
        color: #E5E7EB;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    p, label, span, li {
        color: #CBD5E1;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #17243A, #1E293B);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 18px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #38BDF8 !important;
    }

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(90deg, #2563EB, #7C3AED);
        color: white !important;
        border: none;
        border-radius: 9px;
        padding: 0.55rem 1.2rem;
        font-weight: 600;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(90deg, #1D4ED8, #6D28D9);
        border: none;
        transform: translateY(-1px);
    }

    /* Inputs */
    input, textarea {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #1E293B;
        color: #F8FAFC;
        border-color: #475569;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #111C2F;
        border: 1px solid #334155;
        border-radius: 10px;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom-color: #38BDF8 !important;
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Custom cards */
    .dashboard-card {
        background: linear-gradient(135deg, #17243A, #1E293B);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .dashboard-card-title {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-bottom: 7px;
    }

    .dashboard-card-value {
        color: #38BDF8;
        font-size: 1.7rem;
        font-weight: 700;
    }

    .result-card {
        background-color: #142238;
        border: 1px solid #334155;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }

    .result-document {
        color: #F8FAFC;
        font-weight: 700;
        font-size: 1.05rem;
    }

    .result-score {
        color: #38BDF8;
        font-weight: 600;
    }

    /* Hide Streamlit footer */
    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 3. HEADER
# =========================================================

st.markdown(
    """
    <div style="
        background: linear-gradient(120deg, #172554, #312E81, #1E293B);
        padding: 25px 28px;
        border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 25px;
    ">
        <div style="font-size: 2rem; font-weight: 800; color: #F8FAFC;">
            🔎 Information Retrieval System
        </div>
        <div style="font-size: 1rem; color: #BFDBFE; margin-top: 8px;">
            Intelligent document indexing, search and retrieval powered by PySpark
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 4. ENVIRONMENT CONFIGURATION
# =========================================================

HADOOP_DIRECTORY = r"D:\hadoop-3.5.0"

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

os.environ["HADOOP_HOME"] = HADOOP_DIRECTORY
os.environ["hadoop.home.dir"] = HADOOP_DIRECTORY

hadoop_bin = os.path.join(HADOOP_DIRECTORY, "bin")

if hadoop_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = (
        hadoop_bin + os.pathsep + os.environ.get("PATH", "")
    )

java_options = (
    f"-Djava.library.path={hadoop_bin} "
    f"-Dhadoop.home.dir={HADOOP_DIRECTORY}"
)

existing_java_options = os.environ.get("JAVA_TOOL_OPTIONS", "")

if java_options not in existing_java_options:
    os.environ["JAVA_TOOL_OPTIONS"] = (
        existing_java_options + " " + java_options
    ).strip()


# =========================================================
# 5. SPARK SESSION
# =========================================================

@st.cache_resource
def create_spark_session():

    spark = (
        SparkSession.builder
        .appName("Information_Retrieval_Dashboard")
        .master("local[2]")
        .config("spark.driver.memory", "1g")
        .config("spark.default.parallelism", "2")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.hadoop.hadoop.home.dir", HADOOP_DIRECTORY)
        .config("spark.driver.extraLibraryPath", hadoop_bin)
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


# =========================================================
# 6. LOAD DATASET AND BUILD IR COMPONENTS
# =========================================================

@st.cache_resource(show_spinner=False)
def load_dataset(folder_path):

    spark = create_spark_session()
    sc = spark.sparkContext

    folder = Path(folder_path).resolve()

    files_path = folder.as_posix() + "/*.txt"

    # Read documents using Spark
    documents_rdd = (
        sc.wholeTextFiles(files_path)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    total_documents = documents_rdd.count()

    if total_documents == 0:
        documents_rdd.unpersist()
        raise ValueError(
            "No TXT documents were found in this folder."
        )

    # Build positional index
    positional_index_rdd = (
        build_positional_index(documents_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # Calculate TF, DF, IDF and TF-IDF
    tf_rdd = (
        calculate_tf(documents_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    df_rdd = (
        calculate_df(documents_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    idf_rdd = (
        calculate_idf(df_rdd, total_documents)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    tfidf_rdd = (
        calculate_tfidf(tf_rdd, idf_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # Calculate document lengths and normalized TF-IDF
    document_lengths_rdd = (
        calculate_document_lengths(tfidf_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    normalized_tfidf_rdd = (
        normalize_tfidf(tfidf_rdd, document_lengths_rdd)
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # Materialize important RDDs once
    positional_index_rdd.count()
    tf_rdd.count()
    df_rdd.count()
    idf_rdd.count()
    tfidf_rdd.count()
    document_lengths_rdd.count()
    normalized_tfidf_rdd.count()

    return {
        "documents_rdd": documents_rdd,
        "positional_index_rdd": positional_index_rdd,
        "tf_rdd": tf_rdd,
        "df_rdd": df_rdd,
        "idf_rdd": idf_rdd,
        "tfidf_rdd": tfidf_rdd,
        "document_lengths_rdd": document_lengths_rdd,
        "normalized_tfidf_rdd": normalized_tfidf_rdd,
        "total_documents": total_documents
    }


# =========================================================
# 7. SIDEBAR - DATASET SETTINGS
# =========================================================

st.sidebar.markdown(
    """
    <div style="padding: 10px 0 18px 0;">
        <div style="font-size: 1.5rem; font-weight: 800; color: #F8FAFC;">
            🔎 IR Dashboard
        </div>
        <div style="color: #94A3B8; font-size: 0.85rem;">
            Technology Dataset
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.subheader("📁 Dataset Settings")

dataset_path = st.sidebar.text_input(
    "Dataset folder path",
    placeholder=r"E:\IR_Project\IR_Project\project_datasets_Fall2026\2. Technology"
)

load_clicked = st.sidebar.button(
    "🚀 Load Dataset",
    use_container_width=True
)

if load_clicked:

    if not dataset_path.strip():

        st.sidebar.error("Please enter a dataset folder path.")

    elif not os.path.isdir(dataset_path.strip()):

        st.sidebar.error("The folder path does not exist.")

    else:

        try:

            with st.spinner(
                "Loading documents and building the index..."
            ):

                results = load_dataset(dataset_path.strip())

                st.session_state["dataset_results"] = results
                st.session_state["dataset_path"] = str(
                    Path(dataset_path.strip()).resolve()
                )

            st.sidebar.success("Dataset loaded successfully!")

        except Exception as error:

            st.sidebar.error(f"Loading error: {error}")


# =========================================================
# 8. DATASET STATUS
# =========================================================

if "dataset_results" not in st.session_state:

    st.info(
        "👈 Enter your dataset folder path in the sidebar, "
        "then click **Load Dataset**."
    )

    st.markdown(
        """
        ### Welcome to the Information Retrieval Dashboard

        Load a folder containing TXT documents to access:

        - Document collection overview
        - Positional Index
        - TF, DF, IDF and TF-IDF
        - Normalized TF-IDF
        - Term, Phrase and Boolean Search
        - Similarity scores and document ranking
        """
    )

    st.stop()


results = st.session_state["dataset_results"]

documents_rdd = results["documents_rdd"]
positional_index_rdd = results["positional_index_rdd"]
tf_rdd = results["tf_rdd"]
df_rdd = results["df_rdd"]
idf_rdd = results["idf_rdd"]
tfidf_rdd = results["tfidf_rdd"]
document_lengths_rdd = results["document_lengths_rdd"]
normalized_tfidf_rdd = results["normalized_tfidf_rdd"]
total_documents = results["total_documents"]


# =========================================================
# 9. PREPARE DATA FOR THE DASHBOARD
# =========================================================

@st.cache_data(show_spinner=False)
def prepare_dashboard_data(folder_path):

    data = load_dataset(folder_path)

    documents = data["documents_rdd"].collect()

    document_rows = []
    total_words = 0

    for file_path, content in documents:

        file_name = os.path.basename(file_path)
        words = content.lower().split()

        total_words += len(words)

        document_rows.append({
            "Document": file_name,
            "Word Count": len(words),
            "Content": content
        })

    df_data = data["df_rdd"].collect()

    term_rows = [
        {
            "Term": term,
            "Document Frequency": frequency
        }
        for term, frequency in df_data
    ]

    return document_rows, term_rows, total_words


document_rows, term_rows, total_words = prepare_dashboard_data(
    st.session_state["dataset_path"]
)

total_unique_terms = len(term_rows)


# =========================================================
# 10. HELPER: BUILD TERM-DOCUMENT MATRIX
# =========================================================

def build_matrix(data, document_names, value_column):

    rows = [
        {
            "Document": document_name,
            "Term": term,
            value_column: value
        }
        for (document_name, term), value in data
    ]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    matrix = df.pivot(
        index="Term",
        columns="Document",
        values=value_column
    )

    matrix = matrix.reindex(
        columns=sorted(document_names)
    )

    matrix = matrix.fillna(0).sort_index()

    matrix.columns.name = None

    return matrix.round(4)


# =========================================================
# 11. NAVIGATION
# =========================================================

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Documents",
        "Positional Index",
        "Term Statistics",
        "Search & Retrieval"
    ],
    key="main_navigation"
)

st.sidebar.divider()

st.sidebar.caption("Powered by Python, PySpark and Streamlit")


# =========================================================
# 12. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.header("📊 Dashboard Overview")

    st.caption("A quick summary of your document collection.")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Documents",
            total_documents
        )

    with col2:
        st.metric(
            "Total Words",
            total_words
        )

    with col3:
        st.metric(
            "Unique Terms",
            total_unique_terms
        )

    with col4:
        st.metric(
            "Index Entries",
            positional_index_rdd.count()
        )

    st.divider()

    # Document word count chart
    left_col, right_col = st.columns(2)

    with left_col:

        st.subheader("📄 Document Word Count")

        document_chart_data = pd.DataFrame([
            {
                "Document": item["Document"],
                "Word Count": item["Word Count"]
            }
            for item in document_rows
        ])

        if not document_chart_data.empty:

            st.bar_chart(
                document_chart_data.set_index("Document"),
                use_container_width=True
            )

    with right_col:

        st.subheader("🔤 Most Frequent Terms Across Documents")

        tf_data = tf_rdd.collect()

        term_frequency = Counter()

        for (document_name, term), frequency in tf_data:
            term_frequency[term] += frequency

        top_terms = term_frequency.most_common(10)

        top_terms_df = pd.DataFrame(
            top_terms,
            columns=["Term", "Frequency"]
        )

        if not top_terms_df.empty:

            st.bar_chart(
                top_terms_df.set_index("Term"),
                use_container_width=True
            )

    st.divider()

    st.subheader("📌 Document Collection")

    overview_table = pd.DataFrame([
        {
            "Document": item["Document"],
            "Word Count": item["Word Count"]
        }
        for item in document_rows
    ])

    st.dataframe(
        overview_table,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📚 Sample Documents")

    for item in document_rows[:5]:

        with st.expander(item["Document"]):

            st.write(item["Content"][:1500])

            if len(item["Content"]) > 1500:
                st.caption("Preview shortened to 1500 characters.")


# =========================================================
# 13. DOCUMENTS PAGE
# =========================================================

elif page == "Documents":

    st.header("📄 Documents")

    st.caption("Browse and inspect the documents in your dataset.")

    document_names = [
        item["Document"]
        for item in document_rows
    ]

    selected_document = st.selectbox(
        "Select a document",
        document_names
    )

    selected_data = next(
        item for item in document_rows
        if item["Document"] == selected_document
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Document",
            selected_document
        )

    with col2:
        st.metric(
            "Word Count",
            selected_data["Word Count"]
        )

    st.divider()

    st.subheader("Document Content")

    st.text_area(
        "Content",
        selected_data["Content"],
        height=350,
        disabled=True
    )


# =========================================================
# 14. POSITIONAL INDEX PAGE
# =========================================================

elif page == "Positional Index":

    st.header("📍 Positional Index")

    st.caption(
        "Each term is linked to the documents in which it appears "
        "and its positions inside those documents."
    )

    index_data = positional_index_rdd.collect()

    index_dictionary = dict(index_data)

    all_terms = sorted(index_dictionary.keys())

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Unique Terms", len(all_terms))

    with col2:
        st.metric("Index Entries", len(index_data))

    st.divider()

    selected_term = st.selectbox(
        "Choose a term",
        all_terms
    )

    st.subheader(f"Occurrences of: {selected_term}")

    selected_postings = index_dictionary[selected_term]

    posting_rows = []

    for document_name, positions in sorted(selected_postings.items()):

        posting_rows.append({
            "Document": document_name,
            "Positions": ", ".join(map(str, positions)),
            "Frequency": len(positions)
        })

    st.dataframe(
        pd.DataFrame(posting_rows),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    with st.expander("View Complete Positional Index"):

        for term in all_terms:

            st.markdown(f"**{term}**")

            for document_name, positions in sorted(
                index_dictionary[term].items()
            ):

                st.write(
                    f"{document_name}: {positions}"
                )


# =========================================================
# 15. TERM STATISTICS PAGE
# =========================================================

elif page == "Term Statistics":

    st.header("📈 Term Statistics")

    st.caption(
        "Explore TF, DF, IDF, TF-IDF, document lengths "
        "and normalized TF-IDF."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "TF",
            "DF & IDF",
            "TF-IDF",
            "Document Lengths",
            "Normalized TF-IDF"
        ]
    )

    # Document names used as matrix columns
    document_names = [
        item["Document"]
        for item in document_rows
    ]

    # -----------------------------------------------------
    # TF MATRIX
    # -----------------------------------------------------

    with tab1:

        st.subheader("Term Frequency (TF)")

        tf_data = tf_rdd.collect()

        tf_rows = [
            {
                "Document": document_name,
                "Term": term,
                "Frequency": frequency
            }
            for (document_name, term), frequency in tf_data
        ]

        # Build TF Matrix
        tf_matrix = build_matrix(
            tf_data,
            document_names,
            "TF"
        )

        st.dataframe(
            tf_matrix,
            use_container_width=True
        )

        # Original chart
        tf_chart = (
            pd.DataFrame(tf_rows)
            .groupby("Term", as_index=False)["Frequency"]
            .sum()
            .sort_values("Frequency", ascending=False)
            .head(15)
        )

        st.subheader("Top 15 Terms by TF")

        st.bar_chart(
            tf_chart.set_index("Term"),
            use_container_width=True
        )

    # -----------------------------------------------------
    # DF AND IDF
    # -----------------------------------------------------

    with tab2:

        col1, col2 = st.columns(2)

        df_data = df_rdd.collect()

        df_rows = [
            {
                "Term": term,
                "Document Frequency": frequency
            }
            for term, frequency in df_data
        ]

        idf_data = idf_rdd.collect()

        idf_rows = [
            {
                "Term": term,
                "IDF": round(value, 4)
            }
            for term, value in idf_data
        ]

        with col1:

            st.subheader("Document Frequency (DF)")

            st.dataframe(
                pd.DataFrame(df_rows),
                use_container_width=True,
                hide_index=True
            )

        with col2:

            st.subheader("Inverse Document Frequency (IDF)")

            st.dataframe(
                pd.DataFrame(idf_rows),
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        st.subheader("Document Frequency Chart")

        df_chart = (
            pd.DataFrame(df_rows)
            .sort_values("Document Frequency", ascending=False)
            .head(15)
        )

        st.bar_chart(
            df_chart.set_index("Term"),
            use_container_width=True
        )

    # -----------------------------------------------------
    # TF-IDF MATRIX
    # -----------------------------------------------------

    with tab3:

        st.subheader("TF-IDF")

        tfidf_data = tfidf_rdd.collect()

        tfidf_rows = [
            {
                "Document": document_name,
                "Term": term,
                "TF-IDF": round(value, 4)
            }
            for (document_name, term), value in tfidf_data
        ]

        # Build TF-IDF Matrix
        tfidf_matrix = build_matrix(
            tfidf_data,
            document_names,
            "TF-IDF"
        )

        st.dataframe(
            tfidf_matrix,
            use_container_width=True
        )

        # Original chart
        st.subheader("Top TF-IDF Values")

        tfidf_chart = (
            pd.DataFrame(tfidf_rows)
            .sort_values("TF-IDF", ascending=False)
            .head(15)
        )

        st.bar_chart(
            tfidf_chart.set_index("Term")[["TF-IDF"]],
            use_container_width=True
        )

    # -----------------------------------------------------
    # DOCUMENT LENGTHS (DVL)
    # -----------------------------------------------------

    with tab4:

        st.subheader("Document Vector Lengths")

        length_data = document_lengths_rdd.collect()

        length_rows = [
            {
                "Document": document_name,
                "Vector Length": round(length, 4)
            }
            for document_name, length in length_data
        ]

        # Keep DVL as a normal table
        st.dataframe(
            pd.DataFrame(length_rows),
            use_container_width=True,
            hide_index=True
        )

        # Original chart
        st.subheader("Document Length Chart")

        length_chart = pd.DataFrame(length_rows)

        st.bar_chart(
            length_chart.set_index("Document"),
            use_container_width=True
        )

    # -----------------------------------------------------
    # NORMALIZED TF-IDF MATRIX
    # -----------------------------------------------------

    with tab5:

        st.subheader("Normalized TF-IDF")

        normalized_data = normalized_tfidf_rdd.collect()

        normalized_rows = [
            {
                "Document": document_name,
                "Term": term,
                "Normalized TF-IDF": round(value, 4)
            }
            for (document_name, term), value in normalized_data
        ]

        # Build Normalized TF-IDF Matrix
        normalized_matrix = build_matrix(
            normalized_data,
            document_names,
            "Normalized TF-IDF"
        )

        st.dataframe(
            normalized_matrix,
            use_container_width=True
        )

        # Original chart
        st.subheader("Top Normalized TF-IDF Values")

        normalized_chart = (
            pd.DataFrame(normalized_rows)
            .sort_values("Normalized TF-IDF", ascending=False)
            .head(15)
        )

        st.bar_chart(
            normalized_chart.set_index("Term")[["Normalized TF-IDF"]],
            use_container_width=True
        )


# =========================================================
# 16. SEARCH AND RETRIEVAL PAGE
# =========================================================

elif page == "Search & Retrieval":

    from ir_system.query_processing import (
        process_query,
        search_query,
        phrase_query,
        rank_documents,
        boolean_and,
        boolean_and_not
    )

    st.header("🔍 Search & Retrieval")

    st.caption(
        "Search your document collection using different retrieval methods."
    )

    search_type = st.selectbox(
        "Choose Search Method",
        [
            "Term Search",
            "Phrase Search",
            "Boolean AND",
            "Boolean AND NOT"
        ],
        key="search_method"
    )

    # -----------------------------------------------------
    # HELPER: DISPLAY RANKED RESULTS
    # -----------------------------------------------------

    def display_ranked_results(query_terms, matching_documents):

        if not matching_documents:

            st.warning("No matching documents found.")
            return

        ranked_results = rank_documents(
            query_terms,
            matching_documents,
            idf_rdd,
            normalized_tfidf_rdd
        )

        if not ranked_results:

            st.warning("No ranked results are available.")
            return

        st.subheader("🎯 Search Results")

        st.metric(
            "Matching Documents",
            len(ranked_results)
        )

        chart_rows = []

        for document, score in ranked_results:

            chart_rows.append({
                "Document": document,
                "Similarity": round(float(score), 4)
            })

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-document">📄 {document}</div>
                    <div class="result-score">
                        Similarity: {float(score):.4f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.subheader("📊 Similarity Ranking")

        ranking_df = pd.DataFrame(chart_rows)

        st.bar_chart(
            ranking_df.set_index("Document"),
            use_container_width=True
        )

    # -----------------------------------------------------
    # TERM SEARCH
    # -----------------------------------------------------

    if search_type == "Term Search":

        st.subheader("Search for Individual Terms")

        with st.form("term_search_form"):

            query = st.text_input(
                "Enter your search query",
                placeholder="Example: machine learning"
            )

            search_submitted = st.form_submit_button(
                "🔎 Search",
                use_container_width=True
            )

        if search_submitted:

            query_terms = process_query(query.strip())

            if not query_terms:

                st.warning("Please enter a search query.")

            else:

                search_results = search_query(
                    query_terms,
                    positional_index_rdd
                )

                matching_documents = set()

                for term, term_documents in search_results.items():

                    matching_documents.update(
                        term_documents.keys()
                    )

                matching_documents = sorted(matching_documents)

                display_ranked_results(
                    query_terms,
                    matching_documents
                )

    # -----------------------------------------------------
    # PHRASE SEARCH
    # -----------------------------------------------------

    elif search_type == "Phrase Search":

        st.subheader("Search for an Exact Phrase")

        with st.form("phrase_search_form"):

            query = st.text_input(
                "Enter a phrase",
                placeholder="Example: machine learning"
            )

            search_submitted = st.form_submit_button(
                "🔎 Search Phrase",
                use_container_width=True
            )

        if search_submitted:

            query_terms = process_query(query.strip())

            if not query_terms:

                st.warning("Please enter a phrase.")

            else:

                matching_documents = phrase_query(
                    query_terms,
                    positional_index_rdd
                )

                display_ranked_results(
                    query_terms,
                    matching_documents
                )

    # -----------------------------------------------------
    # BOOLEAN AND
    # -----------------------------------------------------

    elif search_type == "Boolean AND":

        st.subheader("Boolean AND Search")

        st.caption(
            "Returns documents that contain terms from both sides of AND."
        )

        with st.form("boolean_and_form"):

            query = st.text_input(
                "Enter your Boolean query",
                placeholder="machine learning AND data science"
            )

            search_submitted = st.form_submit_button(
                "⚡ Run AND Search",
                use_container_width=True
            )

        if search_submitted:

            parts = re.split(
                r"\s+AND\s+",
                query.strip(),
                maxsplit=1,
                flags=re.IGNORECASE
            )

            if len(parts) != 2:

                st.warning(
                    "Use AND between two groups of search terms."
                )

            else:

                query1_terms = process_query(parts[0])
                query2_terms = process_query(parts[1])

                if not query1_terms or not query2_terms:

                    st.warning(
                        "Please enter terms on both sides of AND."
                    )

                else:

                    matching_documents = boolean_and(
                        query1_terms,
                        query2_terms,
                        positional_index_rdd
                    )

                    all_query_terms = query1_terms + query2_terms

                    display_ranked_results(
                        all_query_terms,
                        matching_documents
                    )

    # -----------------------------------------------------
    # BOOLEAN AND NOT
    # -----------------------------------------------------

    elif search_type == "Boolean AND NOT":

        st.subheader("Boolean AND NOT Search")

        st.caption(
            "Returns documents containing the positive terms "
            "but excluding documents containing the negative terms."
        )

        with st.form("boolean_and_not_form"):

            query = st.text_input(
                "Enter your Boolean query",
                placeholder="machine learning AND NOT data science"
            )

            search_submitted = st.form_submit_button(
                "⚡ Run AND NOT Search",
                use_container_width=True
            )

        if search_submitted:

            parts = re.split(
                r"\s+AND\s+NOT\s+",
                query.strip(),
                maxsplit=1,
                flags=re.IGNORECASE
            )

            if len(parts) != 2:

                st.warning(
                    "Use AND NOT between the positive and negative terms."
                )

            else:

                positive_terms = process_query(parts[0])
                negative_terms = process_query(parts[1])

                if not positive_terms or not negative_terms:

                    st.warning(
                        "Please enter terms on both sides of AND NOT."
                    )

                else:

                    matching_documents = boolean_and_not(
                        positive_terms,
                        negative_terms,
                        positional_index_rdd
                    )

                    display_ranked_results(
                        positive_terms,
                        matching_documents
                    )


# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #64748B;
        padding: 12px;
        font-size: 0.85rem;
    ">
        Information Retrieval System |
        Python • PySpark • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
