import os
import sys

python_path = sys.executable

os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path
from pathlib import Path
from pyspark.sql import SparkSession

from ir_system.positional_index import (
     build_positional_index,
     display_positional_index
)
from ir_system.query_processing import (
    process_query,
    search_query,
    phrase_query,
    rank_documents,
    boolean_and,
    boolean_and_not
)

from ir_system.term_statistics import (
   calculate_tf,
   calculate_df,
   calculate_idf,
   calculate_tfidf,
   calculate_document_lengths,
   normalize_tfidf
)


# ==============================
# 1. Initialize Spark Session
# ==============================

spark = (
    SparkSession.builder
    .appName("Technology_IR_Project")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config(
        "spark.driver.extraLibraryPath",
        r"D:\hadoop-3.5.0\bin"
    )
    .config(
        "spark.hadoop.hadoop.home.dir",
        r"D:\hadoop-3.5.0"
    )
    .config(
        "spark.pyspark.python",
        sys.executable
    )
    .config(
        "spark.pyspark.driver.python",
        sys.executable
    )
    .getOrCreate()
)

sc = spark.sparkContext
sc.setLogLevel("ERROR")


try:

    # ==============================
    # 2. Project Introduction
    # ==============================

    print("\n===== INFORMATION RETRIEVAL SYSTEM =====")

    # ==============================
    # 3. Dataset Import
    # ==============================

    dataset_path = input("\nEnter Dataset Folder Path: ").strip()

    folder = Path(dataset_path)

    if not folder.is_dir():

        print("\nError: Dataset folder does not exist!")

    else:

        files_path = folder.resolve().as_posix() + "/*.txt"

        documents_rdd = sc.wholeTextFiles(files_path)

        total_documents = documents_rdd.count()

        if total_documents == 0:

            print("\nNo TXT files found!")

        else:

            # ==============================
            # 4. Display Dataset Information
            # ==============================

            print("\nDataset Imported Successfully!")

            print("Total Documents:", total_documents)

            print("\n===== SAMPLE DOCUMENTS =====")

            for file_path, content in documents_rdd.take(3):

                filename = Path(file_path).name

                print("\nDocument ID:", filename)

                print("Content:", content.strip())

            # Buld Positional Index
            positional_index_rdd = build_positional_index(documents_rdd)

            # Display Positional Index
            display_positional_index (positional_index_rdd)
            # Query Processing
            print("\n===== QUERY PROCESSING =====")

            user_query = input("\nEnter your search query: ")

            query_terms = process_query(user_query)

            print("Processed Query:", query_terms)

            
            # Search Query in Positional Index
            search_results = search_query(
            query_terms,
            positional_index_rdd
            )

            print("\n===== SEARCH RESULTS =====")

            for term, documents in search_results.items():
             print(f"\nTerm: {term}")

             if documents:
               for doc_id, positions in sorted(documents.items()):
                print(f"  {doc_id}: {positions}")
             else:
               print("  No documents found.")

            # Calculate Term Frequency
            tf_rdd = calculate_tf(documents_rdd)

            print("\n=== TERM FREQUENCY (TF) ===")

            for (doc_id,term) , frequency in tf_rdd.collect():
               print(f"{doc_id} | {term} |TF: {frequency}")

            # Calculate Document Frequency

            df_rdd = calculate_df(documents_rdd)

            print("\n===== DOCUMENT FREQUENCY (DF) =====")

            for term, frequency in df_rdd.collect():
               print(f"{term} | DF: {frequency}")   


            idf_rdd = calculate_idf(df_rdd, total_documents)

            print("\n==== INVERSE DOCUMENT FREQUENCY (IDF)")

            for term, idf in idf_rdd.collect():
               print(f"{term} | IDF: {idf:.4f}")   


            # Calculate TF-IDF

            tfidf_rdd = calculate_tfidf(tf_rdd,idf_rdd)

            print("\n===== TF-IDF =====")

            for (doc_id, term), score in tfidf_rdd.collect():
               print(f"{doc_id} | {term} | TF-IDF:{score:.4f}")
            # Calculate Document Vector Lengths

            document_lengths_rdd = calculate_document_lengths(tfidf_rdd)

            print("\n===== DOCUMENT VECTOR LENGTHS =====")

            for doc_id, length in document_lengths_rdd.collect():
                print(f"{doc_id} | Length: {length:.4f}")


            # Calculate Normalized TF-IDF

            normalized_tfidf_rdd = normalize_tfidf(
                tfidf_rdd,
                document_lengths_rdd
            )
            print("\n===== NORMALIZED TF-IDF =====")

            for (doc_id, term), score in normalized_tfidf_rdd.collect():
                print(
                    f"{doc_id} | {term} | Normalized TF-IDF: {score:.4f}"
                )
            # ==================================================
            # PHRASE QUERY
            # ==================================================

            print("\n===== PHRASE QUERY =====")

            phrase = input("\nEnter a phrase query: ").strip()

            phrase_terms = process_query(phrase)

            phrase_documents = phrase_query(
                phrase_terms,
                positional_index_rdd
            )

            print("\nPhrase:", phrase)
            print("Matching Documents:")

            if phrase_documents:
                for doc_id in phrase_documents:
                    print(" ", doc_id)
            else:
                print("  No matching documents.")

            # ==================================================
            # PHRASE QUERY SIMILARITY AND RANKING
            # ==================================================

            if phrase_documents:

                ranked_phrase_documents = rank_documents(
                    phrase_terms,
                    phrase_documents,
                    idf_rdd,
                    normalized_tfidf_rdd
                )

                print("\n===== PHRASE QUERY RANKING =====")

                for doc_id, similarity in ranked_phrase_documents:

                    print(
                        f"{doc_id} | Similarity: {similarity:.4f}"
                    )

            # ==================================================
            # BOOLEAN AND
            # ==================================================

            print("\n===== BOOLEAN AND =====")

            and_query = input(
                "\nEnter AND query (example: machine learning AND data science): "
            ).strip().lower()

            if " and " in and_query:

                left_query, right_query = and_query.split(" and ", 1)

                left_terms = process_query(left_query)
                right_terms = process_query(right_query)

                and_documents = boolean_and(
                    left_terms,
                    right_terms,
                    positional_index_rdd
                )

                print("\nBoolean AND Query:", and_query)
                print("Matching Documents:")

                if and_documents:

                    for doc_id in and_documents:
                        print(" ", doc_id)

                    ranked_and_documents = rank_documents(
                        left_terms + right_terms,
                        and_documents,
                        idf_rdd,
                        normalized_tfidf_rdd
                    )

                    print("\n===== BOOLEAN AND RANKING =====")

                    for doc_id, similarity in ranked_and_documents:
                        print(f"{doc_id} | Similarity: {similarity:.4f}")

                else:
                    print("  No matching documents.")

            else:
                print("Invalid AND query format.")

            # ==================================================
            # BOOLEAN AND NOT
            # ==================================================

            print("\n===== BOOLEAN AND NOT =====")

            and_not_query = input(
                "\nEnter AND NOT query (example: machine learning AND NOT data science): "
            ).strip().lower()

            if " and not " in and_not_query:

                positive_query, negative_query = and_not_query.split(
                    " and not ", 1
                )

                positive_terms = process_query(positive_query)
                negative_terms = process_query(negative_query)

                and_not_documents = boolean_and_not(
                    positive_terms,
                    negative_terms,
                    positional_index_rdd
                )

                print("\nBoolean AND NOT Query:", and_not_query)
                print("Matching Documents:")

                if and_not_documents:

                    for doc_id in and_not_documents:
                        print(" ", doc_id)

                    ranked_and_not_documents = rank_documents(
                        positive_terms,
                        and_not_documents,
                        idf_rdd,
                        normalized_tfidf_rdd
                    )

                    print("\n===== BOOLEAN AND NOT RANKING =====")

                    for doc_id, similarity in ranked_and_not_documents:
                        print(f"{doc_id} | Similarity: {similarity:.4f}")

                else:
                    print("  No matching documents.")

            else:
                print("Invalid AND NOT query format.")

            print("\n===== DATASET IMPORT COMPLETED =====")

finally:

    # ==============================
    # 5. Close Spark Session
    # ==============================

    spark.stop()

    print("\nSpark Session Closed.")
    