import math

def calculate_tf(documents_rdd):

    # Extract words from each document
    terms_rdd = documents_rdd.flatMap(
        lambda document: [
            (
                (
                    file_path.replace("\\", "/").rsplit("/", 1)[-1],
                    word
                ),
                1
            )
            for file_path, content in [document]
            for word in content.lower().split()
        ]
    )

    # Count term occurrences in each document
    tf_rdd = terms_rdd.reduceByKey(
        lambda count1, count2: count1 + count2
    )

    return tf_rdd.sortByKey()





def calculate_df(documents_rdd):

    # Extract unique terms from each document
    document_terms_rdd = documents_rdd.flatMap(
        lambda document: [
            (
                word,
                1
            )
            for file_path, content in [document]
            for word in set(content.lower().split())
        ]
    )

    # Count documents containing each term
    df_rdd = document_terms_rdd.reduceByKey(
        lambda count1, count2: count1 + count2
    )

    return df_rdd.sortByKey()






def calculate_idf(df_rdd, total_documents):

    idf_rdd = df_rdd.mapValues(
        lambda df: math.log10(total_documents / df)
    )

    return idf_rdd.sortByKey()







def calculate_tfidf(tf_rdd, idf_rdd):

    # Change TF key from (document, term) to term
    tf_by_term_rdd = tf_rdd.map(
        lambda item: (
            item[0][1],
            (item[0][0], item[1])
        )
    )

    # Join TF with IDF using the term
    joined_rdd = tf_by_term_rdd.join(idf_rdd)

    # Calculate TF-IDF for each document and term
    tfidf_rdd = joined_rdd.map(
        lambda item: (
            (item[1][0][0], item[0]),
           (1 + math.log10(item[1][0][1])) * item[1][1]
        )
    )

    return tfidf_rdd.sortByKey()
def calculate_document_lengths(tfidf_rdd):

    # Calculate the square of each TF-IDF value
    squared_rdd = tfidf_rdd.map(
        lambda item: (
            item[0][0],
            item[1] ** 2
        )
    )

    # Sum the squared TF-IDF values for each document
    sum_squared_rdd = squared_rdd.reduceByKey(
        lambda value1, value2: value1 + value2
    )

    # Take the square root
    document_lengths_rdd = sum_squared_rdd.mapValues(
        lambda value: math.sqrt(value)
    )

    return document_lengths_rdd.sortByKey()

def normalize_tfidf(tfidf_rdd, document_lengths_rdd):

    # Change document lengths into (document, length)
    # and join them with TF-IDF values
    normalized_rdd = tfidf_rdd.map(
        lambda item: (
            item[0][0],
            (item[0][1], item[1])
        )
    ).join(document_lengths_rdd)

    # Divide each TF-IDF value by its document length
    normalized_tfidf_rdd = normalized_rdd.map(
        lambda item: (
            (item[0], item[1][0][0]),
            item[1][0][1] / item[1][1]
        )
    )

    return normalized_tfidf_rdd.sortByKey()

