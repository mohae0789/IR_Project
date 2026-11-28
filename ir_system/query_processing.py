import math


def process_query(query):
    query = query.lower()
    query_terms = query.split()
    return query_terms


def search_query(query_terms, positional_index_rdd):
    positional_index = dict(positional_index_rdd.collect())

    results = {}

    for term in query_terms:
        if term in positional_index:
            results[term] = positional_index[term]
        else:
            results[term] = {}

    return results


# ==========================================================
# PHRASE QUERY
# ==========================================================

def phrase_query(query_terms, positional_index_rdd):

    positional_index = dict(positional_index_rdd.collect())

    if not query_terms:
        return []

    # Start with documents containing the first term
    first_term = query_terms[0]

    if first_term not in positional_index:
        return []

    candidate_documents = set(
        positional_index[first_term].keys()
    )

    # Keep only documents containing ALL query terms
    for term in query_terms[1:]:

        if term not in positional_index:
            return []

        candidate_documents = (
            candidate_documents
            & set(positional_index[term].keys())
        )

    matching_documents = []

    # Check whether the terms occur next to each other
    for doc_id in sorted(candidate_documents):

        first_positions = positional_index[first_term][doc_id]

        for start_position in first_positions:

            phrase_found = True

            for i, term in enumerate(query_terms[1:], start=1):

                required_position = start_position + i

                term_positions = positional_index[term][doc_id]

                if required_position not in term_positions:
                    phrase_found = False
                    break

            if phrase_found:
                matching_documents.append(doc_id)
                break

    return matching_documents


# ==========================================================
# QUERY VECTOR
# ==========================================================

def calculate_query_vector(
    query_terms,
    idf_rdd
):

    idf = dict(idf_rdd.collect())

    term_frequency = {}

    # Count how many times each term appears in the query
    for term in query_terms:

        term_frequency[term] = (
            term_frequency.get(term, 0) + 1
        )

    query_vector = {}

    for term, tf in term_frequency.items():

        if term in idf:

            weighted_tf = 1 + math.log10(tf)

            query_vector[term] = (
                weighted_tf * idf[term]
            )

    return query_vector


# ==========================================================
# SIMILARITY
# ==========================================================

def calculate_similarity(
    query_vector,
    document_id,
    normalized_tfidf_rdd
):

    # Get all normalized TF-IDF values
    # for the selected document

    document_vector = {}

    for (doc_id, term), value in normalized_tfidf_rdd.collect():

        if doc_id == document_id:
            document_vector[term] = value

    # Calculate query vector length
    query_length = math.sqrt(
        sum(value ** 2 for value in query_vector.values())
    )

    if query_length == 0:
        return 0.0

    # Normalize the query vector
    normalized_query = {
        term: value / query_length
        for term, value in query_vector.items()
    }

    # Dot product
    similarity = 0.0

    for term in normalized_query:

        if term in document_vector:

            similarity += (
                normalized_query[term]
                * document_vector[term]
            )

    return similarity


# ==========================================================
# RANK DOCUMENTS
# ==========================================================

def rank_documents(
    query_terms,
    matching_documents,
    idf_rdd,
    normalized_tfidf_rdd
):

    query_vector = calculate_query_vector(
        query_terms,
        idf_rdd
    )

    ranked_documents = []

    for doc_id in matching_documents:

        similarity = calculate_similarity(
            query_vector,
            doc_id,
            normalized_tfidf_rdd
        )

        ranked_documents.append(
            (doc_id, similarity)
        )

    # Highest similarity first
    ranked_documents.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_documents


# ==========================================================
# BOOLEAN AND
# ==========================================================

def boolean_and(
    query1_terms,
    query2_terms,
    positional_index_rdd
):

    positional_index = dict(
        positional_index_rdd.collect()
    )

    # Documents containing ALL terms in the first query
    documents1 = None

    for term in query1_terms:

        term_documents = set(
            positional_index.get(term, {}).keys()
        )

        if documents1 is None:
            documents1 = term_documents
        else:
            documents1 = documents1 & term_documents

    # Documents containing ALL terms in the second query
    documents2 = None

    for term in query2_terms:

        term_documents = set(
            positional_index.get(term, {}).keys()
        )

        if documents2 is None:
            documents2 = term_documents
        else:
            documents2 = documents2 & term_documents

    if documents1 is None or documents2 is None:
        return []

    return sorted(documents1 & documents2)


# ==========================================================
# BOOLEAN AND NOT
# ==========================================================

def boolean_and_not(
    positive_terms,
    negative_terms,
    positional_index_rdd
):

    positional_index = dict(
        positional_index_rdd.collect()
    )

    # Documents containing ALL positive terms
    positive_documents = None

    for term in positive_terms:

        term_documents = set(
            positional_index.get(term, {}).keys()
        )

        if positive_documents is None:
            positive_documents = term_documents
        else:
            positive_documents = (
                positive_documents & term_documents
            )

    # Documents containing ALL negative terms
    negative_documents = None

    for term in negative_terms:

        term_documents = set(
            positional_index.get(term, {}).keys()
        )

        if negative_documents is None:
            negative_documents = term_documents
        else:
            negative_documents = (
                negative_documents & term_documents
            )

    if positive_documents is None:
        return []

    if negative_documents is None:
        negative_documents = set()

    return sorted(
        positive_documents - negative_documents
    )


