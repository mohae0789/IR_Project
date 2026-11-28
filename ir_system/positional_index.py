from collections import defaultdict


def build_positional_index(documents_rdd):

    # Extract each term with its document ID and position
    terms_rdd = documents_rdd.flatMap(
        lambda document: [
            (
                word,
                (file_path.replace("\\", "/").rsplit("/", 1)[-1], position)
            )
            for file_path, content in [document]
            for position, word in enumerate(
                content.lower().split(), start=1
            )
        ]
    )

    # Group terms and their positions
    def group_postings(postings):
        grouped = defaultdict(list)

        for doc_id, position in postings:
            grouped[doc_id].append(position)

        return {
            doc_id: sorted(positions)
            for doc_id, positions in grouped.items()
        }

    positional_index_rdd = (
        terms_rdd
        .groupByKey()
        .mapValues(group_postings)
        .sortByKey()
    )

    return positional_index_rdd


def display_positional_index(positional_index_rdd):

    print("\n===== POSITIONAL INDEX =====")

    positional_index = positional_index_rdd.collect()

    for term, postings in positional_index:

        print(f"\n{term}:")

        for doc_id in sorted(postings):
            print(f"  {doc_id}: {postings[doc_id]}")

