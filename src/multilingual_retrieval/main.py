from multilingual_retrieval.data_loader import load_documents


def main():
    documents = load_documents()

    print(f"Total documents loaded: {len(documents)}")

    for document in documents:
        print(
            document["doc_id"],
            document["language"],
            document["text"],
        )


if __name__ == "__main__":
    main()
