from multilingual_retrieval.data_loader import (
    load_documents,
    TRAFFIC_DOCUMENTS_PATH,
)


def main():
    documents = load_documents(TRAFFIC_DOCUMENTS_PATH)

    for document in documents:
        print("\n" + "=" * 90)
        print(f"Document ID: {document['doc_id']}")
        print(f"Section: {document.get('section', 'N/A')}")
        print(f"Page: {document.get('page_number', 'N/A')}")
        print("-" * 90)

        text = document["text"]
        print(text[:1200])

        if len(text) > 1200:
            print("\n[Text truncated]")


if __name__ == "__main__":
    main()
