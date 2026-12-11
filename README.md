#RAG (Retrieval-Augmented Generation)

```mermaid
flowchart TD
    A[Documents / PDFs] --> B[Document Loader]
    B --> C[Text Splitter / Chunks]
    C --> D[Embedding Model]
    D --> E[(Vector Store)]

    Q[User Query] --> D2[Query Embedding]
    D2 --> R[Retriever / Similarity Search]
    E --> R
    R --> P[Prompt + Retrieved Context]
    Q --> P
    P --> L[LLM / Chat Model]
    L --> O[Final Response]
