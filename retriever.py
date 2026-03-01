# Step 1: Imports
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

# ----------------------------------------
# Step 2: Sample Documents
# ----------------------------------------

documents = [
    Document(
        page_content="LangChain helps developers build LLM applications easily.",
        metadata={"source": "doc1"}
    ),
    Document(
        page_content="Chroma is a vector database optimized for LLM-based search.",
        metadata={"source": "doc2"}
    ),
    Document(
        page_content="Embeddings convert text into high-dimensional vectors.",
        metadata={"source": "doc3"}
    ),
    Document(
        page_content="OpenAI provides powerful embedding models.",
        metadata={"source": "doc4"}
    ),
]

# ----------------------------------------
# Step 3: Initialize Embedding Model
# ----------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------------------
# Step 4: Create Chroma Vector Store
# ----------------------------------------

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="my_collection"
)

# ----------------------------------------
# Step 5: Convert to Retriever
# ----------------------------------------

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.7
    }
)

# ----------------------------------------
# Step 6: Initialize LLM (Groq)
# ----------------------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7
)

# ----------------------------------------
# Utility Function: Format Retrieved Docs
# ----------------------------------------

def format_docs(docs):
    context = "\n".join([doc.page_content for doc in docs])
    sources = [doc.metadata.get("source", "unknown") for doc in docs]
    return context, sources

# ----------------------------------------
# Step 7: Corrective RAG Logic
# ----------------------------------------

def corrective_rag(query):

    print("\n🔎 Initial Retrieval...")
    retrieved_docs = retriever.invoke(query)
    context, sources = format_docs(retrieved_docs)

    # -----------------------------
    # Step 7A: Relevance Evaluation
    # -----------------------------

    evaluation_prompt = f"""
    Query: {query}

    Retrieved Context:
    {context}

    Are these documents relevant enough to answer the query?
    Respond strictly with YES or NO.
    """

    evaluation = llm.invoke(evaluation_prompt).content.strip()
    print("Relevance Check:", evaluation)

    # -----------------------------
    # Step 7B: If Not Relevant → Rewrite
    # -----------------------------

    if "NO" in evaluation.upper():

        print("⚡ Rewriting Query...")

        rewrite_prompt = f"""
        The query '{query}' did not retrieve relevant documents.
        Rewrite it to improve retrieval quality.
        Only return the improved query.
        """

        improved_query = llm.invoke(rewrite_prompt).content.strip()
        print("Improved Query:", improved_query)

        print("\n🔁 Re-Retrieving with Improved Query...")
        retrieved_docs = retriever.invoke(improved_query)
        context, sources = format_docs(retrieved_docs)

        final_query = improved_query
    else:
        final_query = query

    # -----------------------------
    # Step 7C: Final Answer Generation
    # -----------------------------

    final_prompt = f"""
    Use the following context to answer the question.

    Context:
    {context}

    Question:
    {final_query}
    """

    answer = llm.invoke(final_prompt).content.strip()

    print("\n📌 Final Answer:\n", answer)
    print("\n📚 Sources:", sources)

    return answer


# ----------------------------------------
# Run Example
# ----------------------------------------

if __name__ == "__main__":
    user_query = input("Enter your query: ")
    corrective_rag(user_query)