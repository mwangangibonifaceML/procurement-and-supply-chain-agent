from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings

settings = get_settings()
print(f"App configuration: \n {settings}")

# * add the documents to the vector store
document_1 = Document(
    page_content="""Procurement is the process of finding, acquiring, 
                    and buying goods, services, or works from an external source,
                    often via a tendering or competitive bidding process.""",
    metadata={"source": "procurement_definition.txt"},
)
document_2 = Document(
    page_content="""Supply chain management (SCM) is the management of the
                    flow of goods and services and includes all processes that
                    transform raw materials into final products. It also involves
                    the active streamlining of a business's supply-side activities
                    to maximize customer value and gain a competitive advantage in the marketplace.""",
    metadata={"source": "supply_chain_definition.txt"},
)

document_3 = Document(
    page_content="""The procurement process typically involves several steps, 
                    including identifying needs, specifying requirements, 
                    evaluating suppliers, negotiating contracts, and managing supplier relationships.""",
    metadata={"source": "procurement_process.txt"},
)

documents_4 = Document(
    page_content="""Langchain is a framework for developing applications
                    powered by language models. It can be used for chatbots,
                    Generative Question-Answering (GQA), summarization, and much more.""",
    metadata={"source": "langchain_definition.txt"},
)
document_ids = [
    doc.metadata.get("source")
    for doc in [document_1, document_2, document_3, documents_4]
]

# * create the vector store and persist it to disk
vector_store = Chroma.from_documents(
    documents=[document_1, document_2, document_3, documents_4],
    ids=document_ids,
    embedding=HuggingFaceEmbeddings(model_name=settings.VECTOR_STORE_EMBEDDING_NAME),
    collection_name=settings.VECTOR_STORE_COLLECTION_NAME,
    persist_directory=settings.VECTOR_STORE_PERSISTENCE_DIR,
)

# * perform a similarity search
query = "What is the process of acquiring goods and services?"
similar_docs = vector_store.similarity_search_with_score(query, k=2)

for doc, score in similar_docs:
    print(f"Document: {doc.page_content}")
    print(f"Source: {doc.metadata.get('source')}")
    print(f"Score: {score}")
    print("-----\n")

# * user as a retriever to get relevant documents for a query
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 1, "score_threshold": 0.5},
)

docs = retriever.invoke(query)
print("\nRetrieved Documents:\n")
for doc in docs:
    print(f"Document: {doc.page_content}")
    print(f"Source: {doc.metadata.get('source')}")
    print("-----\n")
