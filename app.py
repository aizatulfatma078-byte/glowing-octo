
import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.llms import HuggingFaceHub

FAISS_INDEX_PATH = "faiss_index"

def get_or_create_vector_store(pdf_docs):
    embeddings = HuggingFaceEmbeddings()

    if os.path.exists(FAISS_INDEX_PATH):
        print("Loading existing vector store...")
        return FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

    if not pdf_docs:
        return None

    print("Creating new vector store...")
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    for pdf in pdf_docs:
        pdf_loader = PyPDFLoader(pdf)
        pdf_pages = pdf_loader.load_and_split()
        text_chunks = text_splitter.split_documents(pdf_pages)
        all_chunks.extend(text_chunks)

    if not all_chunks:
        return None

    vector_store = FAISS.from_documents(all_chunks, embeddings)
    vector_store.save_local(FAISS_INDEX_PATH)
    print("Vector store created and saved.")
    return vector_store


def process_query(vector_store, query):
    llm = HuggingFaceHub(repo_id="google/flan-t5-large", model_kwargs={"temperature":0.8, "max_length":512})
    qa_chain = load_qa_chain(llm, chain_type="stuff")
    docs = vector_store.similarity_search(query)
    return qa_chain.run(input_documents=docs, question=query)

if __name__ == '__main__':
    if not os.environ.get("HUGGINGFACEHUB_API_TOKEN"):
        print("Please set the HUGGINGFACEHUB_API_TOKEN environment variable.")
    else:
        pdf_docs = []
        if os.path.exists('docs'):
            pdf_docs = [os.path.join('docs', pdf) for pdf in os.listdir('docs') if pdf.endswith('.pdf')]

        vector_store = get_or_create_vector_store(pdf_docs)

        if vector_store:
            while True:
                query = input("Enter your question (or 'exit' to quit): ")
                if query.lower() == 'exit':
                    break
                response = process_query(vector_store, query)
                print(response)
        else:
            print("Could not create or load a vector store. Please check your 'docs' directory.")
