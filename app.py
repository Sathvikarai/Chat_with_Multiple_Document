import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

def get_pdf_text(pdf_docs):
    text=""
    for pdf in pdf_docs:
        pdf_reader=PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                text += extracted_text

    print("Text Length:", len(text))
    return text
 
def get_text_chunks(text):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks=text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    print("Number of chunks:", len(text_chunks))
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store=FAISS.from_texts(text_chunks,embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    prompt_template="""
    Answer thw question as detailed as possible from the provided context,make sure to provide all the details, if the answer is not in provided context just say, "answer is not available in the context", dont provide the worng answer
    Context:\n {context}?\n
    Question:\n{question}\n
    Answer:
    """

    model = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0.3
)
    prompt=PromptTemplate(template=prompt_template, input_variables=["context","question"])
    chain=load_qa_chain(model,chain_type="stuff",prompt=prompt)
    return chain

def user_input(user_question):
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
    new_db=FAISS.load_local("faiss_index",embeddings,allow_dangerous_deserialization=True)
    docs=new_db.similarity_search(user_question)
    chain=get_conversational_chain()
    response = chain.invoke({"input_documents": docs,"question": user_question})
    st.write("Reply:", response["output_text"])

def main():
    st.set_page_config(page_title="Chat With Multiple PDF")
    st.header("Chat with Multiple PDF using Groq")
    user_question=st.text_input("Ask a Question from the PDF Files")
    if user_question:
        user_input(user_question)
    with st.sidebar:
        st.title("Menu:")
        pdf_docs=st.file_uploader("Upload your File and click on Submit",accept_multiple_files=True)
        if st.button("Submit and Process"):
            with st.spinner("Processing"):
                raw_text=get_pdf_text(pdf_docs)
                st.write("Raw Text Length:", len(raw_text))
                text_chunks=get_text_chunks(raw_text)
                st.write("Number of Chunks:", len(text_chunks))
                get_vector_store(text_chunks)
                st.success("Done")    

if __name__=="__main__":
    main()