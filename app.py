
import streamlit as st
from rag_pipeline import RAGPipeline

st.set_page_config(
    page_title="Indian Bank AI Assistant",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Indian Bank AI Assistant")
st.write("Ask questions about banking policies.")

@st.cache_resource
def load_rag():
    return RAGPipeline()

try:
    rag = load_rag()

    question = st.text_input(
        "Enter your banking question:"
    )

    if st.button("Submit"):

        if question.strip():

            with st.spinner("Searching banking policies..."):

                answer = rag.answer_question(question)

            st.subheader("Answer")
            st.write(answer)

        else:
            st.warning("Please enter a question.")

except Exception as e:
    st.error(f"An error occurred: {e}")
