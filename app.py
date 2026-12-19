
import streamlit as st
from src.llm import generate_answer


# Step 1: Configure Streamlit page
st.set_page_config(
    page_title="Invest Telangana RAG Assistant",
    page_icon="🏢",
    layout="centered"
)


# Step 2: Application title
st.title("🏢 Invest Telangana RAG Assistant")

st.caption(
    "AI-powered question answering based on the "
    "Invest Telangana Global Summit 2026 report."
)

st.info(
    "Ask questions about investments, sectors, employment, "
    "projects and Telangana's economic vision."
)


# Step 3: Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Step 4: Display previous conversations
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Step 5: Chat input (only one chat_input in this file)
question = st.chat_input(
    "Ask your question about the summit...",
    key="main_chat_input"
)


# Step 6: Process user question
if question:

    if not question.strip():
        st.warning("Please enter a valid question.")

    else:
        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate assistant response
        with st.chat_message("assistant"):

            with st.spinner(
                "Searching the report and generating your answer..."
            ):
                try:
                    answer = generate_answer(question)

                except Exception as e:
                    print(f"Application error: {e}")

                    answer = (
                        "Sorry, something went wrong. "
                        "Please try again."
                    )

            st.markdown(answer)

        # Save assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# Step 7: Sidebar
with st.sidebar:

    st.header("About this project")

    st.write(
        "A Hybrid Retrieval-Augmented Generation (RAG) "
        "assistant using LangChain, Gemini, ChromaDB and BM25."
    )

    st.write(
        "**Document:** Invest Telangana Global Summit 2026 Report"
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("- Python")
    st.write("- LangChain")
    st.write("- Google Gemini")
    st.write("- ChromaDB")
    st.write("- BM25")
    st.write("- Streamlit")

    st.divider()

    # Clear chat history
    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()
