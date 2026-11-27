
import streamlit as st
import hashlib

from rag_pipeline import (
    extract_pdf_text,
    create_chunks,
    generate_embeddings,
    create_vector_store,
    retrieve_context,
    generate_answer
)

st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚"
)

st.title("📚 AI-Powered PDF Chatbot")
st.write("Upload multiple PDFs and ask questions about their content.")

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_id" not in st.session_state:
    st.session_state.file_id = None

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process PDFs"):
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        try:
            all_chunks = []

            with st.spinner("Processing your PDFs..."):
                for uploaded_file in uploaded_files:
                    pdf_bytes = uploaded_file.getvalue()

                    pages = extract_pdf_text(pdf_bytes)

                    chunks = create_chunks(pages)

                    for chunk in chunks:
                        chunk["source"] = uploaded_file.name

                    all_chunks.extend(chunks)

                if not all_chunks:
                    raise ValueError("No readable text found in the PDFs.")

                embeddings = generate_embeddings(all_chunks)
                index = create_vector_store(embeddings)

                st.session_state.chunks = all_chunks
                st.session_state.index = index
                st.session_state.messages = []

                st.session_state.file_id = hashlib.sha256(
                    "".join(
                        file.name + str(file.size)
                        for file in uploaded_files
                    ).encode()
                ).hexdigest()

            st.success("PDFs processed successfully!")

        except Exception as e:
            st.error(f"Error processing PDFs: {e}")

if st.session_state.index is not None:

    st.subheader("Ask questions")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something about your PDFs...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Finding the answer..."):
                results = retrieve_context(
                    question,
                    st.session_state.chunks,
                    st.session_state.index
                )

                answer = generate_answer(question, results)

                st.write(answer)

                st.markdown("**Sources:**")

                for result in results:
                    st.write(
                        f"📄 {result['source']} — Page {result['page']}"
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

else:
    st.info("Upload your PDFs and click Process PDFs to begin.")
