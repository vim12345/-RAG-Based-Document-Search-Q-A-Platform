# import streamlit as st
# import requests

# BACKEND_URL = "http://127.0.0.1:8000"

# st.set_page_config(page_title="RAG Document Q&A")
# st.title("📄 RAG-Based Document Q&A")

# uploaded_file = st.file_uploader(
#     "Upload PDF or HTML",
#     type=["pdf", "html", "htm"]
# )

# if uploaded_file:
#     with st.spinner("Uploading & indexing..."):
#         res = requests.post(
#             f"{BACKEND_URL}/upload",
#             files={"file": uploaded_file}
#         )

#     if res.status_code == 200:
#         st.success(res.json()["message"])
#     else:
#         st.error("Upload failed")


# st.divider()
# question = st.text_input("Ask a question")

# if st.button("Ask") and question:
#     with st.spinner("Thinking..."):
#         res = requests.post(
#             f"{BACKEND_URL}/ask",
#             params={"question": question}
#         )

#     if res.status_code == 200:
#         st.subheader("Answer")
#         st.write(res.json()["answer"])
#     else:
#         st.error("Failed to get answer")

import streamlit as st
import requests

# ---------------- CONFIG ----------------
BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG Document Q&A",
    layout="centered"
)

# ---------------- HEADER ----------------
st.markdown(
    """
    <h2 style='text-align: center;'>📄 RAG Document Q&A</h2>
    <p style='text-align: center; color: gray;'>
    Upload a document and ask questions from it
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- UPLOAD SECTION ----------------
st.subheader("📤 Upload Document")

uploaded_file = st.file_uploader(
    "Choose a PDF or HTML file",
    type=["pdf", "html", "htm"]
)

if uploaded_file:
    with st.spinner("Uploading & indexing document..."):
        res = requests.post(
            f"{BACKEND_URL}/upload",
            files={"file": uploaded_file}
        )

    if res.status_code == 200:
        try:
            data = res.json()
            st.success(data.get("message", "Document uploaded successfully"))
        except Exception:
            st.error("Backend returned invalid response")
    else:
        st.error("❌ Upload failed")

# ---------------- QUESTION SECTION ----------------
st.divider()
st.subheader("❓ Ask a Question")

question = st.text_input(
    "Type your question here",
    placeholder="e.g. What is AMI in AWS?"
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.spinner("Thinking..."):
            res = requests.post(
                f"{BACKEND_URL}/ask",
                params={"question": question}
            )

        if res.status_code == 200:
            try:
                data = res.json()
                st.markdown("### ✅ Answer")
                st.write(data.get("answer", "No answer returned"))
            except Exception:
                st.error("Backend returned invalid response")
        else:
            st.error("❌ Failed to get answer")

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<p style='text-align:center; color:gray;'>Built with FastAPI + LangChain + Streamlit</p>",
    unsafe_allow_html=True
)
