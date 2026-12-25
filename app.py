"""Streamlit interface for the shared retrieval-augmented generation pipeline."""
import streamlit as st

from modules.rag import RAGPipeline, create_rag_pipeline


@st.cache_resource
def load_rag_pipeline() -> RAGPipeline:
    """Initialize and reuse the indexed RAG pipeline across Streamlit reruns."""
    return create_rag_pipeline()


def main():
    st.set_page_config(page_title="Custom RAG System", layout="wide")
    st.title("Ghana Budget & Election RAG")
    st.caption("Answers are generated from retrieved passages and include passage-number citations.")

    pipeline = load_rag_pipeline()
    with st.form("question_form"):
        query = st.text_input(
            "Ask a question",
            placeholder="e.g. What was allocated to education in the 2025 budget?",
        )
        submitted = st.form_submit_button("Ask")

    if submitted and query.strip():
        with st.spinner("Retrieving evidence and preparing an answer..."):
            response = pipeline.ask(query.strip(), k=5)

        if response["supported"]:
            if response["generation_error"]:
                st.error(f"The language model is unavailable: {response['generation_error']}")
            elif response["answer"]:
                st.subheader("Answer")
                st.success(response["answer"])
            st.info("Verify each citation against the retrieved passages; citation checks do not prove entailment.")
        else:
            st.warning(
                f"{response['message']} Try asking about a budget item or an election result."
            )

        if response["results"]:
            st.subheader("Retrieved evidence")
            for index, document in enumerate(response["results"], start=1):
                with st.expander(
                    f"Passage [{index}] · {document.source} · score {document.combined_score:.4f}"
                ):
                    st.write(document.text)
                    st.caption(
                        f"Vector: {document.vector_score:.4f} | "
                        f"Keyword: {document.keyword_score:.4f} | "
                        f"Combined: {document.combined_score:.4f}"
                    )


if __name__ == "__main__":
    main()
