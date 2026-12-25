"""Streamlit interface for the shared retrieval-augmented generation pipeline."""
import streamlit as st

from modules.rag import RAGPipeline, create_rag_pipeline


@st.cache_resource
def load_rag_pipeline() -> RAGPipeline:
    """Initialize and reuse the indexed RAG pipeline across Streamlit reruns."""
    return create_rag_pipeline()


def submit_question() -> None:
    """Queue a committed input so reruns don't repeat model generation."""
    st.session_state["submitted_question"] = st.session_state["question_input"].strip()
    st.session_state["rag_response"] = None


def main():
    st.set_page_config(page_title="Custom RAG System", layout="wide")
    st.title("Ghana Budget & Election RAG")
    st.caption("Answers are generated from retrieved passages and include passage-number citations.")

    pipeline = load_rag_pipeline()
    with st.container(border=True):
        st.text_input(
            "Ask a question",
            placeholder="e.g. What was allocated to education in the 2025 budget?",
            key="question_input",
            on_change=submit_question,
        )

    if "submitted_question" in st.session_state:
        submitted_question = st.session_state.pop("submitted_question")
        if submitted_question:
            with st.spinner("Retrieving evidence and preparing an answer..."):
                st.session_state["rag_response"] = pipeline.ask(submitted_question, k=5)

    response = st.session_state.get("rag_response")
    if response:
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
