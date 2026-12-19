
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline

load_dotenv()

rag = RAGPipeline()

try:
    question = "What are the international transfer policies?"

    # Step 1: Semantic search
    semantic_results = rag.semantic_search(question)

    # Step 2: Keyword search
    keyword_results = rag.keyword_search(question)

    # Step 3: Combine results
    combined_results = rag.combine_results(
        semantic_results,
        keyword_results
    )

    # Step 4: Rerank results
    reranked_results = rag.rerank_results(
        question,
        combined_results
    )

    # Step 5: Select top chunks
    top_chunks = rag.select_top_chunks(
        reranked_results
    )

    # Step 6: Create context
    context = rag.create_context(top_chunks)

    # Step 7: Print retrieved context
    print("\n" + "=" * 60)
    print("RETRIEVED CONTEXT")
    print("=" * 60)
    print(context)

    # Step 8: Generate and verify answer
    answer = rag.answer_question(question)

    print("\n" + "=" * 60)
    print("QUESTION")
    print("=" * 60)
    print(question)

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)
    print(answer)

finally:
    rag.close_connection()
