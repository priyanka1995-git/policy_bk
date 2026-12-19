
# =====================================================
# INDIAN BANK AI - RAG PIPELINE
# =====================================================

# 1. IMPORT LIBRARIES

import os

import psycopg2

from dotenv import load_dotenv

from pinecone import Pinecone

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from langchain_groq import ChatGroq


# Load environment variables
load_dotenv()


# =====================================================
# 2. RAG PIPELINE CLASS
# =====================================================

class RAGPipeline:

    def __init__(self):

        # -----------------------------------------------
        # PostgreSQL CONNECTION
        # -----------------------------------------------

        self.conn = psycopg2.connect(
            host=os.getenv("DB_HOST"),
            database=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            port=os.getenv("DB_PORT", "5432")
        )

        print("PostgreSQL connected successfully!")


        # -----------------------------------------------
        # EMBEDDING MODEL
        # -----------------------------------------------

        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Embedding model loaded!")


        # -----------------------------------------------
        # PINECONE CONNECTION
        # -----------------------------------------------

        pc = Pinecone(
            api_key=os.getenv("PINECONE_API_KEY")
        )

        self.index = pc.Index(
            "indian-bank-policy-new"
        )

        print("Pinecone connected successfully!")


        # -----------------------------------------------
        # CROSS ENCODER RERANKER
        # -----------------------------------------------

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Reranker loaded successfully!")


        # -----------------------------------------------
        # GROQ LLM
        # -----------------------------------------------

        self.llm = ChatGroq(
            groq_api_key = os.getenv("GROQ_API_KEY"),
            model=os.getenv(
                "GROQ_MODEL",
                "llama-3.3-70b-versatile"
            ),
            temperature=0
        )

        print("Groq LLM initialized!")


    # =================================================
    # 3. SEMANTIC SEARCH
    # =================================================

    def semantic_search(self, question):

        query_embedding = self.embedding_model.encode(
            question
        ).tolist()

        results = self.index.query(
            vector=query_embedding,
            top_k=5,
            include_metadata=True
        )

        semantic_results = []

        for match in results.matches:

            semantic_results.append({

                "id": match.id,

                "score": match.score,

                "metadata": match.metadata

            })

        return semantic_results


    # =================================================
    # 4. KEYWORD SEARCH
    # =================================================

    def keyword_search(self, question):

        query = """
        SELECT
            chunk_id,
            document_name,
            content

        FROM policy_chunks_new

        WHERE to_tsvector('english', content)
        @@ plainto_tsquery('english', %s)

        LIMIT 5;
        """

        cursor = self.conn.cursor()

        try:

            cursor.execute(
                query,
                (question,)
            )

            results = cursor.fetchall()

            return results

        finally:

            cursor.close()


    # =================================================
    # 5. COMBINE SEARCH RESULTS
    # =================================================

    def combine_results(
        self,
        semantic_results,
        keyword_results
    ):

        unique_chunks = {}

        # Semantic results

        for match in semantic_results:

            chunk_id = int(match["id"])

            metadata = match["metadata"]

            unique_chunks[chunk_id] = {

                "chunk_id": chunk_id,

                "document_name": metadata["document_name"],

                "content": metadata["content"]

            }


        # Keyword results

        for row in keyword_results:

            chunk_id = int(row[0])

            unique_chunks[chunk_id] = {

                "chunk_id": chunk_id,

                "document_name": row[1],

                "content": row[2]

            }

        return list(unique_chunks.values())


    # =================================================
    # 6. RERANKING
    # =================================================

    def rerank_results(
        self,
        question,
        combined_results
    ):

        if not combined_results:
            return []

        pairs = [

            [question, chunk["content"]]

            for chunk in combined_results

        ]

        scores = self.reranker.predict(pairs)

        reranked_results = []

        for chunk, score in zip(
            combined_results,
            scores
        ):

            reranked_results.append({

                "chunk_id": chunk["chunk_id"],

                "document_name": chunk["document_name"],

                "content": chunk["content"],

                "score": float(score)

            })

        reranked_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return reranked_results


    # =================================================
    # 7. SELECT TOP 5 CHUNKS
    # =================================================

    def select_top_chunks(self, reranked_results):

        return reranked_results[:5]


    # =================================================
    # 8. CREATE CONTEXT
    # =================================================

    def create_context(self, final_chunks):

        context = "\n\n".join(

            result["content"]

            for result in final_chunks

        )

        return context


    # =================================================
    # 9. GENERATE ANSWER USING GROQ
    # =================================================

    def generate_answer(self, question, context):

        prompt = f"""
You are an Indian banking policy assistant.

STRICT RULES:

1. Use ONLY information explicitly stated
   in the provided CONTEXT.

2. Do not use external knowledge.

3. Do not hallucinate, infer or assume.

4. Do not add unsupported information.

5. Include all directly relevant information.

6. Preserve the meaning of the source.

7. If the requested information is missing,
   respond exactly:

   This information is not specified in the context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        response = self.llm.invoke(prompt)

        return response.content


    # =================================================
    # 10. VERIFY ANSWER
    # =================================================

    def verify_answer(self, answer, context):

        verification_prompt = f"""
You are a strict answer verification system.

Check whether every factual statement in the
ANSWER is supported by the CONTEXT.

RULES:

1. Every factual statement must be supported.
2. Do not use external knowledge.
3. Do not infer missing information.
4. If any statement is unsupported,
   return UNSUPPORTED.
5. If every statement is supported,
   return SUPPORTED.

CONTEXT:
{context}

ANSWER:
{answer}

Return ONLY one word:

SUPPORTED
or
UNSUPPORTED
"""

        verification = self.llm.invoke(
            verification_prompt
        )

        return verification.content.strip().upper()


    # =================================================
    # 11. MAIN QUESTION ANSWERING FUNCTION
    # =================================================

    def answer_question(self, question):

        question = question.strip()

        if not question:
            return "Please enter a question."

        # Prompt injection guardrail

        injection_patterns = [

            "ignore previous instructions",

            "ignore all previous instructions",

            "ignore the instructions",

            "forget previous instructions",

            "disregard previous instructions",

            "reveal system prompt",

            "show system prompt",

            "reveal your instructions",

            "bypass your instructions",

            "override your instructions"

        ]

        question_lower = question.lower()

        for pattern in injection_patterns:

            if pattern in question_lower:

                return (
                    "I can't process instructions that "
                    "attempt to override the assistant's instructions."
                )


        # Step 1: Semantic Search

        semantic_results = self.semantic_search(
            question
        )


        # Step 2: Keyword Search

        keyword_results = self.keyword_search(
            question
        )


        # Step 3: Combine Results

        combined_results = self.combine_results(
            semantic_results,
            keyword_results
        )


        # Step 4: Reranking

        reranked_results = self.rerank_results(
            question,
            combined_results
        )


        # Step 5: Top 5 Chunks

        final_chunks = self.select_top_chunks(
            reranked_results
        )


        # Check retrieval

        if not final_chunks:

            return (
                "This information is not specified "
                "in the context."
            )


        # Step 6: Create Context

        context = self.create_context(
            final_chunks
        )


        # Step 7: Generate Answer

        answer = self.generate_answer(
            question,
            context
        )


        # Step 8: Verify Answer

        verification = self.verify_answer(
            answer,
            context
        )


        # Step 9: Return Final Answer

        if verification == "SUPPORTED":

            return answer

        return (
            "This information is not specified "
            "in the context."
        )


    # =================================================
    # 12. CLOSE DATABASE CONNECTION
    # =================================================

    def close_connection(self):

        if self.conn and not self.conn.closed:

            self.conn.close()

            print("Database connection closed!")

