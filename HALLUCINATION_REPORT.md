# Bano Qabil RAG Assistant - Assignment 02 & Hallucination Analysis

**Student Name:** Aliyan  
**Instructor:** Sir Hasnain Shaikh  

## What Was Done
1. Loaded Bano Qabil knowledge base (`banoqabil_kb.json`) and generated 768-dimensional vector embeddings.
2. Upserted **233 chunks** into Pinecone index (`banoqabil-rag-index`).
3. Built and ran the RAG Assistant (`banoqabil_rag.py`) using Groq (`openai/gpt-oss-20b`) with source URL citations.
4. Tested the assistant with Bano Qabil queries to identify hallucinations and retrieval gaps.

---

## Identified Hallucinations & Retrieval Gaps

### 1. Contradictory Denial About Course Existence ("Generative AI" Course)
- **Query:** `What is the fee structure and exact class timings for Bano Qabil Generative AI course?`
- **Assistant Response:** *"I'm sorry, but I don't have any information on a 'Bano Qabil Generative AI' course..."*
- **Why this is a Hallucination / Error:** In the previous query, the assistant itself retrieved `https://banoqabil.pk/courses/generative-ai-6a649b594db7466be67c5832` as a source, and in the first query it stated all Bano Qabil courses are **100% free**. Because `top_k=4` retrieved unrelated course pages (`ai-for-everyone`, `essentials-for-ai-prompt-mastery`) instead of the Generative AI page, the LLM falsely claimed the course does not exist in its knowledge base.

### 2. Incomplete Faculty Retrieval (Missing Instructor Name)
- **Query:** `Is Hasnain Shaikh a faculty member in Generative AI at Bano Qabil?`
- **Assistant Response:** Listed only 7 names (Kunal Kumar, Mirza Sarim Baig, etc.) and claimed *"no mention of Hasnain Shaikh"*.
- **Why this happens:** Fixed-size character chunking split the `https://banoqabil.pk/faculty` page across multiple chunks, so only partial faculty chunks were returned in `top_k=4`. The LLM assumed the partial list was the complete faculty roster and gave an inaccurate negative answer.

### 3. Over-confident Generalization / Formatting from Pre-training
- **Query:** `What courses are offered in Bano Qabil?`
- **Assistant Response:** Mentioned *"Bano Qabil's course portfolio (as of the latest 5.0 curriculum)"* and categorized items with extra details not strictly separated by the retrieved chunks, mixing general knowledge with retrieved context.
