
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from src.retrieval import create_hybrid_retriever
from config import GOOGLE_API_KEY


def generate_answer(question):
    """Retrieve relevant report sections and generate an answer with page citations."""

    try:
        # Step 1: Validate question
        if not question or not question.strip():
            return "Please enter a question."

        # Step 2: Retrieve relevant documents
        retriever = create_hybrid_retriever()
        documents = retriever.invoke(question)

        if not documents:
            return "I could not find this information in the report."

        # Step 3: Prepare context with PDF page numbers
        context_parts = []
        seen_documents = set()

        for document in documents:
            content = document.page_content.strip()

            # Avoid sending identical chunks more than once
            if not content or content in seen_documents:
                continue

            seen_documents.add(content)

            page = document.metadata.get("page")

            if page is not None:
                page_number = int(page) + 1
                source = f"[Page {page_number}]"
            else:
                source = "[Page unknown]"

            context_parts.append(
                f"{source}\n{content}"
            )

        if not context_parts:
            return "I could not find readable information in the report."

        context = "\n\n".join(context_parts)

        # Step 4: Initialize Gemini
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=GOOGLE_API_KEY
        )

        # Step 5: Create prompt
        prompt = ChatPromptTemplate.from_template(
            """
            You are an expert assistant for the
            Invest Telangana Global Summit 2026 report.

            Answer the user's question using ONLY the supplied report context.

            Important instructions:

            1. Give a clear and direct answer.
            2. Do not invent facts, amounts, or figures.
            3. For investment questions, compare investment amounts
               across sectors before identifying the highest.
            4. Do not confuse investment amounts with projected jobs.
            5. A sector having the highest number of jobs does not
               mean it received the highest investment.
            6. Distinguish overall investment commitments,
               sector pipelines, and individual MoU amounts.
            7. Include relevant figures in your answer.
            8. Cite the actual PDF page numbers shown in the context.
            9. Use citations like [Page 1] or [Page 2].
            10. If the context does not contain enough information,
                say that the report context does not provide enough
                information to answer.

            Report Context:
            {context}

            User Question:
            {question}

            Answer:
            """
        )

        # Step 6: Generate answer
        chain = prompt | llm

        response = chain.invoke({
            "context": context,
            "question": question
        })

        # Step 7: Extract response text
        answer = response.content

        if isinstance(answer, list):
            text_parts = []

            for item in answer:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

            answer = "\n".join(text_parts)

        if not isinstance(answer, str) or not answer.strip():
            return "I could not generate an answer from the report."

        return answer.strip()

    except Exception as e:
        print(f"Error generating answer: {e}")
        return "Sorry, an error occurred while generating the answer."


if __name__ == "__main__":

    question = "Which sector received the highest investment?"

    answer = generate_answer(question)

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)
