from langchain_ollama import ChatOllama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory


def build_qa_chain(vector_store):
    """Build a conversational QA chain with memory (local Ollama LLM)."""

    llm = ChatOllama(
        model="qwen2:7b",
        temperature=0.2,
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        k=5,
        output_key="answer",
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        verbose=True,
    )

    return chain


def ask_question(chain, question: str) -> str:
    """Ask a question and get an answer."""
    response = chain.invoke({"question": question})
    return response["answer"]
