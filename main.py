# main.py

from src.data import load_data, build_documents
from src.llm import OllamaLLM
from src.agents.query_agent import QueryAgent
from src.retrieval import Retriever



def main():
    # --- load + build ---
    qb_stats = load_data()
    documents = build_documents(qb_stats)

    # --- init components ---
    llm = OllamaLLM()
    query_agent = QueryAgent(llm)
    retriever = Retriever(documents)

    # --- test query ---
    query = "Who was better, Josh Allen or Patrick Mahomes in 2023?"

    plan = query_agent.plan(query)
    docs = retriever.retrieve(plan)

    print("\nQUERY PLAN:")
    print(plan)

    print("\nTOP DOCUMENTS:")
    for d in docs:
        print(d["id"])


if __name__ == "__main__":
    main()