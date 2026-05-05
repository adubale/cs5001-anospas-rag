from src.data import load_data, build_documents
from src.llm import OllamaLLM
from src.agents.query_agent import QueryAgent
from src.agents.answer_agent import AnswerAgent
from src.retrieval import Retriever
from src.evaluation import load_ground_truth, evaluate


def debug_single_query(query_agent, retriever, answer_agent):
    print("\n=== DEBUG SINGLE QUERY ===")

    query = "Based on 2022–2024 performance, who had the better 2025 season: Josh Allen or Patrick Mahomes?"

    plan = query_agent.plan(query)
    print("\nPLAN:", plan)

    docs = retriever.retrieve(plan)

    print("\nRETRIEVED DOCS:")
    for d in docs:
        print(f"{d['last_name']} {d['season']}")

    result = answer_agent.answer(query, docs)

    print("\nRESULT:")
    print("Winner:", result.winner)
    print("Confidence:", result.confidence)
    print("Reason:", result.reason)


def main():
    llm = OllamaLLM()

    query_agent = QueryAgent(llm)
    answer_agent = AnswerAgent(llm)

    # --- data ---
    train_df, test_df = load_data()
    documents = build_documents(train_df)

    # --- retrieval ---
    retriever = Retriever(documents)

    # --- DEBUG FIRST ---
    debug_single_query(query_agent, retriever, answer_agent)

    # --- evaluation ---
    ground_truth = load_ground_truth()
    df, summary = evaluate(query_agent, retriever, answer_agent, ground_truth)

    print("\n=== SUMMARY ===")
    print(summary)

    print("\n=== SAMPLE RESULTS ===")
    print(df[["query", "predicted", "correct", "confidence"]].head())

    print("\n=== FAILURES ===")
    print(df[df["accuracy"] == 0][["query", "predicted", "correct", "confidence"]])


if __name__ == "__main__":
    main()