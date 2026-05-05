from src.data import load_data, build_documents
from src.llm import OllamaLLM
from src.agents.query_agent import QueryAgent
from src.agents.answer_agent import AnswerAgent
from src.agents.reviewer_agent import ReviewerAgent
from src.retrieval import Retriever
from src.pipeline import Pipeline
from src.evaluation import load_ground_truth, evaluate


def debug_single_query(pipeline):
    print("\n=== DEBUG SINGLE QUERY ===")

    query = "Based on 2022–2024 performance, who had the better 2025 season: Josh Allen or Patrick Mahomes?"

    result = pipeline.run(query)

    print("\nFINAL RESULT:")
    print("Winner:", result["final"].winner)
    print("Confidence:", result["final"].confidence)

    print("\nREVIEW:")
    print("Verdict:", result["review"])
    print("Reason:", result["review_reason"])

    print("\nREASONING:")
    print(result["final"].reason)


def main():
    llm = OllamaLLM()

    # --- agents ---
    query_agent = QueryAgent(llm)
    answer_agent = AnswerAgent(llm)
    reviewer_agent = ReviewerAgent(llm)

    # --- data ---
    train_df, _ = load_data()
    documents = build_documents(train_df)

    # --- retrieval ---
    retriever = Retriever(documents)

    # --- pipeline (NO retry logic inside) ---
    pipeline = Pipeline(
        query_agent,
        retriever,
        answer_agent,
        reviewer_agent
    )

    # --- debug ---
    debug_single_query(pipeline)

    # --- evaluation ---
    ground_truth = load_ground_truth()

    df, summary = evaluate(
        query_agent,
        retriever,
        answer_agent,
        ground_truth,
        pipeline=pipeline,
        batch_size=10
    )

    print("\n=== SUMMARY ===")
    print(summary)

    print("\n=== SAMPLE RESULTS ===")
    print(df[["query", "predicted", "correct", "confidence", "review"]].head())

    print("\n=== REVIEW STATS ===")
    print(df["review"].value_counts())

    print("\n=== REVIEW vs ACCURACY ===")
    print(df.groupby(["review", "accuracy"]).size())

    print("\n=== WRONG PREDICTIONS ===")
    print(df[df["accuracy"] == 0][["query", "predicted", "correct", "confidence", "review"]])


if __name__ == "__main__":
    main()