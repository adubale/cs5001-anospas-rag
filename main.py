# main.py

from src.data import load_data, build_documents
from src.llm import OllamaLLM
from src.agents.query_agent import QueryAgent
from src.agents.answer_agent import AnswerAgent
from src.retrieval import Retriever
from src.evaluation import load_ground_truth, evaluate


def main():
    llm = OllamaLLM()
    query_agent = QueryAgent(llm)
    qb_stats = load_data()
    documents = build_documents(qb_stats)
    retriever = Retriever(documents)
    answer_agent = AnswerAgent(llm)
    ground_truth = load_ground_truth()

    df, summary = evaluate(query_agent, retriever, answer_agent, ground_truth)

    print("\nSUMMARY:")
    print(summary)

    print("\nSAMPLE RESULTS:")
    print(df.head())


if __name__ == "__main__":
    main()