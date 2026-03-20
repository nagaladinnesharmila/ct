from agent import agent

while True:
    q = input("\nAsk your question (or 'exit'): ")
    if q.lower() == "exit":
        break

    response = agent(q)
    print("\n💡 Answer:\n", response)