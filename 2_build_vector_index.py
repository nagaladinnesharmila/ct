import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings

load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)


def create_vector_index(session):
    print("\n🔍 Creating vector index...")
    session.run("""
    CREATE VECTOR INDEX cbs_node_embeddings IF NOT EXISTS
    FOR (n:CBSNode)
    ON (n.embedding)
    OPTIONS {
        indexConfig: {
            `vector.dimensions`: 1536,
            `vector.similarity_function`: 'cosine'
        }
    }
    """)
    print("  ✅ Vector index created")


def embed_nodes(session):
    print("\n🧠 Generating embeddings for nodes...")

    result = session.run("""
    MATCH (n:CBSNode)
    WHERE n.embedding IS NULL
    RETURN n.nodeId AS nodeId,
           n.label AS label,
           n.description AS description
    """)

    nodes = list(result)
    print(f"  Found {len(nodes)} nodes to embed")

    for i, node in enumerate(nodes):
        text = f"{node['label']} - {node['description']}"
        vector = embeddings.embed_query(text)

        session.run("""
        MATCH (n:CBSNode {nodeId: $nodeId})
        SET n.embedding = $embedding
        """, {
            "nodeId": node["nodeId"],
            "embedding": vector
        })

        if i % 10 == 0:
            print(f"  Processed {i}/{len(nodes)} nodes...")

    print("  ✅ Embeddings completed")


def main():
    print("=" * 55)
    print("  Control Tower — Vector Index Builder")
    print("=" * 55)

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    # FIX 1: corrected database name from "hsbckg" to "kgrag"
    with driver.session(database="kgrag") as session:
        create_vector_index(session)
        embed_nodes(session)

    driver.close()
    print("\n✅ Done!")


if __name__ == "__main__":
    main()