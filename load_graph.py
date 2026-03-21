import csv
import os
from collections import defaultdict
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# Map layer names → secondary Neo4j labels
LAYER_LABEL_MAP = {
    "IT_ASSET":    "IT_Asset",
    "APPLICATION": "Application",
    "CAPABILITY":  "Capability",
    "PROCESS":     "Process",
    "SERVICE":     "Service",
    "SLA":         "SLA",
    "CUSTOMER":    "Customer",
    "REG_OB":      "RegulatoryObligation",
    "REGULATOR":   "Regulator",
    "TXN_TYPE":    "TransactionType",
    "REVENUE":     "RevenueStream",
}


def load_nodes(session, nodes):
    print(f"\n📦 Loading {len(nodes)} nodes...")

    # Group nodes by layer so we can apply the right secondary label
    by_layer = defaultdict(list)
    for n in nodes:
        by_layer[n["layer"]].append(n)

    total = 0
    for layer, layer_nodes in by_layer.items():
        secondary = LAYER_LABEL_MAP.get(layer, "Unknown")
        query = f"""
        UNWIND $rows AS row
        MERGE (n:CBSNode {{nodeId: row.nodeId}})
        SET n:{secondary},
            n.label       = row.label,
            n.layer       = row.layer,
            n.description = row.description
        """
        session.run(query, rows=layer_nodes)
        total += len(layer_nodes)
        print(f"  ✅ {layer:15s} → {len(layer_nodes):3d} nodes  (label: {secondary})")

    print(f"\n  Total nodes loaded: {total}")


def load_relationships(session, rels):
    print(f"\n🔗 Loading {len(rels)} relationships...")

    # Group by relationship type for clean UNWIND batches
    by_type = defaultdict(list)
    for r in rels:
        by_type[r["relationshipType"]].append(r)

    total = 0
    for rel_type, rel_batch in by_type.items():
        query = f"""
        UNWIND $rows AS row
        MATCH (a:CBSNode {{nodeId: row.sourceId}})
        MATCH (b:CBSNode {{nodeId: row.targetId}})
        MERGE (a)-[:{rel_type}]->(b)
        """
        session.run(query, rows=rel_batch)
        total += len(rel_batch)
        print(f"  ✅ {rel_type:30s} → {len(rel_batch):3d} relationships")

    print(f"\n  Total relationships loaded: {total}")


def create_constraint(session):
    print("\n🔒 Creating uniqueness constraint on CBSNode.nodeId ...")
    session.run("""
        CREATE CONSTRAINT cbs_node_id_unique IF NOT EXISTS
        FOR (n:CBSNode) REQUIRE n.nodeId IS UNIQUE
    """)
    print("  ✅ Constraint ready")


def print_summary(session):
    print("\n📊 Final graph summary:")
    result = session.run("MATCH (n:CBSNode) RETURN n.layer AS layer, count(n) AS cnt ORDER BY layer")
    for row in result:
        print(f"  {row['layer']:20s}: {row['cnt']} nodes")

    result2 = session.run("MATCH ()-[r]->() RETURN count(r) AS total")
    print(f"\n  Total relationships in graph: {result2.single()['total']}")


def main():
    print("=" * 55)
    print("  Control Tower — Neo4j Graph Loader")
    print("=" * 55)

    # ── Read nodes.csv ──────────────────────────────────────
    nodes = []
    nodes_path = os.path.join("data", "nodes_data.csv")
    try:
        with open(nodes_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                nodes.append({
                    "nodeId":      row["nodeId"].strip(),
                    "label":       row["label"].strip(),
                    "layer":       row["layer"].strip(),
                    "description": row["description"].strip(),
                })
        print(f"\n📄 Read {len(nodes)} nodes from {nodes_path}")
    except FileNotFoundError:
        print(f"❌ ERROR: Could not find {nodes_path}")
        print("   Make sure nodes.csv is in the data/ folder.")
        return

    # ── Read relationships.csv ──────────────────────────────
    rels = []
    rels_path = os.path.join("data", "relationships_data.csv")
    try:
        with open(rels_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rels.append({
                    "sourceId":         row["sourceId"].strip(),
                    "targetId":         row["targetId"].strip(),
                    "relationshipType": row["relationshipType"].strip(),
                })
        print(f"📄 Read {len(rels)} relationships from {rels_path}")
    except FileNotFoundError:
        print(f"❌ ERROR: Could not find {rels_path}")
        print("   Make sure relationships.csv is in the data/ folder.")
        return

    # ── Connect to Neo4j ────────────────────────────────────
    print(f"\n🔌 Connecting to Neo4j at {NEO4J_URI} ...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print("  ✅ Connected successfully")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        print("   Check your NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env")
        return

    # ── Run all operations ──────────────────────────────────
    try:
        with driver.session(database="kgrag") as session:
            create_constraint(session)
            load_nodes(session, nodes)
            load_relationships(session, rels)
            print_summary(session)
    except Exception as e:
        print(f"\n❌ Error during graph loading: {e}")
    finally:
        driver.close()
        print("\n✅ Done. Neo4j connection closed.")
        print("=" * 55)


if __name__ == "__main__":
    main()