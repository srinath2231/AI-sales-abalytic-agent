# AI Sales Analytics Agent (Single File)
# Tech: Agentic AI + Analytics + Workflow Automation

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# -----------------------------
# 1. DATA INGESTION
# -----------------------------
def ingest_sales_data():
    # Sample data (replace with CRM / Excel / DB)
    data = [
        {"region": "South India", "product": "Product A", "quarter": "Q2", "revenue": 120000},
        {"region": "South India", "product": "Product A", "quarter": "Q3", "revenue": 80000},
        {"region": "North India", "product": "Product B", "quarter": "Q3", "revenue": 150000},
        {"region": "East India", "product": "Product C", "quarter": "Q3", "revenue": 90000},
    ]
    return pd.DataFrame(data)

# -----------------------------
# 2. PARSING & NORMALIZATION
# -----------------------------
def normalize_data(df):
    df.columns = df.columns.str.lower()
    df["revenue"] = df["revenue"].fillna(0)
    return df

# -----------------------------
# 3. SEMANTIC EMBEDDINGS
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embeddings(texts):
    return embed_model.encode(texts, show_progress_bar=False)

# -----------------------------
# 4. VECTOR DATABASE
# -----------------------------
class VectorStore:
    def __init__(self, dim):
        self.index = faiss.IndexFlatL2(dim)
        self.metadata = []

    def add(self, vectors, metadata):
        self.index.add(np.array(vectors))
        self.metadata.extend(metadata)

    def search(self, query_vector, k=3):
        _, idx = self.index.search(np.array([query_vector]), k)
        return [self.metadata[i] for i in idx[0]]

# -----------------------------
# 5. ANALYTICS ENGINE
# -----------------------------
def revenue_summary(df):
    return df.groupby("region")["revenue"].sum()

def revenue_drop(df, region):
    r = df[df["region"] == region]
    trend = r.groupby("quarter")["revenue"].sum()
    return trend.diff()

# -----------------------------
# 6. AI SALES AGENT
# -----------------------------
class AISalesAgent:
    def __init__(self, df, vector_store):
        self.df = df
        self.vector_store = vector_store

    def answer(self, query):
        q_vec = create_embeddings([query])[0]
        context = self.vector_store.search(q_vec)

        if "revenue" in query.lower() and "drop" in query.lower():
            drop = revenue_drop(self.df, "South India")
            return {
                "answer": "Q3 revenue drop identified for South India",
                "metrics": drop.dropna().to_dict(),
                "context": context
            }

        if "revenue" in query.lower():
            summary = revenue_summary(self.df)
            return {
                "answer": "Revenue summary by region",
                "metrics": summary.to_dict(),
                "context": context
            }

        return {"answer": "Query understood, but no matching analytics found"}

# -----------------------------
# 7. MAIN EXECUTION
# -----------------------------
def main():
    # Load data
    df = normalize_data(ingest_sales_data())

    # Prepare semantic text
    texts = df.apply(
        lambda r: f"{r.region} {r.product} {r.quarter} revenue {r.revenue}",
        axis=1
    ).tolist()

    embeddings = create_embeddings(texts)

    store = VectorStore(dim=len(embeddings[0]))
    store.add(embeddings, df.to_dict(orient="records"))

    agent = AISalesAgent(df, store)

    # Example Queries
    print(agent.answer("Why did Q3 revenue drop in South India?"))
    print(agent.answer("Show revenue by region"))

if __name__ == "__main__":
    main()
