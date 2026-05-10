"""
RAG Engine – ChromaDB + Sentence-Transformers ile semantik arama motoru.

Her yemek, tüm alanlarını birleştiren zengin metin dokümanı olarak ChromaDB'ye
indekslenir. Serbest dil sorguları (ör: "şeker hastaları ne yemeli",
"hafif akşam yemeği öner") en yakın N yemeği döndürür.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent.parent
DISHES_PATH = ROOT / "turk_yemekleri.json"
CHROMA_DIR = Path(__file__).parent / "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "turk_yemekleri"


def _build_document(item: dict) -> str:
    """Bir yemek kaydından ChromaDB'ye indekslenecek zengin metin dokümanı oluşturur."""
    allergens = item.get("allergens", "")
    if isinstance(allergens, list):
        allergens = ", ".join(allergens)

    parts = [
        f"{item['display_name']}.",
        f"{item.get('category', '')} kategorisinde.",
        f"{item.get('calories_per_100g', '')} kcal/100g.",
        f"{item.get('protein_g', '')}g protein, {item.get('fat_g', '')}g yağ, "
        f"{item.get('carb_g', '')}g karbonhidrat, {item.get('fiber_g', '')}g lif.",
        f"Diyet uygunluğu: {item.get('diet_suitability', '')}",
        f"Sağlık notu: {item.get('health_tips', '')}",
    ]
    if allergens:
        parts.append(f"Alerjen: {allergens}.")
    region = item.get("region", "")
    if region:
        parts.append(f"Bölge: {region}.")

    return " ".join(parts)


class RAGEngine:
    def __init__(
        self,
        dishes_path: Path = DISHES_PATH,
        chroma_dir: Path = CHROMA_DIR,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        print("[RAG] Embedding modeli yukleniyor...")
        self.embedder = SentenceTransformer(embedding_model)
        print("[RAG] Embedding modeli hazir.")

        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self._dishes_path = dishes_path
        self._dish_map: Dict[str, dict] = {}

        self._load_dishes()
        self._ensure_indexed()

    def _load_dishes(self):
        raw = json.loads(self._dishes_path.read_text(encoding="utf-8"))
        for item in raw:
            self._dish_map[item["id"]] = item

    def _ensure_indexed(self):
        """Koleksiyonda yemek sayısı eşleşmiyorsa yeniden indeksle."""
        existing = self._collection.count()
        if existing >= len(self._dish_map):
            print(f"[RAG] ChromaDB'de {existing} dokuman mevcut, yeniden indeksleme gereksiz.")
            return

        print(f"[RAG] {len(self._dish_map)} yemek indeksleniyor...")

        ids = []
        documents = []
        metadatas = []

        for dish_id, item in self._dish_map.items():
            doc = _build_document(item)
            ids.append(dish_id)
            documents.append(doc)
            metadatas.append({
                "display_name": item["display_name"],
                "category": item.get("category", ""),
                "calories_per_100g": item.get("calories_per_100g", 0),
                "protein_g": float(item.get("protein_g", 0)),
                "region": item.get("region", ""),
            })

        embeddings = self.embedder.encode(documents, show_progress_bar=True).tolist()

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"[RAG] Indeksleme tamamlandi: {len(ids)} dokuman.")

    def query(self, question: str, n_results: int = 5) -> List[dict]:
        """
        Soruya semantik olarak en yakın N yemeği döndürür.

        Her sonuç: {"id", "display_name", "category", "distance", "document"}
        """
        q_embedding = self.embedder.encode([question]).tolist()

        results = self._collection.query(
            query_embeddings=q_embedding,
            n_results=min(n_results, len(self._dish_map)),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[dict] = []
        if not results["ids"] or not results["ids"][0]:
            return hits

        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            hits.append({
                "id": doc_id,
                "display_name": meta.get("display_name", doc_id),
                "category": meta.get("category", ""),
                "distance": results["distances"][0][i] if results["distances"] else 0.0,
                "document": results["documents"][0][i] if results["documents"] else "",
            })

        return hits

    def get_context_text(self, question: str, n_results: int = 3) -> str:
        """Sorguya en yakın yemeklerin bilgilerini mT5'e verilecek bağlam metni olarak döndürür."""
        hits = self.query(question, n_results=n_results)
        if not hits:
            return ""

        context_parts = []
        for hit in hits:
            context_parts.append(hit["document"])

        return " | ".join(context_parts)

    def get_dish_data(self, dish_id: str) -> Optional[dict]:
        """dish_id ile ham yemek verisini döndürür."""
        return self._dish_map.get(dish_id)
