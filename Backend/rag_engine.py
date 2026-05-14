"""
RAG Engine – ChromaDB tabanli tek yemek eslestirme motoru.

Amac: serbest metin sorgusundan tek bir yemek eslestirmek ve
mT5'e verilecek minimal structured satir uretmek.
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
RAG_TOP_K = 1


def _safe_number(value, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_retrieval_line(item: dict) -> str:
    """mT5'e verilecek tek satirlik minimal structured veri."""
    name = (item.get("display_name") or "").strip()
    calories = int(_safe_number(item.get("calories_per_100g"), 0))
    protein = _safe_number(item.get("protein_g"), 0)
    fat = _safe_number(item.get("fat_g"), 0)
    carb = _safe_number(item.get("carb_g"), 0)
    if protein.is_integer():
        protein = int(protein)
    if fat.is_integer():
        fat = int(fat)
    if carb.is_integer():
        carb = int(carb)
    return (
        f"dish_name: {name} | calories: {calories} | protein: {protein} | "
        f"fat: {fat} | carb: {carb}"
    )


def _build_document(item: dict) -> str:
    """ChromaDB indeksleme dokumani (mT5'e dogrudan verilmez)."""
    allergens = item.get("allergens", "")
    if isinstance(allergens, list):
        allergens = ", ".join(allergens)

    parts = [
        f"{item['display_name']}.",
        f"{item.get('category', '')} kategorisinde.",
        f"{item.get('calories_per_100g', '')} kcal/100g.",
        f"{item.get('protein_g', '')}g protein, {item.get('fat_g', '')}g yag, "
        f"{item.get('carb_g', '')}g karbonhidrat, {item.get('fiber_g', '')}g lif.",
        f"Diyet uygunlugu: {item.get('diet_suitability', '')}",
        f"Saglik notu: {item.get('health_tips', '')}",
    ]
    if allergens:
        parts.append(f"Alerjen: {allergens}.")
    region = item.get("region", "")
    if region:
        parts.append(f"Bolge: {region}.")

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
        """Koleksiyonda yemek sayisi veya metadata uyumsuzsa yeniden indeksle."""
        existing = self._collection.count()
        needs_reindex = existing < len(self._dish_map)
        if not needs_reindex and existing:
            probe = self._collection.get(limit=1, include=["metadatas"])
            sample_meta = (probe.get("metadatas") or [None])[0]
            needs_reindex = not isinstance(sample_meta, dict) or "food_name" not in sample_meta

        if not needs_reindex:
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
                "food_name": item["display_name"],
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

    def _enrich_hit(self, hit: dict, *, match_type: str) -> dict:
        item = self._dish_map.get(hit["id"], {})
        if item:
            hit["structured_line"] = format_retrieval_line(item)
        else:
            hit["structured_line"] = format_retrieval_line({
                "display_name": hit.get("display_name", ""),
                "calories_per_100g": 0,
                "protein_g": 0,
                "fat_g": 0,
                "carb_g": 0,
            })
        hit["match_type"] = match_type
        return hit

    def query(
        self,
        question: str,
        n_results: int = RAG_TOP_K,
        *,
        food_name: Optional[str] = None,
    ) -> List[dict]:
        """Semantik arama; varsayilan top_k=1."""
        q_embedding = self.embedder.encode([question]).tolist()
        query_kwargs = {
            "query_embeddings": q_embedding,
            "n_results": min(max(n_results, 1), len(self._dish_map)),
            "include": ["documents", "metadatas", "distances"],
        }
        if food_name:
            query_kwargs["where"] = {"food_name": food_name}
            query_kwargs["n_results"] = 1

        results = self._collection.query(**query_kwargs)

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

    def match_food(self, question: str, food_name: Optional[str] = None) -> Optional[dict]:
        """Once exact match, bulunamazsa tek sonuclu semantic fallback."""
        if food_name:
            exact_hits = self.query(question, food_name=food_name)
            if exact_hits:
                return self._enrich_hit(exact_hits[0], match_type="exact")

        semantic_hits = self.query(question, n_results=RAG_TOP_K)
        if not semantic_hits:
            return None
        return self._enrich_hit(semantic_hits[0], match_type="semantic")

    def get_dish_data(self, dish_id: str) -> Optional[dict]:
        """dish_id ile ham yemek verisini dondurur."""
        return self._dish_map.get(dish_id)
