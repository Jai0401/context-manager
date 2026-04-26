"""
Abstract storage backend and in-memory implementation.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from datetime import datetime


class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    @abstractmethod
    def add(self, id: str, memory_type: str, content: str, tags: List[str], embedding: Optional[bytes] = None) -> None:
        pass

    @abstractmethod
    def get(self, id: str) -> Optional[Dict[str, Any]]:
        pass

    @abstractmethod
    def search(self, query: str, memory_type: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def get_all(self, memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def stats(self) -> Dict[str, int]:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass

    @abstractmethod
    def touch(self, id: str) -> None:
        pass


class MemoryStorage(StorageBackend):
    """
    In-memory storage for ephemeral agents.
    Does not persist — all data lives in RAM.
    """

    def __init__(self):
        self._memories: Dict[str, Dict[str, Any]] = {}

    def add(self, id: str, memory_type: str, content: str, tags: List[str], embedding: Optional[bytes] = None) -> None:
        self._memories[id] = {
            "id": id,
            "type": memory_type,
            "content": content,
            "tags": ",".join(tags) if tags else "",
            "tags_list": tags,
            "created_at": datetime.now().isoformat(),
            "last_accessed": datetime.now().isoformat(),
            "access_count": 0,
            "embedding": embedding,
        }

    def get(self, id: str) -> Optional[Dict[str, Any]]:
        if id in self._memories:
            self.touch(id)
            return self._memories[id]
        return None

    def search(self, query: str, memory_type: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        keywords = query.lower().split()
        results = []
        for mem in self._memories.values():
            if memory_type and mem["type"] != memory_type:
                continue
            content_lower = mem["content"].lower()
            tags_lower = mem["tags"].lower()
            if any(kw in content_lower or kw in tags_lower for kw in keywords):
                self.touch(mem["id"])
                results.append(self._memories[mem["id"]])
        return results[:limit]

    def get_all(self, memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if memory_type:
            return [m for m in self._memories.values() if m["type"] == memory_type]
        return list(self._memories.values())

    def stats(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"SHORT_TERM": 0, "LONG_TERM": 0, "SYSTEM": 0, "total": 0}
        for mem in self._memories.values():
            t = mem["type"]
            if t in counts:
                counts[t] += 1
            counts["total"] += 1
        return counts

    def clear(self) -> None:
        self._memories.clear()

    def touch(self, id: str) -> None:
        if id in self._memories:
            self._memories[id]["last_accessed"] = datetime.now().isoformat()
            self._memories[id]["access_count"] += 1
