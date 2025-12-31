from typing import Optional, Any


class InMemoryCache:
    
    def __init__(self):
        self.cache = {}
        print("✓ In-memory cache initialized")
    
    def get(self, key: str) -> Optional[Any]:
        return self.cache.get(key)
    
    def set(self, key: str, value: Any, ex: Optional[int] = None) -> bool:
        self.cache[key] = value
        return True
    
    def delete(self, key: str) -> bool:
        if key in self.cache:
            del self.cache[key]
            return True
        return False
    
    def exists(self, key: str) -> bool:
        return key in self.cache
    
    def clear(self) -> bool:
        self.cache.clear()
        return True


def get_cache_client():
    return InMemoryCache()

