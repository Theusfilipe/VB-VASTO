from adaptive_ai.resources.resource import Resource


class Inventory:
    """A unit-capacity container; items retain their individual nutritional values."""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("Inventory capacity cannot be negative")
        self._capacity = capacity
        self._items: list[Resource] = []

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._items)

    def add(self, resource: Resource) -> bool:
        if len(self) + resource.quantity > self.capacity:
            return False
        unit = Resource(resource.resource_type, 1, resource.nutritional_value)
        self._items.extend([unit] * resource.quantity)
        return True

    def consume(self, resource_type: str) -> Resource | None:
        items = self.consume_many(resource_type, 1)
        return items[0] if items else None

    def consume_many(self, resource_type: str, limit: int) -> tuple[Resource, ...]:
        if limit < 1:
            raise ValueError("Consume limit must be positive")
        consumed: list[Resource] = []
        index = 0
        while index < len(self._items) and len(consumed) < limit:
            if self._items[index].resource_type == resource_type:
                consumed.append(self._items.pop(index))
            else:
                index += 1
        return tuple(consumed)

    def set_capacity(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("Inventory capacity cannot be negative")
        self._capacity = capacity
        del self._items[capacity:]
