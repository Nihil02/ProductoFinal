from abc import ABC, abstractmethod


class Buffer(ABC):
    @abstractmethod
    def enqueue(self, payload) -> bool:
        pass

    @abstractmethod
    def dequeue(self):
        pass

    @abstractmethod
    def cleanup(self):
        pass
