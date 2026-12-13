import json
import time
from multiprocessing import Semaphore, Value
from multiprocessing.shared_memory import SharedMemory

from buffer import Buffer


class RamBuffer(Buffer):
    def __init__(
        self,
        capacity=32,
        slot_size=512 * 1024,
    ):
        self.capacity = capacity
        self.slot_size = slot_size

        self.free = [Semaphore(1) for _ in range(capacity)]
        self.used = [Semaphore(0) for _ in range(capacity)]
        self.sizes = [Value("i", 0) for _ in range(capacity)]

        self.head = Value("i", 0)
        self.tail = Value("i", 0)

        self.transfer_time = Value("d", 0.0)
        self.dropped = Value("i", 0)

        self.slots = [self.create_slot(idx) for idx in range(capacity)]

    def create_slot(self, idx):
        name = f"shm_slot_{idx}"
        try:
            return SharedMemory(create=True, size=self.slot_size, name=name)
        except FileExistsError:
            old = SharedMemory(name=name)
            old.close()
            old.unlink()
            return SharedMemory(create=True, size=self.slot_size, name=name)

    def set_time(self, start):
        with self.transfer_time.get_lock():
            self.transfer_time.value += time.perf_counter() - start

    def enqueue(self, payload) -> bool:
        data = json.dumps(payload).encode("utf-8")
        size = len(data)
        if size > self.slot_size:
            with self.dropped.get_lock():
                self.dropped.value += 1
            return False

        if payload is None:
            with self.head.get_lock():
                idx = self.head.value
                self.head.value = (idx + 1) % self.capacity
            self.free[idx].acquire()
        else:
            with self.head.get_lock():
                idx = self.head.value
                if not self.free[idx].acquire(False):
                    with self.dropped.get_lock():
                        self.dropped.value += 1
                    return False
                self.head.value = (idx + 1) % self.capacity

        start = time.perf_counter()
        self.slots[idx].buf[:size] = data
        self.sizes[idx].value = size
        self.set_time(start)

        self.used[idx].release()
        return True

    def dequeue(self):
        with self.tail.get_lock():
            idx = self.tail.value
            self.tail.value = (idx + 1) % self.capacity

        self.used[idx].acquire()

        start = time.perf_counter()
        size = self.sizes[idx].value
        raw = bytes(self.slots[idx].buf[:size])
        self.set_time(start)

        self.free[idx].release()
        return json.loads(raw.decode("utf-8"))

    def cleanup(self):
        for shm in self.slots:
            shm.close()
            shm.unlink()
