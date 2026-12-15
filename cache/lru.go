package main

import (
	"container/list"
	"sync"
)

type LRUCache struct {
	mu       sync.Mutex
	capacity int
	slotSize int
	list     *list.List
	items    map[string]*list.Element
}

func NewLRUCache(capacity, slotSize int) *LRUCache {
	if capacity < 0 {
		capacity = 0
	}
	if slotSize < 0 {
		slotSize = 0
	}
	return &LRUCache{
		capacity: capacity,
		slotSize: slotSize,
		list:     list.New(),
		items:    make(map[string]*list.Element, capacity),
	}
}

func (cache *LRUCache) Get(key string) ([]byte, bool) {
	cache.mu.Lock()
	defer cache.mu.Unlock()

	elem, ok := cache.items[key]
	if !ok {
		return nil, false
	}

	cache.list.MoveToFront(elem)
	return elem.Value.(*entry).value, true
}

func (cache *LRUCache) Put(key string, value []byte) bool {
	if cache.capacity <= 0 || (cache.slotSize > 0 && len(value) > cache.slotSize) {
		return false
	}

	cache.mu.Lock()
	defer cache.mu.Unlock()

	if elem, ok := cache.items[key]; ok {
		elem.Value.(*entry).value = value
		cache.list.MoveToFront(elem)
		return true
	}

	if cache.list.Len() >= cache.capacity {
		oldest := cache.list.Back()
		delete(cache.items, oldest.Value.(*entry).key)
		cache.list.Remove(oldest)
	}

	elem := cache.list.PushFront(&entry{key: key, value: value})
	cache.items[key] = elem
	return true
}
