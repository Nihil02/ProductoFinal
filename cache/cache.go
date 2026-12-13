package main

type Cache interface {
	Get(key string) ([]byte, bool)
	Put(key string, value []byte) bool
}

type entry struct {
	key   string
	value []byte
}
