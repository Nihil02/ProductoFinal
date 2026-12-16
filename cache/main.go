package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

type keyNotifier struct {
	mu      sync.Mutex
	waiters map[string]map[chan []byte]struct{}
}

func newKeyNotifier() *keyNotifier {
	return &keyNotifier{
		waiters: make(map[string]map[chan []byte]struct{}),
	}
}

func (n *keyNotifier) Subscribe(key string) chan []byte {
	ch := make(chan []byte, 1)
	n.mu.Lock()
	if n.waiters[key] == nil {
		n.waiters[key] = make(map[chan []byte]struct{})
	}
	n.waiters[key][ch] = struct{}{}
	n.mu.Unlock()
	return ch
}

func (n *keyNotifier) Unsubscribe(key string, ch chan []byte) {
	n.mu.Lock()
	if subs, ok := n.waiters[key]; ok {
		delete(subs, ch)
		if len(subs) == 0 {
			delete(n.waiters, key)
		}
	}
	n.mu.Unlock()
}

func (n *keyNotifier) Notify(key string, val []byte) {
	n.mu.Lock()
	subs := n.waiters[key]
	delete(n.waiters, key)
	n.mu.Unlock()

	for ch := range subs {
		select {
		case ch <- val:
		default:
		}
	}
}

func getEnvInt(key string, defaultVal int) int {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return defaultVal
	}
	val, err := strconv.Atoi(raw)
	if err != nil || val < 0 {
		log.Printf("[Cache] Valor inválido para %s=%q, usando valor por defecto %d", key, raw, defaultVal)
		return defaultVal
	}
	return val
}

func recognizerHealthURL(recognizeURL string) string {
	u, err := url.Parse(recognizeURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return ""
	}
	u.Path = "/health"
	u.RawQuery = ""
	return u.String()
}

func checkRecognizerHealth(client *http.Client, healthURL string) bool {
	if healthURL == "" {
		return false
	}
	resp, err := client.Get(healthURL)
	if err != nil {
		log.Printf("[Cache] Reconocedor no disponible (%s): %v — desactivando envío a recognize", healthURL, err)
		return false
	}
	defer resp.Body.Close()

	var body struct {
		Status string `json:"status"`
	}
	if resp.StatusCode == http.StatusOK && json.NewDecoder(resp.Body).Decode(&body) == nil && body.Status == "ok" {
		log.Printf("[Cache] Reconocedor disponible en %s", healthURL)
		return true
	}
	log.Printf("[Cache] Reconocedor respondió estado inesperado en %s (HTTP %d) — desactivando envío a recognize", healthURL, resp.StatusCode)
	return false
}

func recognizePlate(client *http.Client, recognizerURL string, imgBytes []byte) (map[string]any, error) {
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("file", "plate.png")
	if err != nil {
		return nil, err
	}
	if _, err := part.Write(imgBytes); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}

	resp, err := client.Post(recognizerURL, writer.FormDataContentType(), &body)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	var result map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	return result, nil
}

func enrichWithRecognition(client *http.Client, recognizerURL string, raw []byte) []byte {
	if recognizerURL == "" {
		return raw
	}

	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return raw
	}

	plates, ok := payload["plates"].([]any)
	if !ok || len(plates) == 0 {
		return raw
	}

	for _, item := range plates {
		plate, ok := item.(map[string]any)
		if !ok {
			continue
		}
		b64, ok := plate["data_b64"].(string)
		if !ok || b64 == "" {
			continue
		}
		imgBytes, err := base64.StdEncoding.DecodeString(b64)
		if err != nil {
			continue
		}
		rec, err := recognizePlate(client, recognizerURL, imgBytes)
		if err != nil {
			log.Printf("[Cache] Error consultando reconocedor: %v", err)
			continue
		}
		plate["recognition"] = rec
	}

	enriched, err := json.Marshal(payload)
	if err != nil {
		return raw
	}
	return enriched
}

func main() {
	capacity := getEnvInt("CACHE_CAPACITY", 32)
	slotSize := getEnvInt("CACHE_SLOT_SIZE", 1024*1024)
	var cache Cache = NewLRUCache(capacity, slotSize)
	notifier := newKeyNotifier()
	httpClient := &http.Client{Timeout: 30 * time.Second}
	healthClient := &http.Client{Timeout: 5 * time.Second}

	producerURL := strings.TrimRight(os.Getenv("PRODUCER_URL"), "/")
	if producerURL == "" {
		producerURL = "http://productor:8082"
	}

	recognizerURL := strings.TrimSpace(os.Getenv("RECOGNIZER_URL"))

	port := strings.TrimSpace(os.Getenv("PORT"))
	if port == "" {
		port = "8081"
	}

	log.Printf("[Cache] Configuración: capacity=%d slot_size=%d producer=%s recognizer=%s", capacity, slotSize, producerURL, recognizerURL)
	if !checkRecognizerHealth(healthClient, recognizerHealthURL(recognizerURL)) {
		recognizerURL = ""
	}

	mux := http.NewServeMux()

	mux.HandleFunc("GET /health", func(w http.ResponseWriter, req *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	mux.HandleFunc("HEAD /internal/{key}", func(w http.ResponseWriter, req *http.Request) {
		if _, ok := cache.Get(req.PathValue("key")); !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.WriteHeader(http.StatusOK)
	})

	mux.HandleFunc("PUT /internal/{key}", func(w http.ResponseWriter, req *http.Request) {
		body, err := io.ReadAll(req.Body)
		if err != nil {
			http.Error(w, "Error leyendo el body", http.StatusBadRequest)
			return
		}

		key := req.PathValue("key")
		if capacity > 0 && !cache.Put(key, body) {
			http.Error(w, "El archivo enviado supera el espacio del slot", http.StatusBadRequest)
			return
		}
		notifier.Notify(key, body)
		w.WriteHeader(http.StatusOK)
	})

	mux.HandleFunc("POST /upload", func(w http.ResponseWriter, req *http.Request) {
		file, header, err := req.FormFile("file")
		if err != nil {
			log.Printf("[Cache] Error %s", err)
			http.Error(w, "Error leyendo el archivo", http.StatusBadRequest)
			return
		}
		defer file.Close()

		imgBytes, err := io.ReadAll(file)
		if err != nil {
			log.Printf("[Cache] Error %s", err)
			http.Error(w, "Error leyendo bytes de la imagen", http.StatusBadRequest)
			return
		}

		sum := sha256.Sum256(imgBytes)
		key := hex.EncodeToString(sum[:])

		if val, ok := cache.Get(key); ok {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Cache", "HIT")
			w.Write(enrichWithRecognition(httpClient, recognizerURL, val))
			return
		}

		waitCh := notifier.Subscribe(key)
		defer notifier.Unsubscribe(key, waitCh)

		if val, ok := cache.Get(key); ok {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Cache", "HIT")
			w.Write(enrichWithRecognition(httpClient, recognizerURL, val))
			return
		}

		var body bytes.Buffer
		writer := multipart.NewWriter(&body)
		part, err := writer.CreateFormFile("file", header.Filename)
		if err != nil {
			http.Error(w, "Error preparando envío al productor", http.StatusInternalServerError)
			return
		}
		if _, err := part.Write(imgBytes); err != nil {
			http.Error(w, "Error preparando envío al productor", http.StatusInternalServerError)
			return
		}
		if err := writer.Close(); err != nil {
			http.Error(w, "Error preparando envío al productor", http.StatusInternalServerError)
			return
		}

		resp, err := httpClient.Post(producerURL+"/segment", writer.FormDataContentType(), &body)
		if err != nil {
			log.Printf("[Cache] Error %s", err)
			http.Error(w, "Error enviando imagen al productor", http.StatusBadGateway)
			return
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()

		if resp.StatusCode >= http.StatusBadRequest {
			http.Error(w, "Error enviando imagen al productor", http.StatusBadGateway)
			return
		}

		timer := time.NewTimer(10 * time.Second)
		defer timer.Stop()

		select {
		case <-req.Context().Done():
			return
		case <-timer.C:
			http.Error(w, "Timeout esperando resultado del consumidor", http.StatusGatewayTimeout)
			return
		case val := <-waitCh:
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Cache", "MISS")
			w.Write(enrichWithRecognition(httpClient, recognizerURL, val))
			return
		}
	})

	log.Printf("[Cache] Escuchando en http://localhost:%s", port)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
