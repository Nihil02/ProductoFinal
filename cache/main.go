package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"os"
	"strings"
	"time"
)

func main() {
	var cache Cache = NewLRUCache(32, 1024*1024)
	httpClient := &http.Client{Timeout: 30 * time.Second}

	producerURL := strings.TrimRight(os.Getenv("PRODUCER_URL"), "/")
	if producerURL == "" {
		producerURL = "http://productor:8082"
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

		if !cache.Put(req.PathValue("key"), body) {
			http.Error(w, "El archivo enviado supera el espacio del slot", http.StatusBadRequest)
			return
		}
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
			w.Write(val)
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

		timeout := time.After(10 * time.Second)
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()

		for {
			select {
			case <-req.Context().Done():
				return
			case <-timeout:
				http.Error(w, "Timeout esperando resultado del consumidor", http.StatusGatewayTimeout)
				return
			case <-ticker.C:
				if val, ok := cache.Get(key); ok {
					w.Header().Set("Content-Type", "application/json")
					w.Write(val)
					return
				}
			}
		}
	})

	port := "8081"

	log.Printf("[Cache] Escuchando en http://localhost:%s", port)
	log.Fatal(http.ListenAndServe(":"+port, mux))
}
