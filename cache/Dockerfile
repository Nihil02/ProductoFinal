FROM golang:1.27-alpine AS builder

WORKDIR /src
COPY go.mod ./
RUN go mod download

COPY *.go ./
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /cache .

FROM alpine:3.21

RUN adduser -D -H -s /sbin/nologin appuser
WORKDIR /app

COPY --from=builder /cache /app/cache
RUN chown appuser:appuser /app/cache

USER appuser

EXPOSE 8081

CMD ["/app/cache"]