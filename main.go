package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

type Config struct {
	Port              string
	WhisperBin        string
	FFmpegBin         string
	ModelDir          string
	ModelName         string
	ModelURL          string
	DefaultLanguage   string
	Threads           int
	MaxUploadBytes    int64
	MaxDurationSec    int
	RequestTimeoutSec int
	APIKey            string
}

type Server struct {
	cfg           Config
	startTime     time.Time
	mu            sync.Mutex // serializes whisper-cli runs to prevent OOM on low-RAM containers
	downloadMu    sync.Mutex
	busy          atomic.Bool
	totalRequests atomic.Int64
	totalErrors   atomic.Int64
	lastPeakRSSMB atomic.Uint64 // stored as uint64 (x100)
	httpClient    *http.Client
}

type WhisperJSON struct {
	Result struct {
		Language string `json:"language"`
	} `json:"result"`
	Transcription []struct {
		Timestamps struct {
			From string `json:"from"`
			To   string `json:"to"`
		} `json:"timestamps"`
		Offsets struct {
			From int64 `json:"from"`
			To   int64 `json:"to"`
		} `json:"offsets"`
		Text string `json:"text"`
	} `json:"transcription"`
}

type Segment struct {
	ID    int     `json:"id"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

type TranscriptionResponse struct {
	Text          string    `json:"text"`
	Language      string    `json:"language"`
	Task          string    `json:"task"`
	DurationSec   float64   `json:"duration_sec"`
	ProcessingSec float64   `json:"processing_sec"`
	PeakRSSMB     float64   `json:"peak_rss_mb"`
	Model         string    `json:"model"`
	Threads       int       `json:"threads"`
	Segments      []Segment `json:"segments,omitempty"`
}

type JSONTranscribeRequest struct {
	URL            string `json:"url"`
	Language       string `json:"language"`
	Task           string `json:"task"`
	Prompt         string `json:"prompt"`
	ResponseFormat string `json:"response_format"`
	Threads        int    `json:"threads"`
}

func envStr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil || n <= 0 {
		return fallback
	}
	return n
}

func loadConfig() Config {
	numCPU := envInt("WHISPER_THREADS", 0)
	if numCPU <= 0 {
		numCPU = 2
	}
	if numCPU > 8 {
		numCPU = 8
	}
	maxMB := int64(envInt("MAX_UPLOAD_MB", 25))
	return Config{
		Port:              envStr("PORT", "10000"),
		WhisperBin:        envStr("WHISPER_BIN", "whisper-cli"),
		FFmpegBin:         envStr("FFMPEG_BIN", "ffmpeg"),
		ModelDir:          envStr("MODEL_DIR", "/app/models"),
		ModelName:         envStr("WHISPER_MODEL", "base-q5_1"),
		ModelURL:          strings.TrimSpace(os.Getenv("WHISPER_MODEL_URL")),
		DefaultLanguage:   envStr("DEFAULT_LANGUAGE", "auto"),
		Threads:           numCPU,
		MaxUploadBytes:    maxMB << 20,
		MaxDurationSec:    envInt("MAX_DURATION_SEC", 300),
		RequestTimeoutSec: envInt("REQUEST_TIMEOUT_SEC", 180),
		APIKey:            strings.TrimSpace(os.Getenv("API_KEY")),
	}
}

func isBlockedIP(ip net.IP) bool {
	if ip == nil {
		return true
	}
	if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() || ip.IsMulticast() || ip.IsUnspecified() {
		return true
	}
	if ip4 := ip.To4(); ip4 != nil {
		if ip4[0] == 100 && ip4[1] >= 64 && ip4[1] <= 127 {
			return true
		}
	}
	return false
}

func newSafeHTTPClient() *http.Client {
	dialer := &net.Dialer{Timeout: 15 * time.Second, KeepAlive: 15 * time.Second}
	tr := &http.Transport{
		Proxy: nil,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			host, port, err := net.SplitHostPort(addr)
			if err != nil {
				return nil, err
			}
			ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
			if err != nil {
				return nil, err
			}
			if len(ips) == 0 {
				return nil, errors.New("no IP addresses resolved")
			}
			for _, ipAddr := range ips {
				if isBlockedIP(ipAddr.IP) {
					return nil, fmt.Errorf("blocked destination IP: %s", ipAddr.IP.String())
				}
			}
			return dialer.DialContext(ctx, network, net.JoinHostPort(ips[0].IP.String(), port))
		},
		MaxIdleConns:          10,
		IdleConnTimeout:       30 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
	}
	return &http.Client{
		Transport: tr,
		Timeout:   60 * time.Second,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return errors.New("unsupported redirect scheme")
			}
			return nil
		},
	}
}

func (s *Server) modelPath() string {
	name := strings.TrimSpace(s.cfg.ModelName)
	name = strings.TrimPrefix(name, "ggml-")
	name = strings.TrimSuffix(name, ".bin")
	if name == "" {
		name = "base-q5_1"
	}
	return filepath.Join(s.cfg.ModelDir, "ggml-"+name+".bin")
}

func (s *Server) ensureModel(ctx context.Context) (string, error) {
	path := s.modelPath()
	if fi, err := os.Stat(path); err == nil && fi.Size() > 1_000_000 {
		return path, nil
	}

	s.downloadMu.Lock()
	defer s.downloadMu.Unlock()

	if fi, err := os.Stat(path); err == nil && fi.Size() > 1_000_000 {
		return path, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", err
	}

	dlURL := s.cfg.ModelURL
	if dlURL == "" {
		base := filepath.Base(path)
		dlURL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/" + base
	}

	log.Printf("downloading model %s from %s", path, dlURL)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, dlURL, nil)
	if err != nil {
		return "", err
	}
	client := &http.Client{Timeout: 10 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("model download failed: HTTP %d", resp.StatusCode)
	}

	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return "", err
	}
	n, err := io.Copy(f, resp.Body)
	closeErr := f.Close()
	if err != nil {
		_ = os.Remove(tmp)
		return "", err
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return "", closeErr
	}
	if n < 1_000_000 {
		_ = os.Remove(tmp)
		return "", fmt.Errorf("downloaded model too small (%d bytes)", n)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return "", err
	}
	log.Printf("model ready: %s (%.1f MB)", path, float64(n)/(1024*1024))
	return path, nil
}

func readSelfRSSMB() float64 {
	b, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(b))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return round2(float64(pages*int64(os.Getpagesize())) / (1024 * 1024))
}

func readCgroupMemoryMB() (usedMB float64, limitMB float64) {
	if b, err := os.ReadFile("/sys/fs/cgroup/memory.current"); err == nil {
		if v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil {
			usedMB = round2(v / (1024 * 1024))
		}
	} else if b, err := os.ReadFile("/sys/fs/cgroup/memory/memory.usage_in_bytes"); err == nil {
		if v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil {
			usedMB = round2(v / (1024 * 1024))
		}
	}

	if b, err := os.ReadFile("/sys/fs/cgroup/memory.max"); err == nil {
		raw := strings.TrimSpace(string(b))
		if raw != "max" {
			if v, err := strconv.ParseFloat(raw, 64); err == nil && v > 0 && v < 1e15 {
				limitMB = round2(v / (1024 * 1024))
			}
		}
	} else if b, err := os.ReadFile("/sys/fs/cgroup/memory/memory.limit_in_bytes"); err == nil {
		if v, err := strconv.ParseFloat(strings.TrimSpace(string(b)), 64); err == nil && v > 0 && v < 1e15 {
			limitMB = round2(v / (1024 * 1024))
		}
	}
	return usedMB, limitMB
}

func wavDurationSec(path string) float64 {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	header := make([]byte, 12)
	if _, err := io.ReadFull(f, header); err != nil {
		return 0
	}
	if string(header[0:4]) != "RIFF" || string(header[8:12]) != "WAVE" {
		return 0
	}
	var byteRate uint32
	var dataSize uint32
	chunkHdr := make([]byte, 8)
	for {
		if _, err := io.ReadFull(f, chunkHdr); err != nil {
			break
		}
		id := string(chunkHdr[0:4])
		size := binary.LittleEndian.Uint32(chunkHdr[4:8])
		if id == "fmt " && size >= 16 {
			fmtBuf := make([]byte, size)
			if _, err := io.ReadFull(f, fmtBuf); err != nil {
				break
			}
			byteRate = binary.LittleEndian.Uint32(fmtBuf[8:12])
		} else if id == "data" {
			dataSize = size
			break
		} else {
			skip := int64(size)
			if size%2 == 1 {
				skip++
			}
			if _, err := f.Seek(skip, io.SeekCurrent); err != nil {
				break
			}
		}
	}
	if byteRate == 0 || dataSize == 0 {
		return 0
	}
	return round2(float64(dataSize) / float64(byteRate))
}

func round2(v float64) float64 {
	return float64(int64(v*100+0.5)) / 100
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func writeCORS(w http.ResponseWriter) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
}

func (s *Server) authOK(r *http.Request) bool {
	if s.cfg.APIKey == "" {
		return true
	}
	provided := strings.TrimSpace(r.Header.Get("X-API-Key"))
	if provided == "" {
		auth := strings.TrimSpace(r.Header.Get("Authorization"))
		if strings.HasPrefix(strings.ToLower(auth), "bearer ") {
			provided = strings.TrimSpace(auth[7:])
		}
	}
	if len(provided) != len(s.cfg.APIKey) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(provided), []byte(s.cfg.APIKey)) == 1
}

func sanitizeLang(lang string, fallback string) string {
	l := strings.ToLower(strings.TrimSpace(lang))
	if l == "" {
		l = strings.ToLower(strings.TrimSpace(fallback))
	}
	if l == "" {
		return "auto"
	}
	switch l {
	case "english":
		return "en"
	case "hindi":
		return "hi"
	case "hinglish":
		return "auto"
	}
	if len(l) > 10 {
		return "auto"
	}
	for _, c := range l {
		if !((c >= 'a' && c <= 'z') || c == '-') {
			return "auto"
		}
	}
	return l
}

func sanitizeTask(task string, forceTranslate bool) string {
	if forceTranslate {
		return "translate"
	}
	if strings.EqualFold(strings.TrimSpace(task), "translate") {
		return "translate"
	}
	return "transcribe"
}

func (s *Server) handleRoot(w http.ResponseWriter, r *http.Request) {
	writeCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if r.URL.Path != "/" {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"service": "whisper-hi-en-api",
		"engine":  "whisper.cpp (one-shot subprocess for minimal idle RAM)",
		"model":   s.cfg.ModelName,
		"endpoints": map[string]string{
			"GET /health":                   "Health check, model status, cgroup RAM & peak RSS",
			"GET /ui":                       "Minimal browser upload test UI",
			"POST /transcribe":              "Multipart (file/audio), JSON ({url, language, task, prompt}), or raw audio body",
			"POST /v1/audio/transcriptions": "OpenAI-compatible transcription endpoint",
			"POST /v1/audio/translations":   "OpenAI-compatible translate-to-English endpoint",
		},
		"auth_required": s.cfg.APIKey != "",
		"limits": map[string]any{
			"max_upload_mb":       s.cfg.MaxUploadBytes >> 20,
			"max_duration_sec":    s.cfg.MaxDurationSec,
			"request_timeout_sec": s.cfg.RequestTimeoutSec,
		},
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeCORS(w)
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	mp := s.modelPath()
	fi, err := os.Stat(mp)
	ready := err == nil && fi.Size() > 1_000_000
	var modelSizeMB float64
	if ready {
		modelSizeMB = round2(float64(fi.Size()) / (1024 * 1024))
	}
	usedMB, limitMB := readCgroupMemoryMB()
	lastPeak := float64(s.lastPeakRSSMB.Load()) / 100.0

	writeJSON(w, http.StatusOK, map[string]any{
		"status":              "ok",
		"model":               s.cfg.ModelName,
		"model_path":          mp,
		"model_ready":         ready,
		"model_size_mb":       modelSizeMB,
		"threads":             s.cfg.Threads,
		"busy":                s.busy.Load(),
		"server_rss_mb":       readSelfRSSMB(),
		"last_peak_rss_mb":    lastPeak,
		"cgroup_mem_used_mb":  usedMB,
		"cgroup_mem_limit_mb": limitMB,
		"uptime_sec":          round2(time.Since(s.startTime).Seconds()),
		"total_requests":      s.totalRequests.Load(),
		"total_errors":        s.totalErrors.Load(),
	})
}

func (s *Server) handleUI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	_, _ = w.Write([]byte(testUIHTML))
}

func (s *Server) handleTranscribe(forceTranslate bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		writeCORS(w)
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "POST required"})
			return
		}
		if !s.authOK(r) {
			writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "unauthorized"})
			return
		}

		s.totalRequests.Add(1)
		ctx, cancel := context.WithTimeout(r.Context(), time.Duration(s.cfg.RequestTimeoutSec)*time.Second)
		defer cancel()

		tmpDir, err := os.MkdirTemp("", "wh-*")
		if err != nil {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to create temp dir"})
			return
		}
		defer os.RemoveAll(tmpDir)

		rawPath := filepath.Join(tmpDir, "input")
		lang := s.cfg.DefaultLanguage
		task := sanitizeTask("", forceTranslate)
		prompt := ""
		respFmt := "json"
		threads := s.cfg.Threads

		ct := strings.ToLower(r.Header.Get("Content-Type"))
		r.Body = http.MaxBytesReader(w, r.Body, s.cfg.MaxUploadBytes+(2<<20))

		switch {
		case strings.HasPrefix(ct, "multipart/form-data"):
			if err := r.ParseMultipartForm(4 << 20); err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid multipart upload: " + err.Error()})
				return
			}
			file, header, err := r.FormFile("file")
			if err != nil {
				file, header, err = r.FormFile("audio")
			}
			if err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing 'file' or 'audio' field"})
				return
			}
			defer file.Close()
			if ext := filepath.Ext(header.Filename); len(ext) <= 8 {
				rawPath += ext
			}
			if err := saveLimitedFile(rawPath, file, s.cfg.MaxUploadBytes); err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
				return
			}
			if v := r.FormValue("language"); v != "" {
				lang = v
			}
			if v := r.FormValue("task"); v != "" && !forceTranslate {
				task = sanitizeTask(v, false)
			}
			prompt = strings.TrimSpace(r.FormValue("prompt"))
			if v := strings.ToLower(strings.TrimSpace(r.FormValue("response_format"))); v != "" {
				respFmt = v
			}
			if v, err := strconv.Atoi(strings.TrimSpace(r.FormValue("threads"))); err == nil && v >= 1 && v <= 8 {
				threads = v
			}

		case strings.HasPrefix(ct, "application/json"):
			var req JSONTranscribeRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body: " + err.Error()})
				return
			}
			if strings.TrimSpace(req.URL) == "" {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "missing 'url' in JSON body"})
				return
			}
			u, err := url.Parse(strings.TrimSpace(req.URL))
			if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "url must be http or https"})
				return
			}
			if err := s.downloadAudioURL(ctx, u.String(), rawPath); err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": "failed to download audio url: " + err.Error()})
				return
			}
			if req.Language != "" {
				lang = req.Language
			}
			if req.Task != "" && !forceTranslate {
				task = sanitizeTask(req.Task, false)
			}
			prompt = strings.TrimSpace(req.Prompt)
			if req.ResponseFormat != "" {
				respFmt = strings.ToLower(strings.TrimSpace(req.ResponseFormat))
			}
			if req.Threads >= 1 && req.Threads <= 8 {
				threads = req.Threads
			}

		default:
			if err := saveLimitedFile(rawPath, r.Body, s.cfg.MaxUploadBytes); err != nil {
				s.totalErrors.Add(1)
				writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
				return
			}
			q := r.URL.Query()
			if v := q.Get("language"); v != "" {
				lang = v
			}
			if v := q.Get("task"); v != "" && !forceTranslate {
				task = sanitizeTask(v, false)
			}
			prompt = strings.TrimSpace(q.Get("prompt"))
			if v := strings.ToLower(strings.TrimSpace(q.Get("response_format"))); v != "" {
				respFmt = v
			}
			if v, err := strconv.Atoi(strings.TrimSpace(q.Get("threads"))); err == nil && v >= 1 && v <= 8 {
				threads = v
			}
		}

		lang = sanitizeLang(lang, s.cfg.DefaultLanguage)
		if len(prompt) > 400 {
			prompt = prompt[:400]
		}

		s.mu.Lock()
		s.busy.Store(true)
		defer func() {
			s.busy.Store(false)
			s.mu.Unlock()
		}()

		start := time.Now()
		modelPath, err := s.ensureModel(ctx)
		if err != nil {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "model error: " + err.Error()})
			return
		}

		wavPath := filepath.Join(tmpDir, "audio16k.wav")
		if err := s.convertToWAV16k(ctx, rawPath, wavPath); err != nil {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "audio decode failed: " + err.Error()})
			return
		}
		_ = os.Remove(rawPath)

		durSec := wavDurationSec(wavPath)
		if durSec <= 0 {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "empty or unreadable audio"})
			return
		}

		outBase := filepath.Join(tmpDir, "result")
		args := []string{
			"-m", modelPath,
			"-f", wavPath,
			"-l", lang,
			"-t", strconv.Itoa(threads),
			"-oj",
			"-of", outBase,
			"-np",
		}
		if task == "translate" {
			args = append(args, "-tr")
		}
		if prompt != "" {
			args = append(args, "--prompt", prompt)
		}

		cmd := exec.CommandContext(ctx, s.cfg.WhisperBin, args...)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			s.totalErrors.Add(1)
			msg := strings.TrimSpace(stderr.String())
			if len(msg) > 500 {
				msg = msg[:500]
			}
			if ctx.Err() == context.DeadlineExceeded {
				writeJSON(w, http.StatusGatewayTimeout, map[string]string{"error": "transcription timed out"})
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]string{
				"error": fmt.Sprintf("whisper-cli failed: %v (%s)", err, msg),
			})
			return
		}

		var peakRSSMB float64
		if ru, ok := cmd.ProcessState.SysUsage().(*syscall.Rusage); ok && ru != nil {
			peakRSSMB = round2(float64(ru.Maxrss) / 1024.0)
			s.lastPeakRSSMB.Store(uint64(peakRSSMB * 100))
		}

		rawJSON, err := os.ReadFile(outBase + ".json")
		if err != nil {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to read whisper output json"})
			return
		}

		var wj WhisperJSON
		if err := json.Unmarshal(rawJSON, &wj); err != nil {
			s.totalErrors.Add(1)
			writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to parse whisper output json: " + err.Error()})
			return
		}

		var sb strings.Builder
		segments := make([]Segment, 0, len(wj.Transcription))
		for i, seg := range wj.Transcription {
			t := strings.TrimSpace(seg.Text)
			if t == "" {
				continue
			}
			if sb.Len() > 0 {
				sb.WriteByte(' ')
			}
			sb.WriteString(t)
			segments = append(segments, Segment{
				ID:    i,
				Start: round2(float64(seg.Offsets.From) / 1000.0),
				End:   round2(float64(seg.Offsets.To) / 1000.0),
				Text:  t,
			})
		}
		fullText := strings.TrimSpace(sb.String())
		detectedLang := strings.TrimSpace(wj.Result.Language)
		if detectedLang == "" {
			detectedLang = lang
		}
		procSec := round2(time.Since(start).Seconds())

		log.Printf("transcribed %.2fs audio (%s/%s) in %.2fs, peak_rss=%.1fMB, model=%s",
			durSec, detectedLang, task, procSec, peakRSSMB, s.cfg.ModelName)

		switch respFmt {
		case "text":
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(fullText))
		default:
			resp := TranscriptionResponse{
				Text:          fullText,
				Language:      detectedLang,
				Task:          task,
				DurationSec:   durSec,
				ProcessingSec: procSec,
				PeakRSSMB:     peakRSSMB,
				Model:         s.cfg.ModelName,
				Threads:       threads,
				Segments:      segments,
			}
			writeJSON(w, http.StatusOK, resp)
		}
	}
}

func saveLimitedFile(path string, r io.Reader, maxBytes int64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	n, err := io.Copy(f, io.LimitReader(r, maxBytes+1))
	closeErr := f.Close()
	if err != nil {
		_ = os.Remove(path)
		return err
	}
	if closeErr != nil {
		_ = os.Remove(path)
		return closeErr
	}
	if n == 0 {
		_ = os.Remove(path)
		return errors.New("uploaded audio is empty")
	}
	if n > maxBytes {
		_ = os.Remove(path)
		return fmt.Errorf("file exceeds max size of %d MB", maxBytes>>20)
	}
	return nil
}

func (s *Server) downloadAudioURL(ctx context.Context, targetURL, destPath string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "whisper-hi-en-api/1.0")
	resp, err := s.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("HTTP %d", resp.StatusCode)
	}
	return saveLimitedFile(destPath, resp.Body, s.cfg.MaxUploadBytes)
}

func (s *Server) convertToWAV16k(ctx context.Context, inputPath, outputPath string) error {
	args := []string{
		"-hide_banner",
		"-loglevel", "error",
		"-y",
		"-i", inputPath,
		"-t", strconv.Itoa(s.cfg.MaxDurationSec),
		"-vn",
		"-ac", "1",
		"-ar", "16000",
		"-c:a", "pcm_s16le",
		outputPath,
	}
	cmd := exec.CommandContext(ctx, s.cfg.FFmpegBin, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if len(msg) > 300 {
			msg = msg[:300]
		}
		return fmt.Errorf("%v: %s", err, msg)
	}
	return nil
}

func main() {
	cfg := loadConfig()
	srv := &Server{
		cfg:        cfg,
		startTime:  time.Now(),
		httpClient: newSafeHTTPClient(),
	}

	if _, err := os.Stat(srv.modelPath()); err != nil {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
			defer cancel()
			if _, err := srv.ensureModel(ctx); err != nil {
				log.Printf("background model download failed: %v", err)
			}
		}()
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/", srv.handleRoot)
	mux.HandleFunc("/health", srv.handleHealth)
	mux.HandleFunc("/ui", srv.handleUI)
	mux.HandleFunc("/transcribe", srv.handleTranscribe(false))
	mux.HandleFunc("/v1/audio/transcriptions", srv.handleTranscribe(false))
	mux.HandleFunc("/v1/audio/translations", srv.handleTranscribe(true))

	httpServer := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           mux,
		ReadHeaderTimeout: 15 * time.Second,
		ReadTimeout:       time.Duration(cfg.RequestTimeoutSec+30) * time.Second,
		WriteTimeout:      time.Duration(cfg.RequestTimeoutSec+30) * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	go func() {
		log.Printf("whisper-hi-en-api listening on :%s (model=%s, threads=%d, max_mb=%d)",
			cfg.Port, cfg.ModelName, cfg.Threads, cfg.MaxUploadBytes>>20)
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("server error: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	log.Println("shutting down...")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = httpServer.Shutdown(ctx)
}

const testUIHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whisper EN+HI API Tester</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;max-width:680px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#e2e8f0}
  h1{font-size:1.35rem;margin-bottom:.25rem}
  p.sub{color:#94a3b8;margin-top:0;font-size:.9rem}
  .card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:1.25rem;margin-top:1rem}
  label{display:block;font-size:.85rem;color:#cbd5e1;margin:.75rem 0 .25rem}
  input,select,textarea{width:100%;box-sizing:border-box;padding:.55rem;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#f8fafc;font-size:.95rem}
  .row{display:flex;gap:.75rem}
  .row>div{flex:1}
  button{margin-top:1rem;background:#38bdf8;color:#0f172a;border:0;border-radius:8px;padding:.65rem 1.2rem;font-weight:600;cursor:pointer}
  button:disabled{opacity:.6;cursor:wait}
  pre{background:#020617;border:1px solid #334155;border-radius:8px;padding:.85rem;overflow:auto;white-space:pre-wrap;font-size:.85rem}
  .meta{font-size:.8rem;color:#94a3b8;margin-top:.5rem}
</style>
</head>
<body>
<h1>Whisper EN + HI Transcription API</h1>
<p class="sub">Lightweight whisper.cpp server optimized for low-RAM CPU hosting.</p>
<div class="card">
  <form id="f">
    <label>Audio file (mp3, wav, m4a, ogg, webm, mp4...)</label>
    <input type="file" id="file" accept="audio/*,video/*">
    <label>Or audio URL</label>
    <input type="url" id="url" placeholder="https://...">
    <div class="row">
      <div>
        <label>Language</label>
        <select id="lang">
          <option value="auto">Auto (EN / HI / Hinglish)</option>
          <option value="en">English (en)</option>
          <option value="hi">Hindi (hi)</option>
        </select>
      </div>
      <div>
        <label>Task</label>
        <select id="task">
          <option value="transcribe">Transcribe (keep language)</option>
          <option value="translate">Translate to English</option>
        </select>
      </div>
    </div>
    <label>Optional prompt (helps Hinglish / domain words)</label>
    <input type="text" id="prompt" placeholder="e.g. Namaste, welcome to...">
    <label>Optional API key (if configured on server)</label>
    <input type="password" id="key" placeholder="Leave blank if open">
    <button id="btn" type="submit">Transcribe</button>
  </form>
</div>
<div class="card" id="outBox" style="display:none">
  <div id="textOut" style="font-size:1.05rem;line-height:1.5;margin-bottom:.75rem"></div>
  <div class="meta" id="metaOut"></div>
  <pre id="jsonOut"></pre>
</div>
<script>
const f = document.getElementById('f');
f.addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn');
  const file = document.getElementById('file').files[0];
  const url = document.getElementById('url').value.trim();
  const lang = document.getElementById('lang').value;
  const task = document.getElementById('task').value;
  const prompt = document.getElementById('prompt').value.trim();
  const key = document.getElementById('key').value.trim();
  if (!file && !url) { alert('Select a file or enter a URL'); return; }
  const headers = {};
  if (key) headers['Authorization'] = 'Bearer ' + key;
  btn.disabled = true; btn.textContent = 'Processing...';
  try {
    let res;
    if (file) {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('language', lang);
      fd.append('task', task);
      if (prompt) fd.append('prompt', prompt);
      res = await fetch('/transcribe', { method: 'POST', headers, body: fd });
    } else {
      headers['Content-Type'] = 'application/json';
      res = await fetch('/transcribe', { method: 'POST', headers, body: JSON.stringify({ url, language: lang, task, prompt }) });
    }
    const data = await res.json();
    document.getElementById('outBox').style.display = 'block';
    document.getElementById('textOut').textContent = data.text || data.error || '';
    document.getElementById('metaOut').textContent = data.processing_sec
      ? 'lang=' + data.language + ' · audio=' + data.duration_sec + 's · took=' + data.processing_sec + 's · peak_rss=' + data.peak_rss_mb + ' MB · model=' + data.model
      : 'HTTP ' + res.status;
    document.getElementById('jsonOut').textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    document.getElementById('outBox').style.display = 'block';
    document.getElementById('textOut').textContent = 'Error: ' + err.message;
    document.getElementById('jsonOut').textContent = '';
  } finally {
    btn.disabled = false; btn.textContent = 'Transcribe';
  }
});
</script>
</body>
</html>`
