package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
)

type Config struct {
	Listen  string `json:"listen"`
	MaxConn int    `json:"max_conn"`
	Token   string `json:"token"`
}

type Session struct {
	conn   net.Conn
	authed bool
	user   string
}

func loadConfig(path string) (*Config, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var c Config
	if err := json.NewDecoder(f).Decode(&c); err != nil {
		return nil, err
	}
	return &c, nil
}

func readFrame(r io.Reader) ([]byte, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(hdr[:])
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

func checkToken(cfg *Config, got string) bool {
	return strings.TrimSpace(got) == cfg.Token
}

func handleCommand(s *Session, cfg *Config, line string) string {
	parts := strings.Fields(line)
	if len(parts) == 0 {
		return "ERR empty"
	}
	switch parts[0] {
	case "AUTH":
		if len(parts) > 2 && checkToken(cfg, parts[2]) {
			s.authed, s.user = true, parts[1]
			return "OK"
		}
		return "ERR auth"
	case "ECHO":
		return strings.Join(parts[1:], " ")
	case "WHO":
		if !s.authed {
			return "ERR noauth"
		}
		return s.user
	}
	return "ERR unknown"
}

func serve(s *Session, cfg *Config) {
	defer s.conn.Close()
	w := bufio.NewWriter(s.conn)
	for {
		frame, err := readFrame(s.conn)
		if err != nil {
			return
		}
		fmt.Fprintln(w, handleCommand(s, cfg, string(frame)))
		w.Flush()
	}
}

func main() {
	cfg, err := loadConfig(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for {
		c, err := ln.Accept()
		if err != nil {
			continue
		}
		go serve(&Session{conn: c}, cfg)
	}
}
