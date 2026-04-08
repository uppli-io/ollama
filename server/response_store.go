package server

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
)

var (
	ErrResponseNotFound   = errors.New("response not found")
	ErrChainDepthExceeded = errors.New("response chain depth limit exceeded")
)

const (
	DefaultResponseTTL   = 30 * time.Minute
	DefaultMaxResponses  = 1024
	DefaultMaxChainDepth = 100
	ResponseGCInterval   = 60 * time.Second
)

// newResponseID generates an ID matching the OpenAI format: "resp_" + 32 hex chars.
func newResponseID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	return "resp_" + hex.EncodeToString(b)
}

// InjectPriority determines dequeue ordering for injected messages.
type InjectPriority int

const (
	PriorityLow       InjectPriority = 0
	PriorityNormal    InjectPriority = 1
	PriorityHigh      InjectPriority = 2
	PriorityInterrupt InjectPriority = 3
)

// ParsePriority converts a string to InjectPriority.
func ParsePriority(s string) InjectPriority {
	switch s {
	case "low":
		return PriorityLow
	case "high":
		return PriorityHigh
	case "interrupt":
		return PriorityInterrupt
	default:
		return PriorityNormal
	}
}

// injectEntry is a single element in the priority queue.
type injectEntry struct {
	messages  []api.Message
	priority  InjectPriority
	timestamp time.Time
}

// StoredResponse is an immutable snapshot of a completed response.
type StoredResponse struct {
	ID                 string
	PreviousResponseID string
	Model              string
	Instructions       string
	InputMessages      []api.Message // messages from the request input
	OutputMessages     []api.Message // assistant response
	CreatedAt          time.Time
	pendingInject      []injectEntry // pending injected messages
	injectMu           sync.Mutex
}

// ResponseStore manages stored responses for previous_response_id chaining.
// It is safe for concurrent use.
type ResponseStore struct {
	mu            sync.RWMutex
	responses     map[string]*StoredResponse
	maxResponses  int
	maxChainDepth int
	ttl           time.Duration
	stopGC        chan struct{}
}

// NewResponseStore creates a response store and starts background GC.
func NewResponseStore(maxResponses int, ttl time.Duration) *ResponseStore {
	if maxResponses <= 0 {
		maxResponses = DefaultMaxResponses
	}
	if ttl <= 0 {
		ttl = DefaultResponseTTL
	}

	rs := &ResponseStore{
		responses:     make(map[string]*StoredResponse),
		maxResponses:  maxResponses,
		maxChainDepth: DefaultMaxChainDepth,
		ttl:           ttl,
		stopGC:        make(chan struct{}),
	}
	go rs.gcLoop()
	return rs
}

// Store saves a response with the given parameters.
// This signature satisfies middleware.ResponseStoreInterface.
func (rs *ResponseStore) Store(id, previousID, model, instructions string, input, output []api.Message) {
	rs.mu.Lock()
	defer rs.mu.Unlock()

	if len(rs.responses) >= rs.maxResponses {
		rs.evictOldest()
	}
	rs.responses[id] = &StoredResponse{
		ID:                 id,
		PreviousResponseID: previousID,
		Model:              model,
		Instructions:       instructions,
		InputMessages:      input,
		OutputMessages:     output,
		CreatedAt:          time.Now(),
	}
}

// storeResponse saves a StoredResponse directly. Used internally and in tests.
func (rs *ResponseStore) storeResponse(resp *StoredResponse) {
	rs.mu.Lock()
	defer rs.mu.Unlock()

	if len(rs.responses) >= rs.maxResponses {
		rs.evictOldest()
	}
	rs.responses[resp.ID] = resp
}

// Get retrieves a stored response by ID.
func (rs *ResponseStore) Get(id string) (*StoredResponse, error) {
	rs.mu.RLock()
	defer rs.mu.RUnlock()

	resp, ok := rs.responses[id]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrResponseNotFound, id)
	}
	return resp, nil
}

// BuildHistory walks the previous_response_id chain and reconstructs the full
// conversation history. Messages are returned in chronological order.
// The instructions from the chain are NOT included — the caller must supply
// their own instructions per the OpenAI spec.
// BuildHistory walks the chain and reconstructs history without draining injections.
func (rs *ResponseStore) BuildHistory(id string) ([]api.Message, error) {
	msgs, _, err := rs.BuildHistoryAndDrain(id)
	return msgs, err
}

// BuildHistoryAndDrain walks the entire chain, reconstructs history, and drains
// all pending injections from every response in the chain. Returns the full
// message history and the count of injected messages drained.
func (rs *ResponseStore) BuildHistoryAndDrain(id string) ([]api.Message, int, error) {
	rs.mu.RLock()
	defer rs.mu.RUnlock()

	var chain []*StoredResponse
	current := id
	seen := make(map[string]bool)

	for current != "" {
		if seen[current] {
			return nil, 0, fmt.Errorf("circular reference detected in response chain at %s", current)
		}
		if len(chain) >= rs.maxChainDepth {
			return nil, 0, fmt.Errorf("%w: exceeded %d", ErrChainDepthExceeded, rs.maxChainDepth)
		}

		resp, ok := rs.responses[current]
		if !ok {
			return nil, 0, fmt.Errorf("%w: %s", ErrResponseNotFound, current)
		}

		seen[current] = true
		chain = append(chain, resp)
		current = resp.PreviousResponseID
	}

	for i, j := 0, len(chain)-1; i < j; i, j = i+1, j-1 {
		chain[i], chain[j] = chain[j], chain[i]
	}

	var messages []api.Message
	injectedCount := 0

	for _, resp := range chain {
		messages = append(messages, resp.InputMessages...)
		messages = append(messages, resp.OutputMessages...)

		// Drain injections from this response in the chain
		resp.injectMu.Lock()
		if len(resp.pendingInject) > 0 {
			entries := resp.pendingInject
			resp.pendingInject = nil

			for i := 0; i < len(entries); i++ {
				for j := i + 1; j < len(entries); j++ {
					if entries[j].priority > entries[i].priority ||
						(entries[j].priority == entries[i].priority && entries[j].timestamp.Before(entries[i].timestamp)) {
						entries[i], entries[j] = entries[j], entries[i]
					}
				}
			}

			for _, e := range entries {
				messages = append(messages, e.messages...)
				injectedCount += len(e.messages)
			}
		}
		resp.injectMu.Unlock()
	}

	return messages, injectedCount, nil
}

// Inject queues messages on a stored response for delivery at the next turn.
func (rs *ResponseStore) Inject(id string, messages []api.Message, priority InjectPriority) (pending int, err error) {
	rs.mu.RLock()
	resp, ok := rs.responses[id]
	rs.mu.RUnlock()

	if !ok {
		return 0, fmt.Errorf("%w: %s", ErrResponseNotFound, id)
	}

	resp.injectMu.Lock()
	defer resp.injectMu.Unlock()

	resp.pendingInject = append(resp.pendingInject, injectEntry{
		messages:  messages,
		priority:  priority,
		timestamp: time.Now(),
	})

	total := 0
	for _, e := range resp.pendingInject {
		total += len(e.messages)
	}
	return total, nil
}

// DrainInject removes and returns all pending injected messages for a response,
// ordered by priority (highest first), then FIFO within the same priority.
func (rs *ResponseStore) DrainInject(id string) []api.Message {
	rs.mu.RLock()
	resp, ok := rs.responses[id]
	rs.mu.RUnlock()

	if !ok {
		return nil
	}

	resp.injectMu.Lock()
	defer resp.injectMu.Unlock()

	if len(resp.pendingInject) == 0 {
		return nil
	}

	// Sort by priority desc, then timestamp asc (FIFO within same priority)
	entries := resp.pendingInject
	resp.pendingInject = nil

	// Simple sort — the list is typically small
	for i := 0; i < len(entries); i++ {
		for j := i + 1; j < len(entries); j++ {
			if entries[j].priority > entries[i].priority ||
				(entries[j].priority == entries[i].priority && entries[j].timestamp.Before(entries[i].timestamp)) {
				entries[i], entries[j] = entries[j], entries[i]
			}
		}
	}

	var result []api.Message
	for _, e := range entries {
		result = append(result, e.messages...)
	}
	return result
}

// PendingInjectCount returns the number of pending injected messages for a response.
func (rs *ResponseStore) PendingInjectCount(id string) int {
	rs.mu.RLock()
	resp, ok := rs.responses[id]
	rs.mu.RUnlock()

	if !ok {
		return 0
	}

	resp.injectMu.Lock()
	defer resp.injectMu.Unlock()

	total := 0
	for _, e := range resp.pendingInject {
		total += len(e.messages)
	}
	return total
}

// Delete removes a response by ID.
func (rs *ResponseStore) Delete(id string) {
	rs.mu.Lock()
	defer rs.mu.Unlock()
	delete(rs.responses, id)
}

// Len returns the number of stored responses.
func (rs *ResponseStore) Len() int {
	rs.mu.RLock()
	defer rs.mu.RUnlock()
	return len(rs.responses)
}

// evictOldest removes the response with the oldest CreatedAt timestamp.
// Must be called with rs.mu held.
func (rs *ResponseStore) evictOldest() {
	var oldestID string
	var oldestTime time.Time

	for id, resp := range rs.responses {
		if oldestID == "" || resp.CreatedAt.Before(oldestTime) {
			oldestID = id
			oldestTime = resp.CreatedAt
		}
	}

	if oldestID != "" {
		delete(rs.responses, oldestID)
	}
}

func (rs *ResponseStore) gcLoop() {
	ticker := time.NewTicker(ResponseGCInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			rs.gc()
		case <-rs.stopGC:
			return
		}
	}
}

func (rs *ResponseStore) gc() {
	rs.mu.Lock()
	defer rs.mu.Unlock()

	cutoff := time.Now().Add(-rs.ttl)
	for id, resp := range rs.responses {
		if resp.CreatedAt.Before(cutoff) {
			delete(rs.responses, id)
		}
	}
}

// Stop stops the background GC goroutine.
func (rs *ResponseStore) Stop() {
	close(rs.stopGC)
}
