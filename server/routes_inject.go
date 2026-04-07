package server

import (
	"net/http"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

// InjectRequest is the request body for POST /v1/responses/:id/inject.
type InjectRequest struct {
	Messages []api.Message `json:"messages"`
	Priority string        `json:"priority,omitempty"`
}

// InjectResponse is the response body for the inject endpoint.
type InjectResponse struct {
	ResponseID string `json:"response_id"`
	Queued     int    `json:"queued"`
	Pending    int    `json:"pending_total"`
}

// ResponseInjectHandler handles POST /v1/responses/:id/inject.
// It queues messages for injection at the next turn when the client
// chains with previous_response_id.
func (s *Server) ResponseInjectHandler(c *gin.Context) {
	id := c.Param("id")

	if s.responseStore == nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "response store not available"})
		return
	}

	// Verify response exists
	if _, err := s.responseStore.Get(id); err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}

	var req InjectRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if len(req.Messages) == 0 {
		c.JSON(http.StatusBadRequest, gin.H{"error": "messages is required"})
		return
	}

	// Validate roles: only user, system, tool allowed
	for _, msg := range req.Messages {
		switch msg.Role {
		case "user", "system", "tool":
			// OK
		default:
			c.JSON(http.StatusUnprocessableEntity, gin.H{
				"error": "injected message role must be user, system, or tool",
				"role":  msg.Role,
			})
			return
		}
	}

	priority := ParsePriority(req.Priority)

	pending, err := s.responseStore.Inject(id, req.Messages, priority)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	c.JSON(http.StatusAccepted, InjectResponse{
		ResponseID: id,
		Queued:     len(req.Messages),
		Pending:    pending,
	})
}
