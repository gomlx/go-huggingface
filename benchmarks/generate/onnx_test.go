package main

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGenAIConfigUnmarshal(t *testing.T) {
	t.Run("EOSTokenIDArray", func(t *testing.T) {
		raw := `{
			"model": {
				"bos_token_id": 151643,
				"context_length": 40960,
				"decoder": {
					"filename": "model.onnx",
					"head_size": 128,
					"hidden_size": 2560,
					"inputs": {
						"input_ids": "input_ids",
						"attention_mask": "attention_mask",
						"past_key_names": "past_key_values.%d.key",
						"past_value_names": "past_key_values.%d.value"
					},
					"outputs": {
						"logits": "logits",
						"present_key_names": "present.%d.key",
						"present_value_names": "present.%d.value"
					},
					"num_attention_heads": 32,
					"num_hidden_layers": 36,
					"num_key_value_heads": 8
				},
				"eos_token_id": [151645, 151643],
				"pad_token_id": 151643,
				"type": "qwen3",
				"vocab_size": 151936
			},
			"search": {
				"past_present_share_buffer": true
			}
		}`
		var cfg genAIConfig
		require.NoError(t, json.Unmarshal([]byte(raw), &cfg))
		assert.Equal(t, "qwen3", cfg.Model.Type)
		assert.Equal(t, "model.onnx", cfg.Model.Decoder.Filename)
		assert.Equal(t, 36, cfg.Model.Decoder.NumHiddenLayers)
		assert.Equal(t, 8, cfg.Model.Decoder.NumKeyValueHeads)
		assert.Equal(t, 128, cfg.Model.Decoder.HeadSize)
		assert.Equal(t, intOrInts{151645, 151643}, cfg.Model.EOSTokenID)
		assert.Equal(t, 151643, cfg.Model.PadTokenID)
		assert.True(t, cfg.Search.PastPresentShareBuffer)
	})

	t.Run("EOSTokenIDSingle", func(t *testing.T) {
		raw := `{"model": {"eos_token_id": 2, "pad_token_id": 0}}`
		var cfg genAIConfig
		require.NoError(t, json.Unmarshal([]byte(raw), &cfg))
		assert.Equal(t, intOrInts{2}, cfg.Model.EOSTokenID)
	})
}
