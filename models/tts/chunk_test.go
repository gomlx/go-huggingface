// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package tts

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSplitTextSingleSentence(t *testing.T) {
	chunks := SplitText("Hello, my dog is cute.", 0)
	require.Len(t, chunks, 1)
	assert.Equal(t, "Hello, my dog is cute.", chunks[0].Text)
	assert.False(t, chunks[0].EndOfSentence)
	assert.False(t, chunks[0].EndOfPara)
}

func TestSplitTextMultiSentenceAndParagraphs(t *testing.T) {
	input := "Dr. Smith went home. He was tired!\n\nDid he sleep? Yes, immediately."
	chunks := SplitText(input, 0)
	require.Len(t, chunks, 4)

	assert.Equal(t, "Dr. Smith went home.", chunks[0].Text)
	assert.True(t, chunks[0].EndOfSentence)
	assert.False(t, chunks[0].EndOfPara)

	assert.Equal(t, "He was tired!", chunks[1].Text)
	assert.True(t, chunks[1].EndOfSentence)
	assert.True(t, chunks[1].EndOfPara)

	assert.Equal(t, "Did he sleep?", chunks[2].Text)
	assert.True(t, chunks[2].EndOfSentence)
	assert.False(t, chunks[2].EndOfPara)

	assert.Equal(t, "Yes, immediately.", chunks[3].Text)
	assert.False(t, chunks[3].EndOfSentence)
	assert.False(t, chunks[3].EndOfPara)
}

func TestSplitLongSentence(t *testing.T) {
	long := "First clause is moderately long, second clause adds more detail; third clause wraps it all up nicely."
	chunks := SplitText(long, 65)
	require.GreaterOrEqual(t, len(chunks), 2)
	for _, ch := range chunks {
		assert.LessOrEqual(t, len([]rune(ch.Text)), 65)
	}
}
