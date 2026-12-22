package swebench_test

import (
	"fmt"
	"testing"

	"github.com/gomlx/go-huggingface/datasets"
	"github.com/gomlx/go-huggingface/datasets/swebench"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBrowse(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping dataset download test because -short flag is set.")
	}

	ds := datasets.New(swebench.ID)
	count := 0
	const limit = 5
	for record, err := range datasets.IterParquetFromDataset[swebench.Record](ds, swebench.Config, swebench.TestSplit) {
		require.NoError(t, err, "Failed to get record #%d", count)
		assert.NotEmpty(t, record.InstanceID)
		assert.NotEmpty(t, record.Repo)
		assert.NotEmpty(t, record.ProblemStatement)
		fmt.Printf("Record #%02d: %s (%s, difficulty=%q, problem=%d chars, hints=%d chars, patch=%d chars)\n",
			count+1, record.InstanceID, record.Repo, record.Difficulty,
			len(record.ProblemStatement), len(record.HintsText), len(record.Patch))
		count++
		if count >= limit {
			break
		}
	}
	assert.Equal(t, limit, count)
}
