package imagenet21k_test

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"testing"

	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/datasets"
	imagenet21k "github.com/gomlx/go-huggingface/examples/ImageNet21K"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDecodeImage(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 4, 3))
	src.Set(1, 2, color.RGBA{R: 10, G: 20, B: 30, A: 255})

	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, src))

	rec := imagenet21k.Record{
		Image: buf.Bytes(),
		Class: "test class",
		ID:    "n00000000_1",
	}

	img, format, err := rec.DecodeImage()
	require.NoError(t, err)
	assert.Equal(t, "png", format)
	assert.Equal(t, image.Rect(0, 0, 4, 3), img.Bounds())
}

func TestBrowse(t *testing.T) {
	if testing.Short() {
		t.Skip("🚨 Skipping tests because -short flag is set, and this downloads a ~766MB Parquet shard.\n")
		return
	}

	ds := datasets.New(imagenet21k.ID)
	count := 0
	const limit = 10
	// IterParquetFromDataset downloads Parquet shards lazily one at a time.
	// Breaking after `limit` records ensures only the first shard (0000.parquet) is downloaded.
	for record, err := range datasets.IterParquetFromDataset[imagenet21k.Record](ds, imagenet21k.Config, imagenet21k.TrainSplit) {
		require.NoError(t, err, "Failed to get record #%d", count)
		assert.NotEmpty(t, record.ID)
		assert.NotEmpty(t, record.Class)
		assert.NotEmpty(t, record.Image)

		img, format, err := record.DecodeImage()
		require.NoError(t, err, "Failed to decode image for record #%d (%s)", count, record.ID)
		bounds := img.Bounds()
		assert.Greater(t, bounds.Dx(), 0)
		assert.Greater(t, bounds.Dy(), 0)

		fmt.Printf("Record #%02d: id=%s, class=%q, image=%s %dx%d (%s)\n",
			count+1, record.ID, record.Class, format, bounds.Dx(), bounds.Dy(), humanize.Bytes(len(record.Image)))

		count++
		if count >= limit {
			break
		}
	}
	assert.Equal(t, limit, count)
}
