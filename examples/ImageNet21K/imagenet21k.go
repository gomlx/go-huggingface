// Package imagenet21k provides the Parquet record schema and helpers for streaming
// the ImageNet-21K dataset (gmongaras/Imagenet21K) from HuggingFace using
// github.com/gomlx/go-huggingface/datasets.
//
// WARNING: The full dataset is ~3.88 TB across 7,760 Parquet shards (~13.15M images).
// Use datasets.IterParquetFromDataset to stream shards lazily one at a time, and avoid
// calling DownloadAll, CreateParquetReader, or IterParquetFromDatasetAt unless you have
// sufficient disk space.
package imagenet21k

import (
	"bytes"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
)

const (
	ID         = "gmongaras/Imagenet21K"
	Config     = "default"
	TrainSplit = "train"
)

//go:generate go tool generate_dataset_structs -dataset gmongaras/Imagenet21K -config default -split train -root-struct Record -output gen_schema.go -fmt -package imagenet21k

// DecodeImage decodes the raw image bytes stored in Record.Image into a standard image.Image,
// returning the decoded image and its format name (e.g. "png").
func (r *Record) DecodeImage() (image.Image, string, error) {
	return image.Decode(bytes.NewReader(r.Image))
}
