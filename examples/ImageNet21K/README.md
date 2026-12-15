# [ImageNet-21K Dataset](https://huggingface.co/datasets/gmongaras/Imagenet21K)

The full ImageNet-21K image dataset (~13.15 million images across ~19,000 string classes), stored as Parquet shards with
raw PNG image bytes.

This package contains a pre-generated Go struct schema (`gen_schema.go`, generated via `//go:generate`), a
`Record.DecodeImage()` helper, and a streaming example test (`imagenet21k_test.go`).

> [!WARNING]
> The full dataset is **~3.88 TB** across **7,760 Parquet shards** (~100 MB to ~1.6 GB per shard; shard `0000.parquet` is
> ~766 MB). **Do not** call `ds.DownloadAll`, `datasets.CreateParquetReader`, or `datasets.IterParquetFromDatasetAt`
> unless you have ~4 TB of free disk space.
>
> Instead, use `datasets.IterParquetFromDataset`, which downloads shards lazily one at a time and stops as soon as your
> loop breaks.

## Usage

```go
ds := datasets.New(imagenet21k.ID)
for record, err := range datasets.IterParquetFromDataset[imagenet21k.Record](ds, imagenet21k.Config, imagenet21k.TrainSplit) {
	if err != nil {
		log.Fatal(err)
	}
	img, format, err := record.DecodeImage()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s (%s): %s %dx%d\n", record.ID, record.Class, format, img.Bounds().Dx(), img.Bounds().Dy())
	break // Stop early to avoid downloading additional shards.
}
```

## Running the Example Test

```bash
# Fast offline unit test (no downloads):
go test -short -v ./examples/ImageNet21K

# Stream and decode the first 10 samples (downloads only the first shard, ~766 MB):
go test -v ./examples/ImageNet21K -run TestBrowse
```

## Regenerating the Schema

```bash
go generate ./examples/ImageNet21K
```

For more information see:

* [`imagenet21k_test.go`](./imagenet21k_test.go): Example of streaming records and decoding images.
* https://pkg.go.dev/github.com/gomlx/go-huggingface/datasets : The `datasets` package documentation.
* https://huggingface.co/datasets/gmongaras/Imagenet21K : The dataset page on HuggingFace Hub.
