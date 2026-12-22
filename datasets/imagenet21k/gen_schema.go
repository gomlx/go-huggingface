package imagenet21k

type Record struct {
	Image []byte `json:"image" parquet:"image"`
	Class string `json:"class" parquet:"class"`
	ID    string `json:"id" parquet:"id"`
}
