package swebench

const (
	ID        = "princeton-nlp/SWE-bench_Verified"
	Config    = "default"
	TestSplit = "test"
)

//go:generate go tool generate_dataset_structs -dataset princeton-nlp/SWE-bench_Verified -config default -split test -root-struct Record -output gen_schema.go -fmt -package swebench
